"""Evaluation metrics for LLIE: PSNR, SSIM, LPIPS, and masked variants."""

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


Y_CHANNEL_DATA_RANGE = 255.0
RGB_DATA_RANGE = 1.0


def _to_y_channel(img):
    """Convert RGB image to Y channel (YCbCr).

    Args:
        img: numpy array (H, W, 3) in [0, 1] float or [0, 255] uint8.
    Returns:
        y: numpy array (H, W) in float.
    """
    if img.dtype == np.uint8:
        img = img.astype(np.float64) / 255.0
    else:
        img = img.astype(np.float64, copy=False)
    # ITU-R BT.601 coefficients
    y = 16.0 + 65.481 * img[:, :, 0] + 128.553 * img[:, :, 1] + 24.966 * img[:, :, 2]
    return y


def _tensor_to_numpy(tensor):
    """Convert (C, H, W) or (B, C, H, W) tensor to (H, W, C) numpy in [0, 1]."""
    if tensor.dim() == 4:
        tensor = tensor[0]
    img = tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return img


def psnr_y(pred, gt):
    """PSNR on Y channel (YCbCr).

    Args:
        pred, gt: tensors (C, H, W) or (B, C, H, W) in [0, 1].
    Returns:
        PSNR value in dB.
    """
    pred_np = _tensor_to_numpy(pred)
    gt_np = _tensor_to_numpy(gt)

    pred_y = _to_y_channel(pred_np)
    gt_y = _to_y_channel(gt_np)

    return peak_signal_noise_ratio(gt_y, pred_y, data_range=Y_CHANNEL_DATA_RANGE)


def ssim_y(pred, gt):
    """SSIM on Y channel (YCbCr).

    Args:
        pred, gt: tensors (C, H, W) or (B, C, H, W) in [0, 1].
    Returns:
        SSIM value.
    """
    pred_np = _tensor_to_numpy(pred)
    gt_np = _tensor_to_numpy(gt)

    pred_y = _to_y_channel(pred_np)
    gt_y = _to_y_channel(gt_np)

    return structural_similarity(gt_y, pred_y, data_range=Y_CHANNEL_DATA_RANGE)


def psnr_rgb(pred, gt):
    """PSNR on full RGB images in [0, 1]."""
    pred_np = _tensor_to_numpy(pred)
    gt_np = _tensor_to_numpy(gt)

    return peak_signal_noise_ratio(gt_np, pred_np, data_range=RGB_DATA_RANGE)


def ssim_rgb(pred, gt):
    """SSIM on full RGB images in [0, 1]."""
    pred_np = _tensor_to_numpy(pred)
    gt_np = _tensor_to_numpy(gt)

    return structural_similarity(
        gt_np,
        pred_np,
        data_range=RGB_DATA_RANGE,
        channel_axis=-1,
    )


_lpips_nets = {}


def lpips_score(pred, gt, device=None, net='vgg'):
    """LPIPS perceptual distance.

    Args:
        pred, gt: tensors (C, H, W) or (B, C, H, W) in [0, 1].
        net: LPIPS backbone name, e.g. ``'vgg'`` or ``'alex'``.
    Returns:
        LPIPS distance (lower is better).
    """
    import lpips as lpips_lib

    global _lpips_nets
    if net not in _lpips_nets:
        _lpips_nets[net] = lpips_lib.LPIPS(net=net, verbose=False)
        _lpips_nets[net].eval()

    if device is None:
        device = pred.device
    lpips_net = _lpips_nets[net].to(device)

    if pred.dim() == 3:
        pred = pred.unsqueeze(0)
    if gt.dim() == 3:
        gt = gt.unsqueeze(0)

    # LPIPS expects input in [-1, 1]
    pred_scaled = pred * 2.0 - 1.0
    gt_scaled = gt * 2.0 - 1.0

    with torch.no_grad():
        score = lpips_net(pred_scaled.to(device), gt_scaled.to(device))

    return score.item()


def masked_psnr(pred, gt, illum_map, threshold=0.2):
    """PSNR computed only on dark regions (L < threshold).

    Args:
        pred, gt: tensors (C, H, W) in [0, 1].
        illum_map: tensor (1, H, W) in [0, 1].
        threshold: illumination threshold for "dark" regions.
    Returns:
        Masked PSNR in dB, or None if no dark pixels exist.
    """
    mask = (illum_map.squeeze(0) < threshold)  # (H, W)
    if mask.sum() == 0:
        return None

    pred_np = _tensor_to_numpy(pred)
    gt_np = _tensor_to_numpy(gt)
    mask_np = mask.cpu().numpy()

    pred_y = _to_y_channel(pred_np)
    gt_y = _to_y_channel(gt_np)

    pred_masked = pred_y[mask_np]
    gt_masked = gt_y[mask_np]

    mse = np.mean((pred_masked - gt_masked) ** 2)
    if mse == 0:
        return float('inf')
    return 10.0 * np.log10(Y_CHANNEL_DATA_RANGE ** 2 / mse)


def masked_ssim(pred, gt, illum_map, threshold=0.2):
    """SSIM computed only on dark regions (L < threshold).

    Uses a simple per-patch approach: computes SSIM on the bounding box
    of the dark region, masked.

    Args:
        pred, gt: tensors (C, H, W) in [0, 1].
        illum_map: tensor (1, H, W) in [0, 1].
        threshold: illumination threshold for "dark" regions.
    Returns:
        Masked SSIM, or None if no dark pixels exist.
    """
    mask = (illum_map.squeeze(0) < threshold)  # (H, W)
    if mask.sum() == 0:
        return None

    pred_np = _tensor_to_numpy(pred)
    gt_np = _tensor_to_numpy(gt)

    pred_y = _to_y_channel(pred_np)
    gt_y = _to_y_channel(gt_np)

    # Compute full SSIM map and average only over masked region
    _, ssim_map = structural_similarity(
        gt_y, pred_y, data_range=Y_CHANNEL_DATA_RANGE, full=True
    )
    mask_np = mask.cpu().numpy()
    return float(ssim_map[mask_np].mean())
