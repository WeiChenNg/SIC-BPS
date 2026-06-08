"""Loss functions for MambaLLIE training.

L_total = L_charbonnier + L_freq + λ₁·L_percep + λ₂·L_illum_consist + λ₃·L_illum_smooth
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class CharbonnierLoss(nn.Module):
    """Charbonnier loss: sqrt(||pred - gt||² + ε²)."""

    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps2 = eps ** 2

    def forward(self, pred, gt):
        diff = pred - gt
        return torch.mean(torch.sqrt(diff * diff + self.eps2))


class FrequencyAwareLoss(nn.Module):
    """Charbonnier loss on Laplacian pyramid levels.

    Preserves high-frequency edges in dark regions where LLIE models typically fail.
    """

    def __init__(self, num_levels=3, weight=0.1, eps=1e-3):
        super().__init__()
        self.num_levels = num_levels
        self.weight = weight
        self.eps2 = eps ** 2

        # Laplacian kernel
        kernel = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32)
        self.register_buffer('lap_kernel', kernel.unsqueeze(0).unsqueeze(0))

    def _laplacian(self, x):
        """Apply Laplacian filter to each channel."""
        B, C, H, W = x.shape
        # Apply per-channel
        kernel = self.lap_kernel.expand(C, -1, -1, -1)
        return F.conv2d(x, kernel, padding=1, groups=C)

    def forward(self, pred, gt):
        loss = 0.0
        pred_level = pred
        gt_level = gt

        for _ in range(self.num_levels):
            lap_pred = self._laplacian(pred_level)
            lap_gt = self._laplacian(gt_level)
            diff = lap_pred - lap_gt
            loss = loss + torch.mean(torch.sqrt(diff * diff + self.eps2))
            # Downsample for next level
            pred_level = F.avg_pool2d(pred_level, 2)
            gt_level = F.avg_pool2d(gt_level, 2)

        return self.weight * loss


class VGGPerceptualLoss(nn.Module):
    """VGG-19 perceptual loss using conv3_4 and conv4_4 features."""

    def __init__(self):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features

        # conv3_4 = features[:18], conv4_4 = features[:27]
        self.slice1 = nn.Sequential(*list(vgg.children())[:18])
        self.slice2 = nn.Sequential(*list(vgg.children())[18:27])

        for param in self.parameters():
            param.requires_grad = False

        # VGG normalization
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred, gt):
        # Normalize to VGG input space
        pred_norm = (pred - self.mean) / self.std
        gt_norm = (gt - self.mean) / self.std

        # conv3_4 features
        pred_f1 = self.slice1(pred_norm)
        gt_f1 = self.slice1(gt_norm)

        # conv4_4 features
        pred_f2 = self.slice2(pred_f1)
        gt_f2 = self.slice2(gt_f1)

        loss = F.l1_loss(pred_f1, gt_f1) + F.l1_loss(pred_f2, gt_f2)
        return loss


class IllumConsistencyLoss(nn.Module):
    """Illumination consistency: ||L_pred ⊙ I_enh - I_lq||₁.

    If IE learns L ≈ lq/gt (degradation ratio), then L × enhanced ≈ lq
    when enhanced ≈ gt. This keeps IE and restorer mutually consistent.
    """

    def forward(self, enhanced, gt, illum_map, lq):
        """
        Args:
            enhanced: (B, 3, H, W) enhanced image.
            gt: (B, 3, H, W) ground truth (unused, kept for API compat).
            illum_map: (B, 1, H, W) predicted illumination map.
            lq: (B, 3, H, W) low-light input.
        """
        return F.l1_loss(illum_map * enhanced, lq)


class IllumSmoothnessLoss(nn.Module):
    """Total variation regularizer on illumination map.

    ||∇_x L||₁ + ||∇_y L||₁ for piece-wise smooth illumination.
    """

    def forward(self, illum_map):
        """
        Args:
            illum_map: (B, 1, H, W) predicted illumination map.
        """
        grad_x = torch.abs(illum_map[:, :, :, 1:] - illum_map[:, :, :, :-1])
        grad_y = torch.abs(illum_map[:, :, 1:, :] - illum_map[:, :, :-1, :])
        return torch.mean(grad_x) + torch.mean(grad_y)


class MambaLLIELoss(nn.Module):
    """Combined loss for MambaLLIE joint training (Phase 2).

    L_total = L_char + L_freq + λ₁·L_percep + λ₂·L_illum_consist + λ₃·L_illum_smooth
    """

    def __init__(self, lambda_percep=0.04, lambda_illum_consist=0.1,
                 lambda_illum_smooth=0.01, charbonnier_eps=1e-3):
        super().__init__()
        self.char_loss = CharbonnierLoss(eps=charbonnier_eps)
        self.freq_loss = FrequencyAwareLoss(eps=charbonnier_eps)
        self.percep_loss = VGGPerceptualLoss()
        self.illum_consist_loss = IllumConsistencyLoss()
        self.illum_smooth_loss = IllumSmoothnessLoss()

        self.lambda_percep = lambda_percep
        self.lambda_illum_consist = lambda_illum_consist
        self.lambda_illum_smooth = lambda_illum_smooth

    def forward(self, enhanced, gt, illum_map, lq, illum_loss_scale=1.0):
        """
        Args:
            enhanced: (B, 3, H, W) enhanced output.
            gt: (B, 3, H, W) ground truth.
            illum_map: (B, 1, H, W) predicted illumination map.
            lq: (B, 3, H, W) low-light input.
            illum_loss_scale: float in [0, 1] — scales illumination losses
                              for gradual warmup. 0 = no illum loss, 1 = full.
        Returns:
            total_loss: scalar.
            loss_dict: dict of individual loss components for logging.
        """
        l_char = self.char_loss(enhanced, gt)
        l_freq = self.freq_loss(enhanced, gt)
        l_percep = self.percep_loss(enhanced, gt)
        l_illum_consist = self.illum_consist_loss(enhanced, gt, illum_map, lq)
        l_illum_smooth = self.illum_smooth_loss(illum_map)

        total = (l_char + l_freq
                 + self.lambda_percep * l_percep
                 + illum_loss_scale * self.lambda_illum_consist * l_illum_consist
                 + illum_loss_scale * self.lambda_illum_smooth * l_illum_smooth)

        loss_dict = {
            'charbonnier': l_char.item(),
            'frequency': l_freq.item(),
            'perceptual': l_percep.item(),
            'illum_consist': l_illum_consist.item(),
            'illum_smooth': l_illum_smooth.item(),
            'illum_loss_scale': illum_loss_scale,
            'total': total.item(),
        }

        return total, loss_dict


class IEWarmupLoss(nn.Module):
    """L2 loss for IE warm-up phase.

    ||L_pred - (I_input / (I_gt + eps))||₂
    """

    def __init__(self, eps=1e-4):
        super().__init__()
        self.eps = eps

    def forward(self, illum_pred, lq, gt):
        """
        Args:
            illum_pred: (B, 1, H, W) predicted illumination map.
            lq: (B, 3, H, W) low-light input.
            gt: (B, 3, H, W) ground truth.
        Returns:
            loss: scalar L2 loss.
        """
        # Pseudo-GT illumination: mean across channels of input/gt ratio
        pseudo_gt = (lq / (gt + self.eps)).mean(dim=1, keepdim=True)  # (B, 1, H, W)
        pseudo_gt = pseudo_gt.clamp(0, 1)
        return F.mse_loss(illum_pred, pseudo_gt)
