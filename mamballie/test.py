"""MambaLLIE evaluation script.

Loads a trained checkpoint, runs inference on the test set, computes metrics,
and optionally saves enhanced images and illumination maps.

Usage:
  python -m mamballie.test --config configs/lol_v1.yaml --checkpoint experiments/lol_v1/best_checkpoint.pth
  python -m mamballie.test --config configs/lol_v1.yaml --checkpoint experiments/lol_v1/best_model.pth --save_dir results/lol_v1
"""

import argparse
from dataclasses import dataclass
import json
import os
import re

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .archs import MambaLLIE
from .metrics import (
    lpips_score,
    masked_psnr,
    masked_ssim,
    psnr_rgb,
    psnr_y,
    ssim_rgb,
    ssim_y,
)
from .utils.misc import load_config


@dataclass(frozen=True)
class MetricsProtocol:
    name: str
    metric_names: tuple
    summary_metadata: dict
    lpips_backbone: str
    psnr_fn: object
    ssim_fn: object
    include_masked_metrics: bool


def resolve_metrics_protocol(name=None):
    """Resolve a named evaluation metric protocol."""
    protocol_name = name or 'locked_y_vgg'
    if protocol_name in ('locked', 'locked_y_vgg', 'y_vgg'):
        return MetricsProtocol(
            name='locked_y_vgg',
            metric_names=('psnr', 'ssim', 'lpips', 'masked_psnr', 'masked_ssim'),
            summary_metadata={
                'psnr_ssim_space': 'y_bt601',
                'psnr_ssim_data_range': 255.0,
                'lpips_backbone': 'vgg',
            },
            lpips_backbone='vgg',
            psnr_fn=psnr_y,
            ssim_fn=ssim_y,
            include_masked_metrics=True,
        )
    if protocol_name in ('rgb_alex', 'external_rgb_alex'):
        return MetricsProtocol(
            name='rgb_alex',
            metric_names=('psnr', 'ssim', 'lpips'),
            summary_metadata={
                'psnr_ssim_space': 'rgb',
                'psnr_ssim_data_range': 1.0,
                'lpips_backbone': 'alex',
            },
            lpips_backbone='alex',
            psnr_fn=psnr_rgb,
            ssim_fn=ssim_rgb,
            include_masked_metrics=False,
        )
    raise ValueError(f'Unknown metrics protocol: {name}')


def resolve_eval_model_kwargs(cfg):
    """Resolve deterministic evaluation-time model kwargs from config."""
    train_cfg = cfg.get('training', {})
    eval_cfg = cfg.get('eval', {})
    return {
        'tau': eval_cfg.get('tau', train_cfg.get('gumbel_tau_end', 1.0)),
        'module_scale': eval_cfg.get('module_scale', 1.0),
    }


def split_seed_suffix(run_name):
    """Split a run name into family and optional seed suffix."""
    match = re.match(r'^(?P<family>.+)_seed(?P<seed>\d+)$', run_name or '')
    if match is None:
        return run_name, None
    return match.group('family'), int(match.group('seed'))


def summarize_metric_values(values):
    """Return machine-readable summary payload for one metric."""
    if not values:
        return {'mean': None, 'n': 0}
    return {'mean': float(sum(values) / len(values)), 'n': len(values)}


def build_eval_summary(cfg, config_path, checkpoint_path, save_dir, metrics,
                       model_kwargs, test_size, checkpoint_step=None,
                       checkpoint_meta=None, metrics_protocol='locked_y_vgg',
                       protocol_metadata=None):
    """Build a machine-readable evaluation summary."""
    data_cfg = cfg.get('data', {})
    train_cfg = cfg.get('training', {})
    run_name = data_cfg.get('dataset') or os.path.basename(os.path.dirname(checkpoint_path))
    family, seed_from_name = split_seed_suffix(run_name)
    seed = train_cfg.get('seed', seed_from_name)

    summary = {
        'run_name': run_name,
        'family': family,
        'seed': seed,
        'dataset_root': data_cfg.get('root'),
        'config': config_path,
        'checkpoint': checkpoint_path,
        'save_dir': save_dir,
        'test_size': test_size,
        'tau': model_kwargs.get('tau') if model_kwargs is not None else None,
        'module_scale': model_kwargs.get('module_scale') if model_kwargs is not None else None,
        'metrics_protocol': metrics_protocol,
        'protocol_metadata': protocol_metadata or {},
        'checkpoint_step': checkpoint_step,
        'metrics': {},
    }

    if checkpoint_meta:
        if 'best_psnr' in checkpoint_meta:
            summary['checkpoint_best_psnr'] = checkpoint_meta.get('best_psnr')
        if 'versions' in checkpoint_meta:
            summary['versions'] = checkpoint_meta.get('versions')

    for name, values in metrics.items():
        metric_summary = summarize_metric_values(values)
        summary['metrics'][name] = metric_summary
        summary[name] = metric_summary['mean']

    return summary


def write_eval_summary(summary, save_dir):
    """Write evaluation summary JSON to save_dir."""
    os.makedirs(save_dir, exist_ok=True)
    output_path = os.path.join(save_dir, 'metrics.json')
    with open(output_path, 'w') as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    return output_path


def evaluate(cfg, checkpoint_path, save_dir=None, config_path=None,
             metrics_protocol=None):
    """Run evaluation on test set."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    from .data import LOLDataset
    cv2 = None
    protocol = resolve_metrics_protocol(metrics_protocol)

    # Data
    data_cfg = cfg['data']
    test_dataset = LOLDataset(data_cfg['root'], split='test')
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2)

    print(f"Test set: {len(test_dataset)} images")

    # Model
    model = MambaLLIE.from_config(cfg).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    checkpoint_meta = ckpt if isinstance(ckpt, dict) else None
    if isinstance(ckpt, dict) and 'model' in ckpt:
        state_dict = ckpt['model']
        ckpt_step = ckpt.get('iter', ckpt.get('epoch'))
    else:
        state_dict = ckpt
        ckpt_step = None

    model.load_state_dict(state_dict)
    model.eval()
    if ckpt_step is not None:
        print(f"Loaded checkpoint: {checkpoint_path} (iter {ckpt_step})")
    else:
        print(f"Loaded state dict: {checkpoint_path}")

    # Output directory
    if save_dir:
        import cv2 as cv2_lib
        cv2 = cv2_lib
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(os.path.join(save_dir, 'enhanced'), exist_ok=True)
        os.makedirs(os.path.join(save_dir, 'illum_maps'), exist_ok=True)

    # Metrics accumulators
    metrics = {name: [] for name in protocol.metric_names}
    model_kwargs = resolve_eval_model_kwargs(cfg)

    with torch.no_grad():
        for batch in tqdm(test_loader, desc='Evaluating'):
            lq = batch['lq'].to(device)
            gt = batch['gt'].to(device)
            filename = batch['filename'][0]

            enhanced, illum_map = model(lq, **model_kwargs)
            enhanced = enhanced.clamp(0, 1)

            # Compute metrics
            p = protocol.psnr_fn(enhanced[0], gt[0])
            s = protocol.ssim_fn(enhanced[0], gt[0])
            lp = lpips_score(
                enhanced[0],
                gt[0],
                device=device,
                net=protocol.lpips_backbone,
            )

            metrics['psnr'].append(p)
            metrics['ssim'].append(s)
            metrics['lpips'].append(lp)

            # Masked metrics (dark regions)
            metric_suffix = ''
            if protocol.include_masked_metrics:
                mp = masked_psnr(enhanced[0].cpu(), gt[0].cpu(), illum_map[0].cpu())
                ms = masked_ssim(enhanced[0].cpu(), gt[0].cpu(), illum_map[0].cpu())
                if mp is not None:
                    metrics['masked_psnr'].append(mp)
                if ms is not None:
                    metrics['masked_ssim'].append(ms)
                mp_str = f"{mp:.2f}" if mp is not None else "N/A"
                ms_str = f"{ms:.4f}" if ms is not None else "N/A"
                metric_suffix = f" mPSNR={mp_str} mSSIM={ms_str}"

            print(f"  {filename}: PSNR={p:.2f} SSIM={s:.4f} LPIPS={lp:.4f}"
                  f"{metric_suffix}")

            # Save outputs
            if save_dir:
                enh_np = enhanced[0].cpu().permute(1, 2, 0).numpy()
                enh_np = (enh_np * 255).clip(0, 255).astype(np.uint8)
                enh_bgr = cv2.cvtColor(enh_np, cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(save_dir, 'enhanced', f'{filename}.png'), enh_bgr)

                illum_np = illum_map[0, 0].cpu().numpy()
                illum_np = (illum_np * 255).clip(0, 255).astype(np.uint8)
                cv2.imwrite(os.path.join(save_dir, 'illum_maps', f'{filename}_illum.png'), illum_np)

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    for k, v in metrics.items():
        if v:
            avg = sum(v) / len(v)
            print(f"  {k:15s}: {avg:.4f}  (n={len(v)})")
    print("=" * 60)

    summary = build_eval_summary(
        cfg=cfg,
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        save_dir=save_dir,
        metrics=metrics,
        model_kwargs=model_kwargs,
        test_size=len(test_dataset),
        checkpoint_step=ckpt_step,
        checkpoint_meta=checkpoint_meta,
        metrics_protocol=protocol.name,
        protocol_metadata=protocol.summary_metadata,
    )
    if save_dir:
        metrics_path = write_eval_summary(summary, save_dir)
        print(f"Wrote metrics summary: {metrics_path}")
    return summary


def main():
    parser = argparse.ArgumentParser(description='MambaLLIE Evaluation')
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--save_dir', type=str, default=None, help='Directory to save enhanced images')
    parser.add_argument(
        '--metrics_protocol',
        type=str,
        default='locked_y_vgg',
        choices=['locked_y_vgg', 'rgb_alex'],
        help='Metric protocol: locked_y_vgg or rgb_alex',
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    evaluate(
        cfg,
        args.checkpoint,
        args.save_dir,
        config_path=args.config,
        metrics_protocol=args.metrics_protocol,
    )


if __name__ == '__main__':
    main()
