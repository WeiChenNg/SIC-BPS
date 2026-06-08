"""Helpers for final main-table evaluation manifests and aggregation."""

from __future__ import annotations

import csv
import os
import statistics


METRIC_FIELDS = ['psnr', 'ssim', 'lpips', 'masked_psnr', 'masked_ssim']


def load_eval_manifest(path):
    """Load the final main-table evaluation manifest."""
    with open(path, 'r', newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        rows = []
        for row in reader:
            parsed = dict(row)
            parsed['seed'] = int(parsed['seed'])
            rows.append(parsed)
    return rows


def _metric_stats(rows, field):
    values = [row[field] for row in rows if row.get(field) is not None]
    if not values:
        return None, None, 0
    mean = float(sum(values) / len(values))
    std = float(statistics.stdev(values)) if len(values) > 1 else 0.0
    return mean, std, len(values)


def aggregate_seed_rows(rows):
    """Aggregate per-seed evaluation rows into dataset/family summaries."""
    grouped = {}
    for row in rows:
        key = (row['dataset_group'], row['variant'])
        grouped.setdefault(key, []).append(row)

    summaries = []
    for (dataset_group, variant), group_rows in sorted(grouped.items()):
        summary = {
            'dataset_group': dataset_group,
            'variant': variant,
            'num_seeds': len(group_rows),
        }
        for metric_name in METRIC_FIELDS:
            mean, std, n = _metric_stats(group_rows, metric_name)
            summary[f'{metric_name}_mean'] = mean
            summary[f'{metric_name}_std'] = std
            summary[f'{metric_name}_n'] = n
        summaries.append(summary)
    return summaries


def format_mean_std(mean, std, precision=2):
    """Format mean ± std for paper-facing tables."""
    if mean is None:
        return 'N/A'
    if std is None:
        return f'{mean:.{precision}f}'
    return f'{mean:.{precision}f} ± {std:.{precision}f}'


def render_markdown_summary(summary_rows):
    """Render aggregated summary rows as a markdown table."""
    lines = [
        '| Dataset | Variant | Seeds | PSNR | SSIM | LPIPS | masked PSNR | masked SSIM |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in summary_rows:
        lines.append(
            '| {dataset_group} | {variant} | {num_seeds} | {psnr} | {ssim} | {lpips} | {masked_psnr} | {masked_ssim} |'.format(
                dataset_group=row['dataset_group'],
                variant=row['variant'],
                num_seeds=row['num_seeds'],
                psnr=format_mean_std(row['psnr_mean'], row['psnr_std']),
                ssim=format_mean_std(row['ssim_mean'], row['ssim_std'], precision=4),
                lpips=format_mean_std(row['lpips_mean'], row['lpips_std'], precision=4),
                masked_psnr=format_mean_std(row['masked_psnr_mean'], row['masked_psnr_std']),
                masked_ssim=format_mean_std(row['masked_ssim_mean'], row['masked_ssim_std'], precision=4),
            )
        )
    return '\n'.join(lines) + '\n'


def load_metrics_json(path):
    """Load one metrics.json payload."""
    import json

    with open(path, 'r') as handle:
        return json.load(handle)


def load_seed_rows_from_manifest(manifest_rows):
    """Load per-seed metrics rows based on manifest save_dir locations."""
    rows = []
    missing = []
    for row in manifest_rows:
        metrics_path = os.path.join(row['save_dir'], 'metrics.json')
        if not os.path.exists(metrics_path):
            missing.append({**row, 'metrics_path': metrics_path})
            continue
        metrics = load_metrics_json(metrics_path)
        seed_row = dict(row)
        for metric_name in METRIC_FIELDS:
            seed_row[metric_name] = metrics.get(metric_name)
        seed_row['test_size'] = metrics.get('test_size')
        seed_row['tau'] = metrics.get('tau')
        seed_row['module_scale'] = metrics.get('module_scale')
        rows.append(seed_row)
    return rows, missing
