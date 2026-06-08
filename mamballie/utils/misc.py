"""Utility functions: config loading, checkpointing, logging setup."""

import logging
import os
import random

import numpy as np
import yaml
import torch


def load_config(path):
    """Load YAML config file."""
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def setup_logging(log_dir, name='mamballie'):
    """Set up file + console logging."""
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Avoid duplicate handlers on repeated calls
    if logger.handlers:
        return logger

    fmt = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')

    # Console
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File
    fh = logging.FileHandler(os.path.join(log_dir, 'train.log'))
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


def save_checkpoint(state, log_dir, filename='latest.pth'):
    """Save training checkpoint."""
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, filename)
    torch.save(state, path)
    return path


def set_random_seed(seed):
    """Set Python, NumPy, and Torch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_worker_init_fn(base_seed):
    """Create a deterministic DataLoader worker init function."""
    def _worker_init_fn(worker_id):
        worker_seed = base_seed + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return _worker_init_fn


def get_runtime_versions():
    """Collect runtime package versions for experiment metadata."""
    versions = {
        'torch': torch.__version__,
    }
    try:
        import torchvision
        versions['torchvision'] = torchvision.__version__
    except ImportError:
        versions['torchvision'] = None
    return versions


def build_phase1_checkpoint(iteration, model, best_psnr, ie_optimizer=None,
                            scaler=None, seed=None, versions=None):
    """Build a full Phase 1 checkpoint payload."""
    ckpt = {
        'iter': iteration,
        'model': model.state_dict(),
        'best_psnr': best_psnr,
    }
    if ie_optimizer is not None:
        ckpt['ie_optimizer'] = ie_optimizer.state_dict()
    if scaler is not None:
        ckpt['scaler'] = scaler.state_dict()
    if seed is not None:
        ckpt['seed'] = seed
    if versions is not None:
        ckpt['versions'] = dict(versions)
    return ckpt


def build_phase2_checkpoint(iteration, model, optimizer, best_psnr,
                            scaler=None, seed=None, versions=None):
    """Build a full Phase 2 checkpoint payload."""
    ckpt = {
        'iter': iteration,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'best_psnr': best_psnr,
    }
    if scaler is not None:
        ckpt['scaler'] = scaler.state_dict()
    if seed is not None:
        ckpt['seed'] = seed
    if versions is not None:
        ckpt['versions'] = dict(versions)
    return ckpt


def load_checkpoint(path, model, optimizer=None, ie_optimizer=None, scaler=None):
    """Load checkpoint and restore model/optimizer state.

    Returns:
        start_epoch: epoch to resume from.
        best_psnr: best validation PSNR so far.
    """
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model'])
    if optimizer is not None and 'optimizer' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer'])
    if ie_optimizer is not None and 'ie_optimizer' in ckpt:
        ie_optimizer.load_state_dict(ckpt['ie_optimizer'])
    if scaler is not None and 'scaler' in ckpt:
        scaler.load_state_dict(ckpt['scaler'])
    return ckpt.get('iter', ckpt.get('epoch', 0)), ckpt.get('best_psnr', 0.0)


def count_parameters(model):
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def get_gumbel_tau(current_iter, tau_start, tau_end, anneal_iters):
    """Compute Gumbel-Softmax temperature for current iteration."""
    if anneal_iters <= 0:
        return tau_end
    progress = min(current_iter / anneal_iters, 1.0)
    return tau_start - (tau_start - tau_end) * progress


import math


def cosine_restart_lr(current_iter, periods, base_lr, min_lr):
    """CosineAnnealingRestartCyclic LR schedule.

    Matches Retinexformer/RetinexMamba convention:
      Period 1 (e.g. 46K iters): fixed at base_lr
      Period 2 (e.g. 104K iters): cosine anneal from base_lr to min_lr

    Args:
        current_iter: Current training iteration (0-indexed).
        periods: List of [period1_iters, period2_iters].
        base_lr: Maximum learning rate.
        min_lr: Minimum learning rate at end of annealing.
    Returns:
        lr: Learning rate for this iteration.
    """
    p1, p2 = periods
    if current_iter < p1:
        # Period 1: fixed LR
        return base_lr
    else:
        # Period 2: cosine annealing
        t = current_iter - p1
        t = min(t, p2)  # clamp past total iters
        return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * t / p2))
