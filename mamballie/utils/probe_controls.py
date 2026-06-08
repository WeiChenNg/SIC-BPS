"""Helpers for short-probe conditioning schedules and early-abort logic."""


def compute_linear_warmup_scale(current_iter, start_iter, end_iter):
    """Linearly ramp from 0 to 1 inside [start_iter, end_iter]."""
    if end_iter <= start_iter:
        return 1.0 if current_iter >= start_iter else 0.0
    if current_iter < start_iter:
        return 0.0
    if current_iter >= end_iter:
        return 1.0
    return (current_iter - start_iter) / float(end_iter - start_iter)


def should_apply_conditioning(stage, scope):
    """Whether a conditioning branch should be active at the given stage."""
    if scope == "all":
        return True
    if scope == "bottleneck":
        return stage == "bottleneck"
    if scope == "encoder_bottleneck":
        return stage in {"encoder", "bottleneck"}
    raise ValueError(f"Unsupported conditioning_scope: {scope}")


def should_early_abort(current_p2_iter, recent_val_psnrs, psnr_floor,
                       after_p2_iter, patience):
    """Abort after `patience` consecutive low-PSNR validations."""
    if psnr_floor is None or after_p2_iter is None or patience is None:
        return False
    if current_p2_iter < after_p2_iter:
        return False
    if len(recent_val_psnrs) < patience:
        return False
    window = recent_val_psnrs[-patience:]
    return all(psnr < psnr_floor for psnr in window)
