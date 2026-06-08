"""MambaLLIE training script.

Two-phase iteration-based training (matches Retinexformer/RetinexMamba):
  Phase 1 (IE warm-up): Train only IE with L2 loss (~5K iters).
  Phase 2 (Joint):      Train full network with L_total (~150K iters).
                         CosineAnnealingRestartCyclic LR schedule.

Usage:
  python -m mamballie.train --config configs/lol_v1.yaml
  python -m mamballie.train --config configs/lol_v2_real.yaml
  python -m mamballie.train --config configs/lol_v2_synthetic.yaml
  python -m mamballie.train --config configs/lol_v1.yaml --resume experiments/lol_v1/latest_checkpoint.pth
"""

import argparse
import json
import math
import os
import time

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .archs import MambaLLIE
from .data import LOLDataset
from .losses import MambaLLIELoss, IEWarmupLoss
from .metrics import psnr_y
from .utils.misc import (
    load_config, setup_logging, save_checkpoint, load_checkpoint,
    count_parameters, get_gumbel_tau, cosine_restart_lr,
    set_random_seed, make_worker_init_fn, get_runtime_versions,
    build_phase1_checkpoint, build_phase2_checkpoint,
)
from .utils.probe_controls import compute_linear_warmup_scale, should_early_abort


def infinite_loader(dataloader):
    """Wrap a DataLoader to cycle indefinitely."""
    while True:
        for batch in dataloader:
            yield batch


@torch.no_grad()
def validate(model, val_loader, device, model_kwargs=None):
    """Compute average PSNR on validation set (full resolution)."""
    model.eval()
    total_psnr = 0.0
    count = 0
    model_kwargs = model_kwargs or {}

    for batch in val_loader:
        lq = batch['lq'].to(device)
        gt = batch['gt'].to(device)
        enhanced, _ = model(lq, **model_kwargs)
        enhanced = enhanced.clamp(0, 1)

        for i in range(lq.size(0)):
            total_psnr += psnr_y(enhanced[i], gt[i])
            count += 1

    model.train()
    return total_psnr / max(count, 1)


def train(cfg, resume_path=None):
    """Main training function."""
    train_cfg = cfg['training']
    data_cfg = cfg['data']
    loss_cfg = cfg['loss']
    log_cfg = cfg['logging']
    seed = train_cfg.get('seed')
    versions = get_runtime_versions()

    if seed is not None:
        set_random_seed(seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device}")

    # --- Paths ---
    dataset_name = data_cfg['dataset']
    log_dir = log_cfg['log_dir']
    os.makedirs(log_dir, exist_ok=True)

    latest_ckpt_path = os.path.join(log_dir, 'latest_checkpoint.pth')
    best_model_path = os.path.join(log_dir, 'best_model.pth')
    loss_log_path = os.path.join(log_dir, f'loss_log_{dataset_name}.csv')
    final_model_path = os.path.join(log_dir, 'final_model.pth')

    # TensorBoard — derive from log_dir to avoid collisions between experiments
    exp_name = os.path.basename(os.path.normpath(log_dir))
    tb_log_dir = os.path.join('runs', f'mamballie_{exp_name}')
    os.makedirs(tb_log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=tb_log_dir)
    print(f"[INFO] TensorBoard: {tb_log_dir}")

    logger = setup_logging(log_dir)
    if seed is not None:
        logger.info(f"Seed: {seed}")
        writer.add_text('Runtime/seed', str(seed), 0)
    logger.info(f"Runtime versions: {json.dumps(versions, sort_keys=True)}")
    writer.add_text('Runtime/versions', json.dumps(versions, sort_keys=True), 0)

    # --- Data ---
    print("[INFO] Loading datasets...")
    train_dataset = LOLDataset(
        data_cfg['root'], split='train',
        patch_size=data_cfg['train_patch_size'],
    )
    val_dataset = LOLDataset(data_cfg['root'], split='test')  # full resolution
    train_loader_generator = None
    worker_init_fn = None
    if seed is not None:
        train_loader_generator = torch.Generator()
        train_loader_generator.manual_seed(seed)
        worker_init_fn = make_worker_init_fn(seed)
    train_loader = DataLoader(
        train_dataset, batch_size=data_cfg['batch_size'],
        shuffle=True, num_workers=data_cfg['num_workers'],
        pin_memory=True, drop_last=True,
        worker_init_fn=worker_init_fn,
        generator=train_loader_generator,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1, shuffle=False,
        num_workers=2, pin_memory=True,
    )
    print(f"[INFO] Train: {len(train_dataset)} pairs, Val: {len(val_dataset)} pairs")
    logger.info(f"Train: {len(train_dataset)} pairs, Val: {len(val_dataset)} pairs")

    # --- Model ---
    print("[INFO] Initializing MambaLLIE...")
    model = MambaLLIE.from_config(cfg).to(device)
    total_params, trainable_params = count_parameters(model)
    print(f"[INFO] Params: {total_params / 1e6:.2f}M total, {trainable_params / 1e6:.2f}M trainable")
    logger.info(f"Params: {total_params / 1e6:.2f}M total, {trainable_params / 1e6:.2f}M trainable")

    # --- Losses ---
    ie_loss_fn = IEWarmupLoss().to(device)
    joint_loss_fn = MambaLLIELoss(
        lambda_percep=loss_cfg['lambda_percep'],
        lambda_illum_consist=loss_cfg['lambda_illum_consist'],
        lambda_illum_smooth=loss_cfg['lambda_illum_smooth'],
        charbonnier_eps=loss_cfg['charbonnier_eps'],
    ).to(device)

    # --- AMP ---
    use_amp = train_cfg.get('use_amp', True) and device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    # --- Iteration counts ---
    phase1_iters = train_cfg['phase1_iters']
    phase2_iters = train_cfg['phase2_iters']
    total_iters = phase1_iters + phase2_iters

    # --- Resume ---
    start_iter = 0
    best_psnr = 0.0
    loss_history = []

    ckpt_path = resume_path or (latest_ckpt_path if os.path.exists(latest_ckpt_path) else None)
    ckpt = None
    if ckpt_path and os.path.isfile(ckpt_path):
        print(f"[INFO] Resuming from: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'])
        start_iter = ckpt.get('iter', 0)
        best_psnr = ckpt.get('best_psnr', 0.0)
        print(f"[INFO] Resumed at iter {start_iter}, best PSNR: {best_psnr:.2f} dB")
        logger.info(f"Resumed at iter {start_iter}, best PSNR: {best_psnr:.2f}")
        if os.path.exists(loss_log_path):
            loss_history = pd.read_csv(loss_log_path).to_dict('records')
    else:
        print("[INFO] Starting training from scratch.")

    print(f"[INFO] Training [{dataset_name}] — Phase 1: {phase1_iters} iters, Phase 2: {phase2_iters} iters, Total: {total_iters}")

    data_iter = infinite_loader(train_loader)

    # ========== PHASE 1: IE Warm-up ==========
    if start_iter < phase1_iters:
        print(f"[INFO] === Phase 1: IE Warm-up (iter {start_iter}—{phase1_iters}) ===")
        logger.info(f"Phase 1: IE Warm-up (iter {start_iter}-{phase1_iters})")

        ie_optimizer = torch.optim.AdamW(
            model.ie.parameters(), lr=train_cfg['base_lr'],
            betas=(0.9, 0.999), weight_decay=train_cfg['weight_decay'],
        )
        if ckpt is not None and start_iter < phase1_iters:
            if 'ie_optimizer' in ckpt:
                try:
                    ie_optimizer.load_state_dict(ckpt['ie_optimizer'])
                    print("[INFO] Restored Phase 1 optimizer state.")
                except Exception:
                    print("[INFO] Could not restore Phase 1 optimizer state, using fresh optimizer.")
            if 'scaler' in ckpt:
                try:
                    scaler.load_state_dict(ckpt['scaler'])
                    print("[INFO] Restored AMP scaler state.")
                except Exception:
                    print("[INFO] Could not restore AMP scaler state, using fresh scaler.")

        model.ie.train()
        running_loss = 0.0
        log_interval = log_cfg['log_interval']
        t0 = time.time()

        pbar = tqdm(
            range(start_iter, phase1_iters),
            desc=f"Phase 1 IE ({dataset_name})",
            initial=start_iter, total=phase1_iters,
        )

        for it in pbar:
            batch = next(data_iter)
            lq = batch['lq'].to(device, non_blocking=True)
            gt = batch['gt'].to(device, non_blocking=True)

            with torch.amp.autocast('cuda', enabled=use_amp):
                illum_map = model.ie(lq)
                loss = ie_loss_fn(illum_map, lq, gt)

            ie_optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(ie_optimizer)
            scaler.update()

            running_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.6f}")

            # Cosine LR decay for Phase 1
            p1_progress = (it + 1) / phase1_iters
            p1_lr = train_cfg['min_lr'] + 0.5 * (train_cfg['base_lr'] - train_cfg['min_lr']) * (1 + math.cos(math.pi * p1_progress))
            for pg in ie_optimizer.param_groups:
                pg['lr'] = p1_lr

            # Logging
            if (it + 1) % log_interval == 0:
                avg = running_loss / log_interval
                elapsed = time.time() - t0
                writer.add_scalar('Loss/phase1_ie', avg, it + 1)
                writer.add_scalar('LR/phase1_ie', ie_optimizer.param_groups[0]['lr'], it + 1)
                print(f"\n  [P1] iter {it+1}/{phase1_iters} | ie_loss: {avg:.6f} | {elapsed:.1f}s")
                logger.info(f"P1 iter {it+1} ie_loss={avg:.6f}")
                loss_history.append({
                    'iter': it + 1, 'phase': 'P1',
                    'ie_loss': avg, 'lr': ie_optimizer.param_groups[0]['lr'],
                })
                running_loss = 0.0
                t0 = time.time()

            # Periodic checkpoint
            if (it + 1) % log_cfg['save_interval'] == 0 or (it + 1) == phase1_iters:
                torch.save(
                    build_phase1_checkpoint(
                        iteration=it + 1,
                        model=model,
                        best_psnr=best_psnr,
                        ie_optimizer=ie_optimizer,
                        scaler=scaler,
                        seed=seed,
                        versions=versions,
                    ),
                    latest_ckpt_path,
                )

            # Visualize IE output progress
            if (it + 1) % (log_interval * 5) == 0 or (it + 1) == phase1_iters:
                with torch.no_grad():
                    sample_illum = model.ie(lq[:1])
                    writer.add_images('Phase1/Input', lq[:1], it + 1)
                    writer.add_images('Phase1/Illum_Map', sample_illum[:1], it + 1)

        # Save loss log
        pd.DataFrame(loss_history).to_csv(loss_log_path, index=False)
        print(f"[INFO] Phase 1 complete.")

    # ========== PHASE 2: Joint Training ==========
    phase2_start_iter = max(start_iter, phase1_iters)
    print(f"[INFO] === Phase 2: Joint Training (iter {phase2_start_iter}—{total_iters}) ===")
    logger.info(f"Phase 2: Joint (iter {phase2_start_iter}-{total_iters})")

    # Optimizer with separate LR groups
    restorer_params = list(model.restorer.parameters())
    ie_params = list(model.ie.parameters())
    optimizer = torch.optim.AdamW([
        {'params': restorer_params, 'lr': train_cfg['base_lr']},
        {'params': ie_params, 'lr': train_cfg['ie_lr']},
    ], betas=(0.9, 0.999), weight_decay=train_cfg['weight_decay'])

    # Restore optimizer state if resuming in Phase 2
    if ckpt is not None and start_iter >= phase1_iters:
        if 'optimizer' in ckpt:
            try:
                optimizer.load_state_dict(ckpt['optimizer'])
                print("[INFO] Restored optimizer state.")
            except Exception:
                print("[INFO] Could not restore optimizer state, using fresh optimizer.")
        if 'scaler' in ckpt:
            try:
                scaler.load_state_dict(ckpt['scaler'])
                print("[INFO] Restored AMP scaler state.")
            except Exception:
                print("[INFO] Could not restore AMP scaler state, using fresh scaler.")

    scheduler_periods = train_cfg['scheduler_periods']
    warmup_iters = train_cfg['warmup_iters']
    log_interval = log_cfg['log_interval']
    val_interval = log_cfg['val_interval']
    save_interval = log_cfg['save_interval']

    model.train()
    running_loss = 0.0
    running_losses = {}
    n_accum = 0
    total_skip_count = 0
    interval_skip_count = 0
    val_skip_count = 0
    t0 = time.time()
    recent_val_psnrs = []
    aborted_early = False
    abort_reason = None
    last_finite_loss_dict = None
    nan_batch_dumped = False

    pbar = tqdm(
        range(phase2_start_iter, total_iters),
        desc=f"Phase 2 Joint ({dataset_name})",
        initial=phase2_start_iter - phase1_iters,
        total=phase2_iters,
    )

    for it in pbar:
        # Iteration within Phase 2 (0-indexed)
        p2_iter = it - phase1_iters

        # LR schedule: warmup then cosine restart cyclic
        if p2_iter < warmup_iters:
            # Linear warmup
            warmup_factor = (p2_iter + 1) / warmup_iters
            lr_restorer = train_cfg['base_lr'] * warmup_factor
            lr_ie = train_cfg['ie_lr'] * warmup_factor
        else:
            lr_restorer = cosine_restart_lr(
                p2_iter - warmup_iters, scheduler_periods,
                train_cfg['base_lr'], train_cfg['min_lr'],
            )
            lr_ie = cosine_restart_lr(
                p2_iter - warmup_iters, scheduler_periods,
                train_cfg['ie_lr'], train_cfg['min_lr'] * 0.1,
            )
        optimizer.param_groups[0]['lr'] = lr_restorer
        optimizer.param_groups[1]['lr'] = lr_ie

        # Gumbel temperature
        tau = get_gumbel_tau(
            p2_iter, train_cfg['gumbel_tau_start'],
            train_cfg['gumbel_tau_end'], train_cfg['gumbel_anneal_iters'],
        )

        # Module warmup scale: illumination modules gradually activate
        # module_scale = 0 → pure SSM backbone (like ablation_base)
        # module_scale = 1 → full IA-ASE / Δ/B modulation
        mod_warmup_start = train_cfg.get('module_warmup_start')
        mod_warmup_end = train_cfg.get('module_warmup_end')
        if mod_warmup_start is not None and mod_warmup_end is not None:
            module_scale = compute_linear_warmup_scale(
                current_iter=p2_iter,
                start_iter=mod_warmup_start,
                end_iter=mod_warmup_end,
            )
        else:
            module_scale = 1.0

        # Illum loss warmup: scale illum loss weights in sync with module activation
        illum_loss_scale = module_scale  # tied to module_scale by default
        if train_cfg.get('illum_loss_warmup_start') is not None:
            il_start = train_cfg['illum_loss_warmup_start']
            il_end = train_cfg.get('illum_loss_warmup_end', il_start)
            illum_loss_scale = compute_linear_warmup_scale(
                current_iter=p2_iter,
                start_iter=il_start,
                end_iter=il_end,
            )

        detach_illum = train_cfg.get('detach_illum_for_restorer', False)

        # Forward
        batch = next(data_iter)
        lq = batch['lq'].to(device, non_blocking=True)
        gt = batch['gt'].to(device, non_blocking=True)

        with torch.amp.autocast('cuda', enabled=use_amp):
            enhanced, illum_map = model(lq, tau=tau,
                                        module_scale=module_scale,
                                        detach_illum=detach_illum)

        # Loss in float32 (VGG + Charbonnier unstable in fp16)
        # Scale illumination losses during warmup period
        loss, loss_dict = joint_loss_fn(
            enhanced.float(), gt.float(), illum_map.float(), lq.float(),
            illum_loss_scale=illum_loss_scale,
        )

        # NaN/Inf safety — detect early instead of training 100K dead iters
        if torch.isnan(loss) or torch.isinf(loss):
            total_skip_count += 1
            interval_skip_count += 1
            val_skip_count += 1
            if not nan_batch_dumped:
                dump_path = os.path.join(log_dir, f'nan_batch_iter{it + 1}.pt')
                torch.save({
                    'iter': it + 1,
                    'lq': lq.detach().cpu(),
                    'gt': gt.detach().cpu(),
                    'tau': tau,
                    'module_scale': module_scale,
                    'illum_loss_scale': illum_loss_scale,
                    'scaler_scale': float(scaler.get_scale()),
                    'last_finite_loss_dict': last_finite_loss_dict,
                }, dump_path)
                nan_batch_dumped = True
                logger.warning("Saved first NaN/Inf batch dump to %s", dump_path)
            logger.warning(
                "NaN/Inf loss at iter %d, scale=%d. Skipping. "
                "interval_skip_count=%d total_skip_count=%d",
                it + 1, int(scaler.get_scale()),
                interval_skip_count, total_skip_count,
            )
            optimizer.zero_grad(set_to_none=True)
            continue

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()

        if train_cfg.get('grad_clip_norm'):
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), train_cfg['grad_clip_norm'])

        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        last_finite_loss_dict = dict(loss_dict)
        n_accum += 1
        for k, v in loss_dict.items():
            running_losses[k] = running_losses.get(k, 0.0) + v
        pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr_restorer:.2e}")

        # --- Periodic logging ---
        if (it + 1) % log_interval == 0:
            if n_accum > 0:
                avg_loss = running_loss / n_accum
                avg_losses = {k: v / n_accum for k, v in running_losses.items()}
            else:
                avg_loss = float('nan')
                avg_losses = {}
                logger.warning(
                    "All batches skipped in logging interval ending at iter %d. "
                    "interval_skip_count=%d total_skip_count=%d",
                    it + 1, interval_skip_count, total_skip_count,
                )
            elapsed = time.time() - t0

            writer.add_scalar('Loss/train', avg_loss, it + 1)
            for k, v in avg_losses.items():
                writer.add_scalar(f'Loss/{k}', v, it + 1)
            writer.add_scalar('Train/skip_count', interval_skip_count, it + 1)
            writer.add_scalar('Train/total_skip_count', total_skip_count, it + 1)
            writer.add_scalar('Train/tau', tau, it + 1)
            writer.add_scalar('Train/module_scale', module_scale, it + 1)
            writer.add_scalar('Train/illum_loss_scale', illum_loss_scale, it + 1)
            writer.add_scalar('LR/restorer', lr_restorer, it + 1)
            writer.add_scalar('LR/ie', lr_ie, it + 1)

            parts = [f"total:{avg_loss:.6f}"]
            for k in sorted(avg_losses):
                if k != 'total':
                    parts.append(f"{k}:{avg_losses[k]:.6f}")
            parts.append(f"skip_count:{interval_skip_count}")
            loss_str = " | ".join(parts)
            print(f"\n  [P2] iter {it+1}/{total_iters} | {loss_str} | tau:{tau:.3f} | {elapsed:.1f}s")
            logger.info(
                "P2 iter %d loss=%s tau=%.3f skip_count=%d total_skip_count=%d",
                it + 1,
                f"{avg_loss:.6f}" if not math.isnan(avg_loss) else "nan",
                tau,
                interval_skip_count,
                total_skip_count,
            )

            loss_history.append({
                'iter': it + 1, 'phase': 'P2',
                'train_loss': avg_loss, 'tau': tau,
                'lr_restorer': lr_restorer, 'lr_ie': lr_ie,
                'skip_count': interval_skip_count,
                'total_skip_count': total_skip_count,
                **avg_losses,
            })

            running_loss = 0.0
            running_losses = {}
            n_accum = 0
            interval_skip_count = 0
            t0 = time.time()

        # --- Validation ---
        if (it + 1) % val_interval == 0:
            val_model_kwargs = {
                'tau': tau,
                'module_scale': module_scale,
                'detach_illum': detach_illum,
            }
            val_psnr = validate(model, val_loader, device, model_kwargs=val_model_kwargs)
            writer.add_scalar('Val/PSNR', val_psnr, it + 1)
            writer.add_scalar('Val/skip_count', val_skip_count, it + 1)
            print(f"\n  [VAL] iter {it+1} | PSNR: {val_psnr:.2f} dB | skip_count: {val_skip_count}")
            logger.info(
                "Val iter %d PSNR=%.2f skip_count=%d total_skip_count=%d",
                it + 1, val_psnr, val_skip_count, total_skip_count,
            )

            # Validation images
            with torch.no_grad():
                model.eval()
                sample = next(iter(val_loader))
                s_lq = sample['lq'][:1].to(device)
                s_gt = sample['gt'][:1].to(device)
                s_enh, s_illum = model(s_lq, **val_model_kwargs)
                s_enh = s_enh.clamp(0, 1)
                writer.add_images('Val/Input', s_lq, it + 1)
                writer.add_images('Val/Enhanced', s_enh, it + 1)
                writer.add_images('Val/GT', s_gt, it + 1)
                writer.add_images('Val/Illum', s_illum, it + 1)
                model.train()

            # Best model
            if val_psnr > best_psnr:
                print(f"  [INFO] PSNR improved {best_psnr:.2f} -> {val_psnr:.2f}. Saving best.")
                best_psnr = val_psnr
                torch.save(model.state_dict(), best_model_path)
                save_checkpoint(
                    build_phase2_checkpoint(
                        iteration=it + 1,
                        model=model,
                        optimizer=optimizer,
                        best_psnr=best_psnr,
                        scaler=scaler,
                        seed=seed,
                        versions=versions,
                    ),
                    log_dir,
                    'best_checkpoint.pth',
                )
                logger.info(f"New best PSNR: {best_psnr:.2f}")

            # Save loss log at validation points
            pd.DataFrame(loss_history).to_csv(loss_log_path, index=False)

            recent_val_psnrs.append(val_psnr)
            val_skip_count = 0
            if should_early_abort(
                current_p2_iter=p2_iter,
                recent_val_psnrs=recent_val_psnrs,
                psnr_floor=train_cfg.get('early_abort_psnr_floor'),
                after_p2_iter=train_cfg.get('early_abort_after_p2_iter'),
                patience=train_cfg.get('early_abort_patience'),
            ):
                aborted_early = True
                abort_reason = (
                    f"Early abort at p2_iter={p2_iter}: last "
                    f"{train_cfg.get('early_abort_patience')} val PSNRs below "
                    f"{train_cfg.get('early_abort_psnr_floor')}"
                )
                print(f"  [EARLY-ABORT] {abort_reason}")
                logger.info(abort_reason)
                torch.save(
                    build_phase2_checkpoint(
                        iteration=it + 1,
                        model=model,
                        optimizer=optimizer,
                        best_psnr=best_psnr,
                        scaler=scaler,
                        seed=seed,
                        versions=versions,
                    ),
                    latest_ckpt_path,
                )
                break

        # --- Periodic checkpoint ---
        if (it + 1) % save_interval == 0:
            checkpoint_state = build_phase2_checkpoint(
                iteration=it + 1,
                model=model,
                optimizer=optimizer,
                best_psnr=best_psnr,
                scaler=scaler,
                seed=seed,
                versions=versions,
            )
            torch.save(checkpoint_state, latest_ckpt_path)
            save_checkpoint(checkpoint_state, log_dir, f'iter_{it+1}.pth')
            torch.save(model.state_dict(), final_model_path)

    # --- Cleanup ---
    writer.close()
    torch.save(model.state_dict(), final_model_path)
    pd.DataFrame(loss_history).to_csv(loss_log_path, index=False)
    if aborted_early:
        print(f"[INFO] Training stopped early [{dataset_name}]. {abort_reason}")
        logger.info(f"Training stopped early. {abort_reason}")
    print(f"[INFO] Training complete [{dataset_name}]. Best PSNR: {best_psnr:.2f} dB")
    print(f"[INFO] Final model: {final_model_path}")
    print(f"[INFO] Best model: {best_model_path}")
    logger.info(
        "Training complete. Best PSNR: %.2f total_skip_count=%d",
        best_psnr, total_skip_count,
    )


def main():
    parser = argparse.ArgumentParser(description='MambaLLIE Training')
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume')
    args = parser.parse_args()

    cfg = load_config(args.config)
    train(cfg, args.resume)


if __name__ == '__main__':
    main()
