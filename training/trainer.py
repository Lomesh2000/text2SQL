"""
Core training loop — get_lr, evaluate, train_stage.
"""

import math
import time
import torch
from tqdm import tqdm

from configs.config import train_cfg, STAGE_LEVELS
from training.checkpoint import save_checkpoint

DTYPE_MAP = {
    'float32':  torch.float32,
    'bfloat16': torch.bfloat16,
    'float16':  torch.float16,
}
dtype  = DTYPE_MAP[train_cfg.dtype]
scaler = torch.amp.GradScaler('cuda', enabled=(train_cfg.dtype != 'float32'))


def get_lr(local_step: int, total_steps: int, warmup: int,
           lr_max: float, lr_min: float) -> float:
    """
    Cosine LR schedule with linear warmup.
    Each stage gets its own fresh schedule via local_step_offset.
    """
    warmup = min(warmup, max(1, total_steps // 10))
    if local_step < warmup:
        return lr_max * local_step / warmup
    if local_step >= total_steps:
        return lr_min
    progress = (local_step - warmup) / max(total_steps - warmup, 1)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model, stage_idx: int, val_datasets: dict) -> dict:
    """
    Evaluate on val sets for all stages seen so far.
    Shows how earlier-stage knowledge is retained as training progresses.
    """
    model.eval()
    results = {}

    for i, level in enumerate(STAGE_LEVELS[:stage_idx + 1]):
        if level not in val_datasets:
            continue
        ds     = val_datasets[level]
        losses = []
        for _ in range(train_cfg.eval_batches):
            X, Y = ds.get_batch(train_cfg.batch_size, train_cfg.device)
            with torch.amp.autocast(train_cfg.device, dtype=dtype):
                _, loss, _ = model(X, Y)
            losses.append(loss.item())
        results[level] = sum(losses) / len(losses)

    model.train()
    return results


def train_stage(
    model,
    optimizer,
    sampler,
    val_datasets:      dict,
    stage_name:        str,
    stage_idx:         int,
    steps:             int,
    global_step:       int,
    all_logs:          dict,
    local_step_offset: int = 0,
    finetune_lr_cap:   float = None,
) -> tuple:
    """
    Train for exactly `steps` steps on current curriculum stage.

    Args:
        model             : GPT model
        optimizer         : AdamW optimizer
        sampler           : CurriculumSampler
        val_datasets      : dict of val AlignedSQLDataset per level
        stage_name        : name of current stage (e.g. 'moderate')
        stage_idx         : index 0-3
        steps             : number of steps to train
        global_step       : current global step counter
        all_logs          : running log dict
        local_step_offset : for resume — how many local steps already done
        finetune_lr_cap   : if set, caps LR at this value (for fine-tuning)

    Returns:
        (global_step, all_logs)
    """
    block_size = train_cfg.block_sizes[stage_name]
    print(f'\n{"="*65}')
    print(f'  Stage {stage_idx+1}/4 : {stage_name}')
    print(f'  Steps      : {steps:,}')
    print(f'  Block size : {block_size}  (Sequence Length Warmup)')
    print(f'  Active data: {sampler.active_stages}')
    print(f'  Weights    : {[round(w, 2) for w in sampler.weights]}')
    print(f'{"="*65}')

    model.train()
    stage_losses  = []
    stage_vals    = []
    best_val_loss = float('inf')
    running_loss  = 0.0

    pbar = tqdm(range(steps), desc=stage_name, dynamic_ncols=True, miniters=10)
    current_val_loss = 'N/A'

    for local_step in pbar:
        # ── LR ────────────────────────────────────────────────────────────────
        lr = get_lr(
            local_step + local_step_offset,
            steps + local_step_offset,
            train_cfg.warmup_steps,
            train_cfg.learning_rate,
            train_cfg.min_lr,
        )
        if finetune_lr_cap is not None:
            lr = min(lr, finetune_lr_cap)
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        # ── Gradient accumulation ──────────────────────────────────────────────
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(train_cfg.grad_accum):
            X, Y = sampler.get_batch()
            with torch.amp.autocast(train_cfg.device, dtype=dtype):
                _, loss, _ = model(X, Y)
                loss = loss / train_cfg.grad_accum
            scaler.scale(loss).backward()
            accum_loss += loss.item()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        running_loss += accum_loss
        stage_losses.append(accum_loss)
        global_step  += 1

        # ── Log ───────────────────────────────────────────────────────────────
        if (local_step + 1) % train_cfg.log_interval == 0:
            avg_loss     = running_loss / train_cfg.log_interval
            running_loss = 0.0
            pbar.set_postfix({
                'loss':   f'{avg_loss:.4f}',
                'val':    current_val_loss,
                'lr':     f'{lr:.2e}',
                'global': global_step,
            })

        # ── Eval ──────────────────────────────────────────────────────────────
        if (local_step + 1) % train_cfg.eval_interval == 0:
            val     = evaluate(model, stage_idx, val_datasets)
            overall = sum(val.values()) / len(val) if val else 0
            current_val_loss = f'{overall:.4f}'

            pbar.write(f'\n  ── Eval @ step {local_step+1} (global {global_step}) ──')
            for lvl, v in val.items():
                bar = '█' * max(1, int((8 - v) * 2))
                pbar.write(f'    {lvl:<20} {v:.4f}  {bar}')
            pbar.write(f'    {"overall":<20} {overall:.4f}')

            if overall < best_val_loss:
                best_val_loss = overall
                save_checkpoint(model, optimizer,
                                f'best_{stage_name}', stage_name,
                                global_step, best_val_loss, all_logs)
                pbar.write('    [SAVED best checkpoint]')
            elif overall > best_val_loss * 1.10:
                pbar.write(f'    [WARNING] Val {overall:.4f} > best {best_val_loss:.4f} — overfitting')

            stage_vals.append({
                'step': local_step + 1, 'global': global_step,
                'overall': overall, **val,
            })

        # ── Periodic save ─────────────────────────────────────────────────────
        if (local_step + 1) % train_cfg.save_interval == 0:
            save_checkpoint(model, optimizer,
                            f'stage{stage_idx+1}_{stage_name}_step{local_step+1}',
                            stage_name, global_step, best_val_loss, all_logs)

    pbar.close()

    # ── End of stage ──────────────────────────────────────────────────────────
    final_val     = evaluate(model, stage_idx, val_datasets)
    final_overall = sum(final_val.values()) / len(final_val) if final_val else 0

    save_checkpoint(model, optimizer,
                    f'stage{stage_idx+1}_{stage_name}_final',
                    stage_name, global_step, best_val_loss, all_logs)

    all_logs[stage_name] = {
        'train_losses':  stage_losses,
        'val_results':   stage_vals,
        'final_val':     final_val,
        'final_overall': final_overall,
        'best_val_loss': best_val_loss,
    }

    print(f'\n  Stage {stage_idx+1} complete')
    print(f'  Best val loss : {best_val_loss:.4f}')
    print(f'  Final val     : {final_overall:.4f}')
    print(f'  Checkpoint    : checkpoints/stage{stage_idx+1}_{stage_name}_final.pt')

    return global_step, all_logs
