"""
Fine-tune from an existing checkpoint on clean data.

Useful for:
  - Correcting schema grounding after noisy training
  - Continuing a stage across Kaggle sessions
  - Adapting to a new domain

Usage:
    python scripts/finetune.py \
        --checkpoint checkpoints/best_moderate.pt \
        --stage simple \
        --steps 3000 \
        --lr_cap 6e-5
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from configs.config import model_cfg, train_cfg
from data.loader import load_datasets
from data.dataset import CurriculumSampler
from model.gpt import GPT
from training.trainer import train_stage
from training.checkpoint import load_checkpoint


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=str, required=True,
                   help='Path to checkpoint to fine-tune from')
    p.add_argument('--stage', type=str, default='simple',
                   choices=['simple', 'moderate', 'complex', 'highly_complex'],
                   help='Which stage data to fine-tune on')
    p.add_argument('--steps', type=int, default=3000,
                   help='Number of fine-tune steps')
    p.add_argument('--lr_cap', type=float, default=6e-5,
                   help='Maximum LR (prevents warmup spike on resume)')
    p.add_argument('--mode', type=str, default='full',
                   choices=['full', 'question', 'sql'],
                   help='Loss mode')
    p.add_argument('--local_step_offset', type=int, default=0,
                   help='For mid-stage resume: local steps already completed')
    return p.parse_args()


def main():
    args = parse_args()

    # ── Load datasets ─────────────────────────────────────────────────────────
    train_datasets, val_datasets = load_datasets()

    # ── Build model ───────────────────────────────────────────────────────────
    model     = GPT(model_cfg, mode=args.mode).to(train_cfg.device)
    optimizer = model.configure_optimizer(train_cfg)

    # ── Load checkpoint ───────────────────────────────────────────────────────
    global_step, _ = load_checkpoint(model, optimizer, args.checkpoint)
    global_step = 0  # reset for fine-tune

    # ── Force LR to fine-tune range ───────────────────────────────────────────
    for pg in optimizer.param_groups:
        pg['lr'] = args.lr_cap
    print(f'LR capped at {args.lr_cap}')

    # ── Build sampler ─────────────────────────────────────────────────────────
    sampler = CurriculumSampler(
        datasets={args.stage: train_datasets[args.stage]},
        active_stages=[args.stage],
        batch_size=train_cfg.batch_size,
        device=train_cfg.device,
        new_stage_ratio=1.0,
    )

    # ── Fine-tune ─────────────────────────────────────────────────────────────
    stage_idx_map = {'simple': 0, 'moderate': 1, 'complex': 2, 'highly_complex': 3}

    global_step, all_logs = train_stage(
        model, optimizer, sampler, val_datasets,
        stage_name=args.stage,
        stage_idx=stage_idx_map[args.stage],
        steps=args.steps,
        global_step=global_step,
        all_logs={},
        local_step_offset=args.local_step_offset,
        finetune_lr_cap=args.lr_cap,
    )

    print(f'\nFine-tune complete. Steps: {global_step:,}')


if __name__ == '__main__':
    main()
