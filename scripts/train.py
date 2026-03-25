"""
Full curriculum training script.

Runs all 4 stages sequentially:
  Stage 0 — simple       (mode=full)
  Stage 1 — moderate     (mode=full)
  Stage 2 — complex      (mode=question)
  Stage 3 — highly_complex (mode=sql)

Each stage loads the best checkpoint from the previous stage.

Usage:
    python scripts/train.py
    python scripts/train.py --start_stage 1   # resume from Stage 1
"""

import sys
import argparse
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from configs.config import model_cfg, train_cfg, STAGE_LEVELS
from data.loader import load_datasets
from data.dataset import CurriculumSampler
from model.gpt import GPT
from training.trainer import train_stage
from training.checkpoint import load_checkpoint


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--start_stage', type=int, default=0,
                   help='Stage to start from (0-3). Loads best checkpoint from previous stage.')
    return p.parse_args()


def main():
    args = parse_args()

    # ── Load datasets ─────────────────────────────────────────────────────────
    train_datasets, val_datasets = load_datasets()

    # ── Stage configs ─────────────────────────────────────────────────────────
    stage_configs = [
        {
            'name':       'simple',
            'idx':        0,
            'mode':       'full',
            'stages':     ['simple'],
            'ratio':      1.0,
            'prev_ckpt':  None,
        },
        {
            'name':       'moderate',
            'idx':        1,
            'mode':       'full',
            'stages':     ['simple', 'moderate'],
            'ratio':      0.7,
            'prev_ckpt':  'checkpoints/best_simple.pt',
        },
        {
            'name':       'complex',
            'idx':        2,
            'mode':       'question',
            'stages':     ['simple', 'moderate', 'complex'],
            'ratio':      0.7,
            'prev_ckpt':  'checkpoints/best_moderate.pt',
        },
        {
            'name':       'highly_complex',
            'idx':        3,
            'mode':       'sql',
            'stages':     STAGE_LEVELS,
            'ratio':      0.5,
            'prev_ckpt':  'checkpoints/best_complex.pt',
        },
    ]

    global_step = 0
    all_logs    = {}
    model       = None
    optimizer   = None

    for cfg in stage_configs[args.start_stage:]:
        # ── Build or update model ──────────────────────────────────────────────
        if model is None:
            model     = GPT(model_cfg, mode=cfg['mode']).to(train_cfg.device)
            optimizer = model.configure_optimizer(train_cfg)
            n_par     = model.n_params()
            print(f'Model: {n_par/1e6:.2f}M parameters')
        else:
            model.mode = cfg['mode']

        # ── Load previous stage best checkpoint ────────────────────────────────
        if cfg['prev_ckpt'] and Path(cfg['prev_ckpt']).exists():
            print(f'\nLoading {cfg["prev_ckpt"]} before Stage {cfg["idx"]}...')
            load_checkpoint(model, optimizer, cfg['prev_ckpt'])
            global_step = 0  # reset — each stage has its own LR schedule

        # ── Build sampler ──────────────────────────────────────────────────────
        sampler = CurriculumSampler(
            datasets={k: train_datasets[k] for k in cfg['stages']
                      if k in train_datasets},
            active_stages=[k for k in cfg['stages'] if k in train_datasets],
            batch_size=train_cfg.batch_size,
            device=train_cfg.device,
            new_stage_ratio=cfg['ratio'],
        )

        # ── Train ──────────────────────────────────────────────────────────────
        global_step, all_logs = train_stage(
            model, optimizer, sampler, val_datasets,
            stage_name=cfg['name'],
            stage_idx=cfg['idx'],
            steps=train_cfg.steps_per_stage[cfg['name']],
            global_step=global_step,
            all_logs=all_logs,
        )

    print('\n' + '='*65)
    print('ALL CURRICULUM STAGES COMPLETE')
    print('='*65)
    for stage, logs in all_logs.items():
        print(f'  {stage:<20}: final={logs["final_overall"]:.4f}  '
              f'best={logs["best_val_loss"]:.4f}')
    print(f'\nTotal training steps: {global_step:,}')


if __name__ == '__main__':
    main()
