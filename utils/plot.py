"""
Training visualization utilities.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from configs.config import train_cfg, STAGE_LEVELS

STAGE_COLORS = {
    'simple':         '#3498db',
    'moderate':       '#2ecc71',
    'complex':        '#f39c12',
    'highly_complex': '#e74c3c',
}


def plot_training_curves(all_logs: dict, save_path: str = 'results/training_curves.png'):
    """
    Plot training loss, val loss, and block size schedule.
    Saves to save_path.
    """
    import os
    os.makedirs('results', exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # ── Plot 1: Training loss across all stages ───────────────────────────────
    ax = axes[0]
    offset = 0
    for stage, logs in all_logs.items():
        losses = logs['train_losses']
        steps  = list(range(offset, offset + len(losses)))
        color  = STAGE_COLORS[stage]
        ax.plot(steps, losses, color=color, alpha=0.15, linewidth=0.5)
        # EMA smoothing
        ema, smooth = losses[0], []
        for v in losses:
            ema = 0.95 * ema + 0.05 * v
            smooth.append(ema)
        ax.plot(steps, smooth, color=color, linewidth=2, label=stage)
        ax.axvline(x=offset, color=color, linestyle='--', alpha=0.3)
        offset += len(losses)
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss — All CL Stages', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # ── Plot 2: Val loss per stage ────────────────────────────────────────────
    ax = axes[1]
    stage_labels = list(all_logs.keys())
    for diff_level in STAGE_LEVELS:
        vals = []
        for stage_name, logs in all_logs.items():
            v = logs['final_val'].get(diff_level)
            vals.append(v)
        valid_x    = [i for i, v in enumerate(vals) if v is not None]
        valid_vals = [v for v in vals if v is not None]
        if valid_vals:
            ax.plot(valid_x, valid_vals,
                    color=STAGE_COLORS[diff_level], marker='o',
                    linewidth=2, label=diff_level)
    ax.set_xticks(range(len(stage_labels)))
    ax.set_xticklabels([s.replace('_', ' ') for s in stage_labels],
                       fontsize=8, rotation=15)
    ax.set_ylabel('Validation Loss')
    ax.set_title('Val Loss by Difficulty — After Each Stage', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # ── Plot 3: Block size schedule ───────────────────────────────────────────
    ax = axes[2]
    stages = list(train_cfg.block_sizes.keys())
    bs     = [train_cfg.block_sizes[s] for s in stages]
    colors = [STAGE_COLORS[s] for s in stages]
    bars   = ax.bar(stages, bs, color=colors, alpha=0.8, edgecolor='white')
    ax.set_ylabel('Block Size (tokens)')
    ax.set_title('Sequence Length Warmup Schedule', fontweight='bold')
    ax.set_xticklabels([s.replace('_', '\n') for s in stages], fontsize=9)
    for bar, b in zip(bars, bs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
                str(b), ha='center', fontsize=11, fontweight='bold')
    ax.set_ylim(0, 450)
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f'Saved → {save_path}')
