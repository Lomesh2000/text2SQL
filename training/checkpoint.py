"""
Checkpoint utilities — save and load model/optimizer state.
"""

import json
import torch
from pathlib import Path

from configs.config import model_cfg, train_cfg


def save_checkpoint(model, optimizer, tag: str, stage_name: str,
                    global_step: int, best_val: float, all_logs: dict,
                    checkpoint_dir: str = 'checkpoints',
                    logs_dir: str = 'logs') -> str:
    """
    Save model + optimizer state to checkpoints/{tag}.pt
    Also saves training logs to logs/training_logs.json
    """
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(logs_dir).mkdir(parents=True, exist_ok=True)

    path = f'{checkpoint_dir}/{tag}.pt'
    torch.save({
        'model':       model.state_dict(),
        'optimizer':   optimizer.state_dict(),
        'model_cfg':   model_cfg.__dict__,
        'stage':       stage_name,
        'global_step': global_step,
        'best_val':    best_val,
    }, path)

    with open(f'{logs_dir}/training_logs.json', 'w') as f:
        json.dump(all_logs, f, indent=2)

    return path


def load_checkpoint(model, optimizer, path: str) -> tuple:
    """
    Load model + optimizer state from checkpoint.
    Returns (global_step, best_val).
    """
    state = torch.load(path, map_location=train_cfg.device, weights_only=False)
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    print(f'  Loaded: {path}  (stage={state["stage"]}, step={state["global_step"]:,})')
    return state['global_step'], state['best_val']
