"""
Dataset loader — builds AlignedSQLDataset objects from clean .txt files,
caches them as .pt files for fast reloading across sessions.
"""

import torch
from pathlib import Path

from configs.config import STAGE_LEVELS, train_cfg
from data.dataset import AlignedSQLDataset


def load_datasets(
    processed_dir: str = 'processed',
    force_rebuild: bool = False,
) -> tuple:
    """
    Load train and val AlignedSQLDataset for each stage level.

    Checks for cached .pt files first. If missing or force_rebuild=True,
    rebuilds from clean .txt files and saves new caches.

    Returns:
        train_datasets : dict[level → AlignedSQLDataset]
        val_datasets   : dict[level → AlignedSQLDataset]
    """
    print('Loading AlignedSQL datasets...')
    train_datasets = {}
    val_datasets   = {}

    bs = max(train_cfg.block_sizes.values())

    for level in STAGE_LEVELS:
        txt_path    = f'{processed_dir}/synsql_{level}_clean.txt'
        train_cache = Path(f'{processed_dir}/synsql_{level}_train.pt')
        val_cache   = Path(f'{processed_dir}/synsql_{level}_val.pt')

        # Load from cache if available
        if not force_rebuild and train_cache.exists() and val_cache.exists():
            print(f'  Loading {level} from cache (block_size={bs})...')
            train_datasets[level] = torch.load(train_cache, weights_only=False)
            val_datasets[level]   = torch.load(val_cache,   weights_only=False)
            continue

        # Build from clean txt
        if not Path(txt_path).exists():
            print(f'  MISSING: {txt_path} — skipping {level}')
            continue

        print(f'  Processing {level} (block_size={bs})...')
        train_ds = AlignedSQLDataset(txt_path, bs, val_fraction=0.05, split='train')
        val_ds   = AlignedSQLDataset(txt_path, bs, val_fraction=0.05, split='val')

        torch.save(train_ds, train_cache)
        torch.save(val_ds,   val_cache)

        train_datasets[level] = train_ds
        val_datasets[level]   = val_ds
        print(f'  {level}: {train_ds.n_samples:,} train  {val_ds.n_samples:,} val')

    print(f'\nLoaded {len(train_datasets)} stages.')
    return train_datasets, val_datasets
