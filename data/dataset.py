"""
Dataset classes for Text-to-SQL curriculum training.

AlignedSQLDataset : one complete (schema, question, SQL) sample per row.
                    Prevents cross-sample boundary contamination.
BinDataset        : flat uint16 token array with random window sampling.
CurriculumSampler : mixes datasets from multiple stages with configurable weights.
"""

import random
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Tuple

from data.tokenizer import encode, SPECIAL_TOKENS


class AlignedSQLDataset:
    """
    Stores each sample individually — training windows NEVER cross sample boundaries.

    WHY THIS FIXES SCHEMA GROUNDING:
      BinDataset (flat window) problem:
        Window might contain: [end of sample1] [start of sample2]
        Model sees schema_A but must predict SQL_B → learns to IGNORE schema

      AlignedSQLDataset fix:
        Every training example = one complete (schema, question, SQL) triple
        Model always sees schema_A paired with SQL_A → learns to READ schema

    Each sample is padded to block_size with <pad> tokens.
    X = tokens[0 : block_size-1]
    Y = tokens[1 : block_size]   ← shifted by 1 for next-token prediction
    """

    def __init__(self, txt_path: str, block_size: int,
                 val_fraction: float = 0.0, split: str = 'train', seed: int = 42):
        random.seed(seed)

        with open(txt_path, encoding='utf-8') as f:
            lines = [l.strip() for l in f if l.strip()]

        # Train/val split
        random.shuffle(lines)
        if val_fraction > 0:
            split_idx   = int(len(lines) * (1 - val_fraction))
            train_lines = lines[:split_idx]
            val_lines   = lines[split_idx:]
            lines       = train_lines if split == 'train' else val_lines

        PAD_ID = SPECIAL_TOKENS['<pad>']

        all_samples = []
        for line in lines:
            ids = encode(line)
            if len(ids) > block_size:
                ids = ids[:block_size]
            else:
                ids = ids + [PAD_ID] * (block_size - len(ids))
            all_samples.append(ids)

        self.data       = torch.tensor(all_samples, dtype=torch.long)  # (N, block_size)
        self.block_size = block_size
        self.n_samples  = len(self.data)
        print(f'    AlignedSQLDataset: {self.n_samples:,} samples, block_size={block_size}')

    def get_batch(self, batch_size: int, device: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample batch_size complete samples — never crosses boundaries."""
        idx   = torch.randint(0, self.n_samples, (batch_size,))
        batch = self.data[idx]
        X     = batch[:, :-1].to(device)
        Y     = batch[:, 1:].to(device)
        return X, Y


class BinDataset:
    """
    Loads pre-tokenized binary data (uint16 flat array).
    get_batch() returns random windows of size block_size.
    Faster than AlignedSQLDataset but allows cross-sample boundaries.
    """

    def __init__(self, bin_path: str, block_size: int):
        data = np.fromfile(bin_path, dtype=np.uint16)
        self.data       = torch.from_numpy(data.astype(np.int64))
        self.block_size = block_size
        self.n_tokens   = len(self.data)

    def get_batch(self, batch_size: int, device: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample random windows of block_size from the flat token array."""
        max_start = self.n_tokens - self.block_size - 1
        starts    = torch.randint(0, max_start, (batch_size,))
        xs = torch.stack([self.data[s : s + self.block_size]     for s in starts])
        ys = torch.stack([self.data[s+1 : s + self.block_size+1] for s in starts])
        return xs.to(device), ys.to(device)


class CurriculumSampler:
    """
    Incremental curriculum sampler.

    Mixes datasets from multiple stages with configurable weights.
    Newest stage gets `new_stage_ratio` of the batch; older stages share the rest.

    Stage 0: [simple]
    Stage 1: [simple 30%, moderate 70%]
    Stage 2: [simple 15%, moderate 15%, complex 70%]
    Stage 3: [simple 10%, moderate 10%, complex 10%, highly_complex 70%]
    """

    def __init__(
        self,
        datasets:        Dict,
        active_stages:   List[str],
        batch_size:      int,
        device:          str,
        new_stage_ratio: float = 0.7,
    ):
        self.datasets      = datasets
        self.active_stages = active_stages
        self.batch_size    = batch_size
        self.device        = device

        n = len(active_stages)
        if n == 1:
            self.weights = [1.0]
        else:
            old_w        = (1 - new_stage_ratio) / (n - 1)
            self.weights = [old_w] * (n - 1) + [new_stage_ratio]

    def get_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample a mixed batch from all active stages."""
        stage_counts = []
        remaining    = self.batch_size
        for i, w in enumerate(self.weights):
            if i == len(self.weights) - 1:
                stage_counts.append(remaining)
            else:
                n = max(1, round(self.batch_size * w))
                stage_counts.append(n)
                remaining -= n

        xs, ys = [], []
        for stage, count in zip(self.active_stages, stage_counts):
            x, y = self.datasets[stage].get_batch(count, self.device)
            xs.append(x)
            ys.append(y)

        return torch.cat(xs, dim=0), torch.cat(ys, dim=0)
