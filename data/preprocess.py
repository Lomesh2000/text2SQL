"""
Data preprocessing utilities.

clean_txt_file  : filters raw .txt files, keeps only valid schema-aligned samples
split_and_tokenize : tokenizes .txt → binary .bin files (for BinDataset)
clean_all       : runs clean_txt_file for all stage levels
"""

import re
import gc
import random
import numpy as np
from pathlib import Path

from data.tokenizer import encode
from configs.config import STAGE_LEVELS


def clean_txt_file(level: str, input_dir: str = 'processed') -> int:
    """
    Filter raw .txt file → keep only samples where:
      - All 4 tags present: <schema>, <question>, <sql>, <eos>
      - No **Assistant** markdown artifacts
      - Question is at least 10 chars
      - All SQL tables exist in the schema

    Writes output to processed/synsql_{level}_clean.txt
    Returns count of valid samples.
    """
    input_path  = f'{input_dir}/synsql_{level}.txt'
    output_path = f'{input_dir}/synsql_{level}_clean.txt'

    if not Path(input_path).exists():
        print(f'  MISSING: {input_path}')
        return 0

    with open(input_path, encoding='utf-8') as f:
        lines = [l.strip() for l in f if l.strip()]

    clean = []
    for line in lines:
        # Must have all four required tags
        if not ('<schema>'   in line and '</schema>'   in line): continue
        if not ('<question>' in line and '</question>' in line): continue
        if not ('<sql>'      in line and '</sql>'      in line): continue
        if not ('<eos>'      in line):                            continue

        # No markdown artifacts
        if '**' in line:
            continue

        # Question must be real
        q = re.search(r'<question>(.*?)</question>', line)
        if not q or len(q.group(1).strip()) < 10:
            continue

        schema_part = re.search(r'<schema>(.*?)</schema>', line)
        sql_part    = re.search(r'<sql>(.*?)</sql>', line)
        if not schema_part or not sql_part:
            continue

        # Extract table names from schema and SQL
        schema_tables = set(
            t.split(':')[0].strip().lower()
            for t in schema_part.group(1).split('|')
        )
        sql_tables = set(re.findall(
            r'(?:from|join)\s+(\w+)',
            sql_part.group(1).lower()
        ))

        # All SQL tables must exist in schema
        if sql_tables and sql_tables.issubset(schema_tables):
            clean.append(line)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(clean))

    print(f'  {level}: {len(lines):,} → {len(clean):,} valid samples')
    return len(clean)


def clean_all(input_dir: str = 'processed'):
    """Run clean_txt_file for all stage levels."""
    print('Cleaning raw txt files...')
    for level in STAGE_LEVELS:
        clean_txt_file(level, input_dir)
    print('Done.')


def split_and_tokenize(level: str, val_fraction: float = 0.05,
                       input_dir: str = 'processed',
                       output_dir: str = 'data/bins') -> tuple:
    """
    Read clean .txt file → shuffle → split 95/5 → tokenize → save .bin files.
    Returns (n_train_tokens, n_val_tokens).
    Used for BinDataset (flat token arrays).
    """
    txt_path = f'{input_dir}/synsql_{level}_clean.txt'
    if not Path(txt_path).exists():
        print(f'  SKIP {level}: {txt_path} not found')
        return 0, 0

    print(f'  Reading {level}...', end='', flush=True)
    with open(txt_path, encoding='utf-8') as f:
        lines = [l.strip() for l in f if l.strip()]

    random.shuffle(lines)
    split_idx   = int(len(lines) * (1 - val_fraction))
    train_lines = lines[:split_idx]
    val_lines   = lines[split_idx:]
    del lines
    gc.collect()
    print(f' {len(train_lines):,} train | {len(val_lines):,} val')

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    def tokenize_to_bin(line_list, out_path, chunk=10_000):
        total = 0
        with open(out_path, 'wb') as f:
            for i in range(0, len(line_list), chunk):
                batch = line_list[i:i+chunk]
                ids   = []
                for text in batch:
                    ids.extend(encode(text))
                arr = np.array(ids, dtype=np.uint16)
                arr.tofile(f)
                total += len(arr)
                gc.collect()
        return total

    train_bin = f'{output_dir}/synsql_{level}_train.bin'
    val_bin   = f'{output_dir}/synsql_{level}_val.bin'

    n_train = tokenize_to_bin(train_lines, train_bin)
    n_val   = tokenize_to_bin(val_lines,   val_bin)

    print(f'    train: {n_train:,} tokens  ({Path(train_bin).stat().st_size/1e6:.0f} MB)')
    print(f'    val  : {n_val:,} tokens  ({Path(val_bin).stat().st_size/1e6:.0f} MB)')
    return n_train, n_val
