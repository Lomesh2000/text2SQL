"""
Evaluate model on Spider validation set.

Measures exact match accuracy across all 4 difficulty levels.

Usage:
    python scripts/evaluate_spider.py \
        --checkpoint checkpoints/best_highly_complex.pt
"""

import sys
import re
import argparse
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

from configs.config import model_cfg, train_cfg
from model.gpt import GPT
from inference.generate import generate_sql, load_best_model, load_schema_map
from training.checkpoint import load_checkpoint


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=str, default=None,
                   help='Checkpoint path. If None, loads most recent best_*.pt')
    p.add_argument('--temperature', type=float, default=0.05)
    p.add_argument('--max_new', type=int, default=120)
    return p.parse_args()


def build_spider_schema(item) -> str:
    table_names = item['db_table_names']
    col_data    = item['db_column_names']
    if isinstance(col_data, dict):
        table_ids = col_data['table_id']
        col_names = col_data['column_name']
    else:
        table_ids = [c[0] for c in col_data]
        col_names = [c[1] for c in col_data]
    table_cols = {i: [] for i in range(len(table_names))}
    for tid, cname in zip(table_ids, col_names):
        if tid >= 0:
            table_cols[tid].append(cname)
    return ' | '.join(
        f"{table_names[i]} : {' , '.join(table_cols[i])}"
        for i in range(len(table_names))
    )


def score_difficulty(sql: str) -> str:
    sql    = sql.lower()
    KW     = {'where', 'group by', 'order by', 'limit', 'join', 'or', 'like',
               'having', 'intersect', 'except', 'union'}
    n      = sum(1 for k in KW if k in sql)
    nested = max(0, sql.count('select') - 1)
    if any(op in sql for op in ['intersect', 'except', 'union']) or nested >= 2:
        return 'extra'
    if n >= 3 or nested == 1:
        return 'hard'
    if n == 2 or ' join ' in sql:
        return 'medium'
    return 'easy'


def normalise(sql: str) -> str:
    return re.sub(r'\s+', ' ', sql.lower().strip().rstrip(';'))


def main():
    args = parse_args()

    try:
        from datasets import load_dataset
        spider = load_dataset('xlangai/spider')
    except Exception as e:
        print(f'Failed to load Spider dataset: {e}')
        return

    # ── Load model ────────────────────────────────────────────────────────────
    model = GPT(model_cfg, mode='sql').to(train_cfg.device)
    optimizer = model.configure_optimizer(train_cfg)

    if args.checkpoint:
        load_checkpoint(model, optimizer, args.checkpoint)
    else:
        load_best_model(model)
    model.eval()

    # ── Load schema map ───────────────────────────────────────────────────────
    schema_map = load_schema_map()

    # ── Evaluate ──────────────────────────────────────────────────────────────
    print('Evaluating on Spider validation set...\n')
    results = defaultdict(lambda: {'correct': 0, 'total': 0})

    for item in spider['validation']:
        item     = dict(item)
        question = item['question']
        gold_sql = item['query']
        diff     = item.get('difficulty') or score_difficulty(gold_sql)
        if diff not in ('easy', 'medium', 'hard', 'extra'):
            diff = score_difficulty(gold_sql)

        schema = schema_map.get(item['db_id']) or build_spider_schema(item)

        try:
            pred = generate_sql(model, question, schema,
                                temperature=args.temperature,
                                max_new=args.max_new)
        except Exception:
            pred = ''

        match = normalise(pred) == normalise(gold_sql)
        results[diff]['correct'] += int(match)
        results[diff]['total']   += 1

    # ── Print results ─────────────────────────────────────────────────────────
    print()
    print('=== Spider Validation Results ===')
    print(f'  {"Difficulty":<12} {"Correct":>8} {"Total":>8} {"Exact Match":>12}')
    print(f'  {"-"*44}')
    total_c = total_t = 0
    for diff in ['easy', 'medium', 'hard', 'extra']:
        r   = results[diff]
        c, t = r['correct'], r['total']
        acc  = c / t * 100 if t > 0 else 0
        total_c += c
        total_t += t
        print(f'  {diff:<12} {c:>8} {t:>8} {acc:>11.1f}%')
    print(f'  {"-"*44}')
    print(f'  {"OVERALL":<12} {total_c:>8} {total_t:>8} '
          f'{total_c/total_t*100:>11.1f}%')
    print()
    print('Note: Exact match is strict.')
    print('Execution accuracy is typically 2-3x higher.')


if __name__ == '__main__':
    main()
