"""
Inference utilities — generate SQL from natural language + schema.
"""

import re
import time
import json
import torch
from pathlib import Path

from configs.config import train_cfg
from data.tokenizer import encode, decode, EOS_TOKEN_ID


def extract_sql(text: str) -> str:
    """Extract SQL content between <sql> and </sql> or <eos> tags."""
    match = re.search(r'<sql>(.*?)(?:</sql>|<eos>|$)', text, re.DOTALL)
    if match:
        return match.group(1).strip()
    if '<sql>' in text:
        return text.split('<sql>')[-1].split('</sql>')[0].strip()
    return text.strip()


def generate_sql(model, question: str, schema: str,
                 temperature: float = 0.1, top_k: int = 40,
                 max_new: int = 120) -> str:
    """
    Generate SQL for a (question, schema) pair using KV cache.

    Args:
        model       : GPT model in eval mode
        question    : natural language question
        schema      : schema string in format "table : col1 , col2 | table2 : ..."
        temperature : sampling temperature (lower = more deterministic)
        top_k       : top-k sampling
        max_new     : max new tokens to generate

    Returns:
        SQL string (without tags)
    """
    prompt = (
        f'<schema> {schema} </schema> '
        f'<question> {question.strip()} </question> '
        f'<sql>'
    )
    ids = encode(prompt)
    idx = torch.tensor([ids], dtype=torch.long, device=train_cfg.device)

    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            idx,
            max_new_tokens=max_new,
            temperature=temperature,
            top_k=top_k,
            stop_id=EOS_TOKEN_ID,
        )
    t1    = time.time()
    n_new = out.shape[1] - len(ids)

    full_text = decode(out[0].tolist())
    sql       = extract_sql(full_text)

    print(f'  Generated {n_new} tokens in {(t1-t0)*1000:.0f}ms '
          f'({n_new/(t1-t0):.0f} tok/s) [KV cache]')
    return sql


def load_best_model(model, stage_name: str = None,
                    checkpoint_dir: str = 'checkpoints'):
    """
    Load the best checkpoint into model.
    If stage_name is None, loads the most recent best_*.pt file.
    """
    if stage_name:
        path = f'{checkpoint_dir}/best_{stage_name}.pt'
    else:
        paths = sorted(Path(checkpoint_dir).glob('best_*.pt'))
        if not paths:
            print('No checkpoint found.')
            return
        path = str(paths[-1])

    state = torch.load(path, map_location=train_cfg.device, weights_only=False)
    model.load_state_dict(state['model'])
    model.eval()
    print(f'Loaded: {path}')
    print(f'  Stage: {state["stage"]}  Best val: {state["best_val"]:.4f}')


def load_schema_map(tables_path: str = None) -> dict:
    """
    Load schema map from tables.json (Spider format) or schema_strings.json.
    Returns dict[db_id → schema_string].
    """
    search_paths = [
        tables_path,
        'data/raw/spider/schema_strings.json',
        'data/raw/spider/tables.json',
    ]

    for path in search_paths:
        if path and Path(path).exists():
            with open(path) as f:
                data = json.load(f)

            if isinstance(data, dict):
                print(f'Schema map: {len(data)} databases from {path}')
                return data

            schema_map = {}
            for db in data:
                table_names = db['table_names_original']
                col_data    = db['column_names_original']
                table_cols  = {i: [] for i in range(len(table_names))}
                for tid, cname in col_data:
                    if tid >= 0:
                        table_cols[tid].append(cname)
                parts = [
                    f"{table_names[i]} : {' , '.join(table_cols[i])}"
                    for i in range(len(table_names))
                ]
                schema_map[db['db_id']] = ' | '.join(parts)

            print(f'Schema map: {len(schema_map)} databases from {path}')
            return schema_map

    print('No schema map found.')
    return {}
