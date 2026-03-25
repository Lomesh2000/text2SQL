"""
GPT decoder-only transformer for Text-to-SQL.

~51M parameters with default config.
Supports KV cache for fast autoregressive inference.
Includes masked_sql_loss for curriculum learning.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple

from configs.config import ModelConfig, TrainConfig
from data.tokenizer import SPECIAL_TOKENS, SQL_TOKEN_ID, PAD_TOKEN_ID


# ── Building blocks ───────────────────────────────────────────────────────────

class LayerNorm(nn.Module):
    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias   = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention with KV cache support.

    KV Cache:
      past_kv = (past_keys, past_values) from previous generation steps
      Shape: (B, n_head, T_past, head_dim)
      At each new step: concatenate new K,V with past K,V → attend over full history
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head   = cfg.n_head
        self.n_embd   = cfg.n_embd
        self.head_dim = cfg.n_embd // cfg.n_head
        self.dropout  = cfg.dropout

        self.c_attn     = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj     = nn.Linear(cfg.n_embd, cfg.n_embd,     bias=cfg.bias)
        self.attn_drop  = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        self.flash = hasattr(F, 'scaled_dot_product_attention')
        if not self.flash:
            self.register_buffer('bias',
                torch.tril(torch.ones(cfg.max_block_size, cfg.max_block_size))
                .view(1, 1, cfg.max_block_size, cfg.max_block_size))

    def forward(self, x, use_cache=False, past_kv=None):
        B, T, C = x.shape
        hd = self.head_dim

        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, hd).transpose(1, 2)
        k = k.view(B, T, self.n_head, hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, hd).transpose(1, 2)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)

        new_kv = (k, v) if use_cache else None

        if self.flash:
            y = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p = self.dropout if self.training else 0.0,
                is_causal = (past_kv is None),
            )
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(hd))
            T_k = k.shape[2]
            if past_kv is None:
                att = att.masked_fill(self.bias[:,:,:T,:T_k] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_drop(att)
            y   = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_drop(self.c_proj(y))
        return y, new_kv


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.c_fc   = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.gelu   = nn.GELU()
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.drop   = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln_1 = LayerNorm(cfg.n_embd, cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = LayerNorm(cfg.n_embd, cfg.bias)
        self.mlp  = MLP(cfg)

    def forward(self, x, use_cache=False, past_kv=None):
        attn_out, new_kv = self.attn(self.ln_1(x), use_cache=use_cache, past_kv=past_kv)
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, new_kv


# ── Loss function ─────────────────────────────────────────────────────────────

def masked_sql_loss(logits, targets, sql_token_id, pad_token_id, mode='sql'):
    """
    Staged loss function for curriculum learning.

    mode='full'     — loss on every token (use for Stage 0, training from scratch)
    mode='question' — loss from <question> token onwards (use for Stage 1, 2)
    mode='sql'      — loss from <sql> token onwards only (use for Stage 3, fine-tuning)

    All modes ignore <pad> tokens via ignore_index.
    """
    B, T, V = logits.shape

    if mode == 'full':
        return F.cross_entropy(
            logits.view(-1, V),
            targets.view(-1),
            ignore_index=pad_token_id,
        )

    start_token_id = SPECIAL_TOKENS['<question>'] if mode == 'question' else sql_token_id

    mask = torch.zeros(B, T, dtype=torch.bool, device=logits.device)
    for i in range(B):
        pos = (targets[i] == start_token_id).nonzero(as_tuple=True)[0]
        if len(pos) > 0:
            start = pos[0].item() + 1
            if start < T:
                mask[i, start:] = True
        else:
            mask[i] = True

    flat_logits  = logits.view(-1, V)
    flat_targets = targets.view(-1)
    flat_mask    = mask.view(-1)

    if flat_mask.sum() == 0:
        return F.cross_entropy(flat_logits, flat_targets, ignore_index=pad_token_id)

    return F.cross_entropy(
        flat_logits[flat_mask],
        flat_targets[flat_mask],
        ignore_index=pad_token_id,
    )


# ── Main model ────────────────────────────────────────────────────────────────

class GPT(nn.Module):
    """GPT decoder-only transformer, trained from scratch for Text-to-SQL."""

    def __init__(self, cfg: ModelConfig, mode: str = 'full'):
        super().__init__()
        self.cfg  = cfg
        self.mode = mode

        self.transformer = nn.ModuleDict(dict(
            wte  = nn.Embedding(cfg.vocab_size,    cfg.n_embd),
            wpe  = nn.Embedding(cfg.max_block_size, cfg.n_embd),
            drop = nn.Dropout(cfg.dropout),
            h    = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)]),
            ln_f = LayerNorm(cfg.n_embd, cfg.bias),
        ))
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Weight tying: lm_head shares weights with token embedding
        self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def n_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.transformer.wpe.weight.numel()
        return n

    def forward(self, idx, targets=None, past_kvs=None, use_cache=False):
        B, T   = idx.shape
        device = idx.device
        pos_off = past_kvs[0][0].shape[2] if past_kvs is not None else 0
        pos     = torch.arange(pos_off, pos_off + T, device=device)

        x = self.transformer.drop(
            self.transformer.wte(idx) + self.transformer.wpe(pos)
        )

        new_kvs = []
        for i, block in enumerate(self.transformer.h):
            past_kv = past_kvs[i] if past_kvs is not None else None
            x, new_kv = block(x, use_cache=use_cache, past_kv=past_kv)
            if use_cache:
                new_kvs.append(new_kv)

        x      = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = masked_sql_loss(
                logits, targets, SQL_TOKEN_ID, PAD_TOKEN_ID, mode=self.mode
            )

        return logits, loss, (new_kvs if use_cache else None)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=150, temperature=0.1,
                 top_k=50, stop_id=None):
        """
        Autoregressive generation WITH KV cache.
        Step 1: full prompt → build KV cache for all layers
        Step 2+: only last token → reuse cache → fast per step
        """
        past_kvs = None
        for step in range(max_new_tokens):
            inp = idx if step == 0 else idx[:, -1:]
            logits, _, past_kvs = self(inp, use_cache=True, past_kvs=past_kvs)
            logits = logits[:, -1, :] / temperature
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            next_id = torch.multinomial(F.softmax(logits, dim=-1), 1)
            idx     = torch.cat([idx, next_id], dim=1)
            if stop_id and next_id.item() == stop_id:
                break
        return idx

    def configure_optimizer(self, cfg: TrainConfig):
        decay, nodecay = [], []
        for pn, p in self.named_parameters():
            if p.requires_grad:
                (decay if p.dim() >= 2 else nodecay).append(p)
        return torch.optim.AdamW(
            [{'params': decay,   'weight_decay': cfg.weight_decay},
             {'params': nodecay, 'weight_decay': 0.0}],
            lr=cfg.learning_rate,
            betas=(cfg.beta1, cfg.beta2),
            fused=('cuda' in cfg.device),
        )
