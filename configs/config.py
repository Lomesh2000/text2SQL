from dataclasses import dataclass, field
from typing import Dict
import torch
from transformers import PreTrainedTokenizerFast

_tok = PreTrainedTokenizerFast.from_pretrained("tokenizer_50M_sql")


@dataclass
class ModelConfig:
    # Architecture
    n_layer    : int   = 8
    n_head     : int   = 8
    n_embd     : int   = 512
    vocab_size : int   = _tok.vocab_size   # GPT-2 BPE + 8 special tokens, padded to nearest 64
    dropout    : float = 0.15
    bias       : bool  = True

    # Maximum block size (must cover largest stage)
    max_block_size: int = 512

    @property
    def n_params_estimate(self):
        embed = self.vocab_size * self.n_embd
        pos   = self.max_block_size * self.n_embd
        attn  = self.n_layer * 4 * (self.n_embd ** 2)
        mlp   = self.n_layer * 8 * (self.n_embd ** 2)
        norms = self.n_layer * 2 * self.n_embd * 2
        return embed + pos + attn + mlp + norms


@dataclass
class TrainConfig:
    # ── Per-stage block sizes (Sequence Length Warmup) ─────────────────────────
    block_sizes: Dict[str, int] = field(default_factory=lambda: {
        'simple':         384,
        'moderate':       384,
        'complex':        384,
        'highly_complex': 384,
    })

    # ── Per-stage training steps ───────────────────────────────────────────────
    steps_per_stage: Dict[str, int] = field(default_factory=lambda: {
        'simple':         15_000,
        'moderate':       12_500,
        'complex':        35_000,
        'highly_complex': 20_000,
    })

    # ── Batch settings ─────────────────────────────────────────────────────────
    batch_size  : int   = 16
    grad_accum  : int   = 2       # effective batch = 16 × 2 = 32

    # ── Optimizer ─────────────────────────────────────────────────────────────
    learning_rate : float = 3e-4
    min_lr        : float = 3e-5
    weight_decay  : float = 0.15
    grad_clip     : float = 1.0
    beta1         : float = 0.9
    beta2         : float = 0.95

    # ── LR schedule ────────────────────────────────────────────────────────────
    warmup_steps : int = 200

    # ── Evaluation & logging ───────────────────────────────────────────────────
    eval_interval  : int = 300
    eval_batches   : int = 40
    log_interval   : int = 50
    save_interval  : int = 1_000

    # ── Split ─────────────────────────────────────────────────────────────────
    val_fraction   : float = 0.05

    # ── Device ────────────────────────────────────────────────────────────────
    device : str = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype  : str = 'bfloat16'


# ── Singletons used throughout the project ────────────────────────────────────
model_cfg = ModelConfig()
train_cfg = TrainConfig()

STAGE_LEVELS = ['simple', 'moderate', 'complex', 'highly_complex']
