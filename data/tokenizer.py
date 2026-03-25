# data/tokenizer.py  ← REPLACE the entire file with this

from transformers import PreTrainedTokenizerFast

# ── Load your trained tokenizer ──────────────────────────────
_tok = PreTrainedTokenizerFast.from_pretrained("tokenizer_50M_sql")

# ── Keep the same interface the rest of your code uses ───────
SPECIAL_TOKENS = _tok.all_special_tokens

# Token IDs your trainer / inference code references directly
SQL_TOKEN_ID = _tok.convert_tokens_to_ids("<sql>")
EOS_TOKEN_ID = _tok.convert_tokens_to_ids("<eos>")
PAD_TOKEN_ID = _tok.pad_token_id
BOS_TOKEN_ID = _tok.bos_token_id

VOCAB_SIZE    = _tok.vocab_size   # 16384

def encode(text: str) -> list[int]:
    return _tok.encode(text, add_special_tokens=False)

def decode(ids: list[int]) -> str:
    return _tok.decode(ids, skip_special_tokens=False)