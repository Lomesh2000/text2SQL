import os
import glob
from tokenizers import ByteLevelBPETokenizer
from transformers import PreTrainedTokenizerFast

SPECIAL_TOKENS = [
    "<s>", "<pad>", "</s>", "<unk>", "<mask>",
    "<schema>", "</schema>", 
    "<question>", "</question>", 
    "<sql>", "</sql>", 
    "<eos>"
]

def train_synsql_tokenizer(vocab_size=16384):
    output_dir = r"E:\t2s_modular\tokenizer_50M_sql"
    os.makedirs(output_dir, exist_ok=True)

    paths = glob.glob(r"E:\t2s_modular\processed\*_clean.txt")
    print(f"Found {len(paths)} files for training.")
    print(f"Saving to: {output_dir}")

    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(
        files=paths,
        vocab_size=vocab_size,
        min_frequency=2,
        show_progress=True,
        special_tokens=SPECIAL_TOKENS
    )

    tokenizer.save_model(output_dir)
    tokenizer.save(os.path.join(output_dir, "tokenizer.json"))

    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=os.path.join(output_dir, "tokenizer.json"),
        bos_token="<s>",
        eos_token="<eos>",
        unk_token="<unk>",
        pad_token="<pad>",
        mask_token="<mask>",
        additional_special_tokens=["<schema>", "</schema>", "<question>", "</question>", "<sql>", "</sql>"]
    )
    hf_tokenizer.save_pretrained(output_dir)
    print(f"Done! Saved to: {output_dir}")
