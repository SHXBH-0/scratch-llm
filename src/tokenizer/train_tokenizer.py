"""
Tokenizer Training Module.
Trains custom BPE and WordPiece tokenizers from scratch on the domain corpus
using Hugging Face tokenizers library with all required special tokens.
"""

import os
import json
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, decoders, trainers

SPECIAL_TOKENS = [
    "<|pad|>",
    "<|endoftext|>",
    "<|unk|>",
    "<|user|>",
    "<|assistant|>",
    "<|system|>",
    "<|thought|>",
    "<|tool_call|>",
    "<|tool_output|>"
]

def train_bpe_tokenizer(
    training_files: list,
    vocab_size: int = 4096,
    output_dir: str = "artifacts/tokenizer/bpe_4k"
) -> Tokenizer:
    """Train a Byte-Level BPE Tokenizer from scratch."""
    os.makedirs(output_dir, exist_ok=True)
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))

    # Normalization: NFC and lowercase/whitespace handling
    tokenizer.normalizer = normalizers.Sequence([
        normalizers.NFKC()
    ])

    # Pre-tokenization: ByteLevel or WhitespaceSplit
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True
    )

    tokenizer.train(files=training_files, trainer=trainer)
    tokenizer_path = os.path.join(output_dir, "tokenizer.json")
    tokenizer.save(tokenizer_path)
    print(f"[Tokenizer] BPE Tokenizer trained with vocab size {tokenizer.get_vocab_size()} saved to {tokenizer_path}")
    return tokenizer

def train_wordpiece_tokenizer(
    training_files: list,
    vocab_size: int = 4096,
    output_dir: str = "artifacts/tokenizer/wordpiece_4k"
) -> Tokenizer:
    """Train a WordPiece Tokenizer from scratch for configuration comparison."""
    os.makedirs(output_dir, exist_ok=True)
    tokenizer = Tokenizer(models.WordPiece(unk_token="<|unk|>"))

    tokenizer.normalizer = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.Lowercase()
    ])

    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.decoder = decoders.WordPiece()

    trainer = trainers.WordPieceTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True
    )

    tokenizer.train(files=training_files, trainer=trainer)
    tokenizer_path = os.path.join(output_dir, "tokenizer.json")
    tokenizer.save(tokenizer_path)
    print(f"[Tokenizer] WordPiece Tokenizer trained with vocab size {tokenizer.get_vocab_size()} saved to {tokenizer_path}")
    return tokenizer

def main():
    train_files = ["data/processed/train.txt"]
    print("[Tokenizer] Training Configuration A: Byte-Level BPE (Vocab=4096)...")
    train_bpe_tokenizer(train_files, vocab_size=4096, output_dir="artifacts/tokenizer/bpe_4k")

    print("[Tokenizer] Training Configuration B: WordPiece (Vocab=4096)...")
    train_wordpiece_tokenizer(train_files, vocab_size=4096, output_dir="artifacts/tokenizer/wordpiece_4k")

    # Set BPE as the primary tokenizer by copying to artifacts/tokenizer/
    import shutil
    shutil.copy("artifacts/tokenizer/bpe_4k/tokenizer.json", "artifacts/tokenizer/tokenizer.json")
    print("[Tokenizer] Primary tokenizer set to artifacts/tokenizer/tokenizer.json")

if __name__ == "__main__":
    main()
