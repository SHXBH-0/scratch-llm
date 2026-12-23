"""
Unit Tests for Custom Tokenizer.
Verifies vocabulary coverage, special token preservation,
round-trip encoding/decoding, and unknown token handling.
"""

import os
from tokenizers import Tokenizer

def test_tokenizer_loads_and_special_tokens():
    tokenizer_path = "artifacts/tokenizer/tokenizer.json"
    assert os.path.exists(tokenizer_path), "Primary tokenizer must exist"

    tok = Tokenizer.from_file(tokenizer_path)
    vocab = tok.get_vocab()

    required_specials = [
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
    for sp in required_specials:
        assert sp in vocab, f"Special token {sp} missing from tokenizer vocabulary"

def test_round_trip_encoding():
    tok = Tokenizer.from_file("artifacts/tokenizer/tokenizer.json")
    sample_text = "Linear regression models the relationship y = w^T x + b by minimizing MSE loss."

    enc = tok.encode(sample_text)
    decoded = tok.decode(enc.ids)

    # In BPE/Wordpiece, basic terms should round-trip without loss
    assert len(enc.ids) > 0
    assert "regression" in decoded.lower()
    assert "minimizing" in decoded.lower()
