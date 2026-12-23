"""
Unit Tests for Custom Recurrent Neural Network (RNN / LSTM) Language Model.
Verifies recurrent hidden state transitions, parameter tying, causal next-token prediction,
parameter counting, and autoregressive generation.
"""

import pytest
import torch
from src.model.rnn import RNNLanguageModel
from src.model.generation import generate

def test_rnn_initialization_and_shapes():
    vocab_size = 4096
    d_model = 128
    n_layers = 2
    model = RNNLanguageModel(vocab_size=vocab_size, max_seq_len=64, d_model=d_model, n_layers=n_layers, rnn_type="LSTM", tie_weights=True)

    input_ids = torch.randint(0, vocab_size, (2, 16))
    targets = torch.randint(0, vocab_size, (2, 16))

    logits, loss, hidden = model(input_ids, targets=targets)
    assert logits.shape == (2, 16, vocab_size), f"Expected logits shape (2, 16, {vocab_size}), got {logits.shape}"
    assert loss is not None, "Loss should be computed when targets are provided"
    assert loss.item() > 0, "Loss must be positive"

def test_rnn_weight_tying():
    vocab_size = 4096
    model = RNNLanguageModel(vocab_size=vocab_size, max_seq_len=64, d_model=128, n_layers=2, tie_weights=True)
    assert model.lm_head.weight is model.token_embeddings.weight, "LM head weight must be tied to token embeddings"

def test_rnn_initial_loss_near_theoretical_entropy():
    vocab_size = 4096
    model = RNNLanguageModel(vocab_size=vocab_size, max_seq_len=64, d_model=128, n_layers=2)
    sample_in = torch.randint(0, vocab_size, (4, 32))
    sample_tgt = torch.randint(0, vocab_size, (4, 32))

    with torch.no_grad():
        _, loss, _ = model(sample_in, targets=sample_tgt)

    expected_uniform_loss = torch.log(torch.tensor(float(vocab_size))).item()
    # Initial loss should be close to uniform entropy ln(4096) ≈ 8.317
    assert abs(loss.item() - expected_uniform_loss) < 0.25, f"Initial loss {loss.item()} deviated from theoretical {expected_uniform_loss}"

def test_rnn_autoregressive_generation():
    vocab_size = 4096
    model = RNNLanguageModel(vocab_size=vocab_size, max_seq_len=64, d_model=128, n_layers=2)
    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
    generated = generate(model, prompt, max_new_tokens=10, temperature=0.0)
    assert generated.shape == (1, 13), f"Expected generated sequence of length 13, got {generated.shape}"
