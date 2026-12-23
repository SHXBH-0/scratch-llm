"""
Unit Tests for Decoder-Only Transformer Architecture.
Verifies causal masking integrity (no future token leakage), output tensor shapes,
gradient propagation, parameter accounting, and generation stability.
"""

import pytest
import torch
from src.model.transformer import DecoderOnlyTransformer
from src.model.generation import generate

@pytest.fixture
def tiny_transformer():
    """Create a micro transformer model for lightning-fast deterministic testing."""
    torch.manual_seed(42)
    model = DecoderOnlyTransformer(
        vocab_size=100,
        max_seq_len=32,
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        dropout=0.0,
        tie_weights=True
    )
    model.eval()
    return model

def test_causal_mask_prevents_future_leakage(tiny_transformer):
    """
    CRITICAL PROOF TEST:
    Verify that altering future tokens in a sequence does NOT affect
    the output logits or hidden states of any preceding tokens.
    """
    seq_len = 10
    input_ids_1 = torch.tensor([[5, 12, 28, 44, 91, 14, 2, 8, 19, 33]], dtype=torch.long)
    input_ids_2 = input_ids_1.clone()

    # Modify the last 4 tokens completely
    input_ids_2[0, 6:] = torch.tensor([88, 77, 66, 55])

    with torch.no_grad():
        logits_1, _ = tiny_transformer(input_ids_1)
        logits_2, _ = tiny_transformer(input_ids_2)

    # For positions 0 to 5, the logits MUST be identical within machine precision
    prefix_diff = (logits_1[0, :6, :] - logits_2[0, :6, :]).abs().max().item()
    assert prefix_diff < 1e-6, f"Causal mask failed! Future tokens leaked into prefix: max diff = {prefix_diff}"

    # For positions 6 to 9, the logits should differ because inputs differ
    suffix_diff = (logits_1[0, 6:, :] - logits_2[0, 6:, :]).abs().max().item()
    assert suffix_diff > 1e-3, f"Modified positions should have different logits!"

def test_output_tensor_shapes(tiny_transformer):
    """Test output shapes for batch of sequences."""
    batch_size = 3
    seq_len = 8
    input_ids = torch.randint(0, 100, (batch_size, seq_len))
    targets = torch.randint(0, 100, (batch_size, seq_len))

    logits, loss = tiny_transformer(input_ids, targets=targets)
    assert logits.shape == (batch_size, seq_len, 100), f"Expected shape {(batch_size, seq_len, 100)}, got {logits.shape}"
    assert loss is not None, "Loss should be computed when targets are provided"
    assert torch.isfinite(loss), f"Loss should be finite, got {loss.item()}"

def test_gradient_flow(tiny_transformer):
    """Verify that gradients flow to all trainable weights during backward pass."""
    tiny_transformer.train()
    input_ids = torch.randint(0, 100, (2, 8))
    targets = torch.randint(0, 100, (2, 8))

    _, loss = tiny_transformer(input_ids, targets=targets)
    loss.backward()

    for name, param in tiny_transformer.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Gradient missing for parameter {name}"
            grad_norm = param.grad.norm().item()
            assert grad_norm > 0, f"Zero gradient detected for parameter {name}"

def test_parameter_breakdown(tiny_transformer):
    """Verify parameter counting logic."""
    counts = tiny_transformer.count_parameters()
    assert counts["total_parameters"] > 0
    assert counts["trainable_parameters"] == counts["total_parameters"]
    assert counts["weight_tying_active"] is True
    print(f"\n[Test] Parameter count for micro transformer: {counts['total_parameters']:,} parameters")

def test_autoregressive_generation(tiny_transformer):
    """Verify greedy and temperature generation runs cleanly and terminates."""
    prompt = torch.tensor([[10, 20, 30]], dtype=torch.long)
    generated = generate(
        tiny_transformer,
        prompt,
        max_new_tokens=10,
        temperature=0.0 # Greedy
    )
    assert generated.shape == (1, 13), f"Expected shape (1, 13), got {generated.shape}"
    assert torch.equal(generated[:, :3], prompt), "Prompt must remain as prefix in generated output"
