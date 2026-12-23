"""
Autoregressive Text Generation Module.
Implements greedy decoding, top-k/top-p sampling, temperature scaling,
repetition penalty, and stop sequence handling for the Decoder-only Transformer.
"""

import torch
import torch.nn.functional as F
from typing import List, Optional

def apply_repetition_penalty(
    logits: torch.Tensor,
    generated_tokens: List[int],
    penalty: float = 1.15
) -> torch.Tensor:
    """Discount logits of tokens that have already been generated to reduce repetitive loops."""
    if penalty == 1.0 or not generated_tokens:
        return logits

    for token_id in set(generated_tokens):
        if logits[0, token_id] > 0:
            logits[0, token_id] /= penalty
        else:
            logits[0, token_id] *= penalty
    return logits

def top_k_top_p_filtering(
    logits: torch.Tensor,
    top_k: int = 40,
    top_p: float = 0.9
) -> torch.Tensor:
    """Filter logits using top-k and nucleus (top-p) sampling."""
    if top_k > 0:
        top_k = min(top_k, logits.size(-1))
        # Keep only top k values, set rest to -infinity
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits = logits.masked_fill(indices_to_remove, float("-inf"))

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # Remove tokens with cumulative probability above the threshold
        sorted_indices_to_remove = cumulative_probs > top_p
        # Shift the indices to the right to keep the first token above threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        logits = logits.masked_fill(indices_to_remove, float("-inf"))

    return logits

@torch.no_grad()
def generate(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.15,
    stop_token_ids: Optional[List[int]] = None
) -> torch.Tensor:
    """
    Generate tokens autoregressively from a prompt.
    Args:
        model: DecoderOnlyTransformer model
        input_ids: Prompt tensor of shape (1, T)
        max_new_tokens: Maximum number of tokens to generate
        temperature: Temperature scaling factor (>0)
        top_k: Top-k filtering threshold
        top_p: Top-p (nucleus) filtering threshold
        repetition_penalty: Penalty for repeated tokens
        stop_token_ids: List of token IDs that trigger early stopping
    Returns:
        Tensor of shape (1, T + new_tokens) containing full token sequence
    """
    model.eval()
    device = input_ids.device
    curr_ids = input_ids.clone()
    stop_token_ids = set(stop_token_ids or [])
    generated_list = []

    for _ in range(max_new_tokens):
        # Truncate context if it exceeds max_seq_len
        idx_cond = curr_ids if curr_ids.size(1) <= model.max_seq_len else curr_ids[:, -model.max_seq_len:]

        # Forward pass
        model_out = model(idx_cond)
        logits = model_out[0]
        # Focus only on the last time step
        next_token_logits = logits[:, -1, :].clone()

        # Apply repetition penalty
        if repetition_penalty > 1.0 and generated_list:
            next_token_logits = apply_repetition_penalty(next_token_logits, generated_list, repetition_penalty)

        # Apply temperature
        if temperature > 0:
            next_token_logits = next_token_logits / temperature
            filtered_logits = top_k_top_p_filtering(next_token_logits, top_k=top_k, top_p=top_p)
            probs = F.softmax(filtered_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            # Greedy decoding
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

        token_id = next_token.item()
        generated_list.append(token_id)
        curr_ids = torch.cat([curr_ids, next_token], dim=1)

        # Check early termination
        if token_id in stop_token_ids:
            break

    return curr_ids
