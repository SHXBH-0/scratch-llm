"""
Causal Multi-Head Self-Attention Module.
Implements scaled dot-product attention with an upper-triangular causal mask to guarantee
strictly autoregressive conditioning (no future token leakage).
"""

import math
import torch
import torch.nn as nn
from typing import Optional, Tuple

class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        max_seq_len: int = 256,
        dropout: float = 0.1,
        bias: bool = False
    ):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # Key, Query, Value projections combined into one linear layer for efficiency
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=bias)
        # Output projection
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Register causal mask as buffer: 1 for allowed positions, 0 for masked future positions
        causal_mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", causal_mask.view(1, 1, max_seq_len, max_seq_len))

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for Causal Self-Attention.
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            attention_mask: Optional padding mask of shape (batch_size, seq_len)
        Returns:
            out: Output tensor of shape (batch_size, seq_len, d_model)
            attn_weights: Attention weights of shape (batch_size, n_heads, seq_len, seq_len)
        """
        B, T, C = x.size()

        # Compute Q, K, V
        qkv = self.qkv_proj(x) # (B, T, 3 * C)
        q, k, v = qkv.chunk(3, dim=-1)

        # Reshape to (B, n_heads, T, head_dim)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention scores
        # scores shape: (B, n_heads, T, T)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # Apply causal mask: mask positions where causal_mask is False (future tokens)
        causal_slice = self.causal_mask[:, :, :T, :T]
        scores = scores.masked_fill(~causal_slice, float("-inf"))

        # Apply optional padding mask (if provided)
        if attention_mask is not None:
            # attention_mask: (B, T) -> (B, 1, 1, T)
            pad_mask = attention_mask.unsqueeze(1).unsqueeze(2).bool()
            scores = scores.masked_fill(~pad_mask, float("-inf"))

        # Compute attention probabilities
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # Compute weighted sum of values: (B, n_heads, T, head_dim)
        out = torch.matmul(attn_weights, v)

        # Concatenate heads and project back to d_model
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_dropout(self.out_proj(out))

        return out, attn_weights
