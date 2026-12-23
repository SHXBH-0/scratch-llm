"""
Transformer Block Module.
Implements Pre-LayerNorm Transformer Block with Causal Self-Attention,
residual connections, and Feed-Forward Network with GELU activation.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple
from src.model.attention import CausalSelfAttention

class FeedForward(nn.Module):
    def __init__(self, d_model: int = 256, d_ff: int = 1024, dropout: float = 0.1, bias: bool = False):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(self.act(self.fc1(x))))

class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        d_ff: int = 1024,
        max_seq_len: int = 256,
        dropout: float = 0.1,
        bias: bool = False,
        eps: float = 1e-5
    ):
        super().__init__()
        # Pre-LayerNorm architecture (more stable training than Post-LN)
        self.ln1 = nn.LayerNorm(d_model, eps=eps)
        self.attn = CausalSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            max_seq_len=max_seq_len,
            dropout=dropout,
            bias=bias
        )
        self.ln2 = nn.LayerNorm(d_model, eps=eps)
        self.ffn = FeedForward(d_model=d_model, d_ff=d_ff, dropout=dropout, bias=bias)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Pre-LN Self-Attention with residual connection
        norm_x1 = self.ln1(x)
        attn_out, attn_weights = self.attn(norm_x1, attention_mask=attention_mask)
        x = x + attn_out

        # Pre-LN FeedForward with residual connection
        norm_x2 = self.ln2(x)
        ffn_out = self.ffn(norm_x2)
        x = x + ffn_out

        return x, attn_weights
