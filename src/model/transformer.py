"""
Decoder-Only Transformer Language Model from First Principles.
Constructed from scratch in PyTorch with weight tying, causal masking,
parameter accounting, and checkpoint serialization.
"""

import os
import math
import hashlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any, Tuple
from src.model.block import TransformerBlock

class DecoderOnlyTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int = 4096,
        max_seq_len: int = 256,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
        bias: bool = False,
        eps: float = 1e-5,
        tie_weights: bool = True
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.tie_weights = tie_weights

        # Token & Positional Embeddings
        self.token_embeddings = nn.Embedding(vocab_size, d_model)
        self.position_embeddings = nn.Embedding(max_seq_len, d_model)
        self.embed_dropout = nn.Dropout(dropout)

        # Transformer Blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                max_seq_len=max_seq_len,
                dropout=dropout,
                bias=bias,
                eps=eps
            )
            for _ in range(n_layers)
        ])

        # Final Normalization and Language Modeling Head
        self.ln_f = nn.LayerNorm(d_model, eps=eps)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying (Press & Wolf, 2017)
        if tie_weights:
            self.lm_head.weight = self.token_embeddings.weight

        # Initialize weights with standard normal (N(0, 0.02))
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass for next-token prediction.
        Args:
            input_ids: Tensor of token IDs, shape (B, T)
            targets: Optional ground truth token IDs, shape (B, T)
            attention_mask: Optional attention mask, shape (B, T)
        Returns:
            logits: Next-token logits of shape (B, T, vocab_size)
            loss: Cross-entropy loss (if targets provided)
        """
        device = input_ids.device
        B, T = input_ids.size()
        assert T <= self.max_seq_len, f"Sequence length {T} exceeds max_seq_len {self.max_seq_len}"

        # Position IDs: [0, 1, ..., T-1]
        positions = torch.arange(0, T, dtype=torch.long, device=device).unsqueeze(0) # (1, T)

        # Forward embeddings
        tok_emb = self.token_embeddings(input_ids) # (B, T, d_model)
        pos_emb = self.position_embeddings(positions) # (1, T, d_model)
        x = self.embed_dropout(tok_emb + pos_emb)

        # Forward Transformer blocks
        for block in self.blocks:
            x, _ = block(x, attention_mask=attention_mask)

        # Final LayerNorm
        x = self.ln_f(x) # (B, T, d_model)

        # Compute logits
        logits = self.lm_head(x) # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Shift tokens for next-token prediction:
            # logits at position t predict token at position t+1
            shift_logits = logits[..., :-1, :].contiguous()
            shift_targets = targets[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                shift_targets.view(-1),
                ignore_index=-100
            )

        return logits, loss

    def count_parameters(self) -> Dict[str, Any]:
        """Compute detailed parameter count breakdown."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        embedding_params = sum(p.numel() for p in self.token_embeddings.parameters()) + \
                           sum(p.numel() for p in self.position_embeddings.parameters())
        transformer_params = sum(p.numel() for p in self.blocks.parameters())
        head_params = sum(p.numel() for p in self.lm_head.parameters()) if not self.tie_weights else 0

        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "embedding_parameters": embedding_params,
            "transformer_layers_parameters": transformer_params,
            "lm_head_parameters": head_params,
            "weight_tying_active": self.tie_weights,
            "parameters_millions": round(total_params / 1e6, 3)
        }

    def save_checkpoint(self, filepath: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """Save model checkpoint with weights, architecture config, and SHA-256 hash."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        checkpoint = {
            "model_state_dict": self.state_dict(),
            "config": {
                "vocab_size": self.vocab_size,
                "max_seq_len": self.max_seq_len,
                "d_model": self.d_model,
                "n_layers": self.n_layers,
                "n_heads": self.n_heads,
                "d_ff": self.d_ff,
                "tie_weights": self.tie_weights
            },
            "metadata": metadata or {}
        }
        torch.save(checkpoint, filepath)

        # Compute SHA-256 of saved checkpoint for provenance
        with open(filepath, "rb") as f:
            file_hash = hashlib.sha256(f.read()).hexdigest()
        print(f"[Model] Checkpoint saved: {filepath} (SHA-256: {file_hash[:16]}...)")
        return file_hash

    @classmethod
    def load_checkpoint(cls, filepath: str, map_location: str = "cpu") -> Tuple["DecoderOnlyTransformer", Dict[str, Any]]:
        """Load model from checkpoint."""
        checkpoint = torch.load(filepath, map_location=map_location, weights_only=False)
        cfg = checkpoint["config"]
        model = cls(**cfg)
        model.load_state_dict(checkpoint["model_state_dict"])
        return model, checkpoint.get("metadata", {})
