"""
Recurrent Neural Network (RNN / LSTM) Language Model from First Principles.
Constructed from scratch in PyTorch with weight tying, hidden state tracking,
causal next-token loss calculation, parameter accounting, and checkpoint serialization.
"""

import os
import math
import hashlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any, Tuple, List

class RNNLanguageModel(nn.Module):
    """
    Autoregressive Recurrent Neural Network (RNN / LSTM) Language Model.
    Supports standard RNN or LSTM cells, multi-layer stacking, dropout,
    weight tying between input embeddings and output projection, and causal generation.
    """
    def __init__(
        self,
        vocab_size: int = 4096,
        max_seq_len: int = 256,
        d_model: int = 256,
        n_layers: int = 4,
        rnn_type: str = "LSTM",
        dropout: float = 0.1,
        tie_weights: bool = True
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.n_layers = n_layers
        self.rnn_type = rnn_type.upper()
        self.tie_weights = tie_weights

        # Token Embedding
        self.token_embeddings = nn.Embedding(vocab_size, d_model)
        self.embed_dropout = nn.Dropout(dropout)

        # Recurrent Core (Stacked LSTM or Elman RNN)
        if self.rnn_type == "LSTM":
            self.rnn = nn.LSTM(
                input_size=d_model,
                hidden_size=d_model,
                num_layers=n_layers,
                batch_first=True,
                dropout=dropout if n_layers > 1 else 0.0
            )
        elif self.rnn_type == "GRU":
            self.rnn = nn.GRU(
                input_size=d_model,
                hidden_size=d_model,
                num_layers=n_layers,
                batch_first=True,
                dropout=dropout if n_layers > 1 else 0.0
            )
        else:
            self.rnn = nn.RNN(
                input_size=d_model,
                hidden_size=d_model,
                num_layers=n_layers,
                nonlinearity="tanh",
                batch_first=True,
                dropout=dropout if n_layers > 1 else 0.0
            )

        # Output Normalization & Language Modeling Head
        self.ln_out = nn.LayerNorm(d_model, eps=1e-5)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight Tying (Weight sharing between embedding & LM head)
        if tie_weights:
            self.lm_head.weight = self.token_embeddings.weight

        # Weight initialization
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        """Gaussian initialization with standard deviation 0.02."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, (nn.RNN, nn.LSTM, nn.GRU)):
            for name, param in module.named_parameters():
                if "weight_ih" in name:
                    torch.nn.init.xavier_uniform_(param.data)
                elif "weight_hh" in name:
                    torch.nn.init.orthogonal_(param.data)
                elif "bias" in name:
                    torch.nn.init.zeros_(param.data)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        hidden_state: Optional[Any] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Any]]:
        """
        Forward pass with optional causal cross-entropy loss computation.
        Args:
            input_ids: (B, T) LongTensor of token IDs.
            targets: Optional (B, T) LongTensor of ground truth target IDs.
            hidden_state: Optional recurrent hidden state.
        Returns:
            logits: (B, T, vocab_size)
            loss: scalar CrossEntropy loss if targets provided, else None.
            hidden_state: updated recurrent hidden state.
        """
        B, T = input_ids.shape
        x = self.embed_dropout(self.token_embeddings(input_ids))

        # Recurrent sequential update
        rnn_out, next_hidden = self.rnn(x, hidden_state)

        # Normalization and projection
        norm_out = self.ln_out(rnn_out)
        logits = self.lm_head(norm_out)

        loss = None
        if targets is not None:
            # Causal next-token prediction loss
            shift_logits = logits[..., :-1, :].contiguous()
            shift_targets = targets[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                shift_targets.view(-1),
                ignore_index=-100
            )

        return logits, loss, next_hidden

    def count_parameters(self) -> Dict[str, Any]:
        """Compute parameter count breakdown."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        embed_params = sum(p.numel() for p in self.token_embeddings.parameters())
        rnn_params = sum(p.numel() for p in self.rnn.parameters())
        head_params = sum(p.numel() for p in self.lm_head.parameters()) if not self.tie_weights else 0

        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "embedding_parameters": embed_params,
            "recurrent_parameters": rnn_params,
            "lm_head_parameters": head_params,
            "weight_tying_active": self.tie_weights,
            "rnn_type": self.rnn_type,
            "parameters_millions": round(total_params / 1e6, 3)
        }

    def save_checkpoint(self, filepath: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """Save model checkpoint with config, state dict, and SHA-256 hash."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        checkpoint = {
            "model_state_dict": self.state_dict(),
            "config": {
                "vocab_size": self.vocab_size,
                "max_seq_len": self.max_seq_len,
                "d_model": self.d_model,
                "n_layers": self.n_layers,
                "rnn_type": self.rnn_type,
                "tie_weights": self.tie_weights
            },
            "metadata": metadata or {}
        }
        torch.save(checkpoint, filepath)

        with open(filepath, "rb") as f:
            file_hash = hashlib.sha256(f.read()).hexdigest()
        print(f"[RNNModel] Checkpoint saved: {filepath} (SHA-256: {file_hash[:16]}...)")
        return file_hash

    @classmethod
    def load_checkpoint(cls, filepath: str, map_location: str = "cpu") -> Tuple["RNNLanguageModel", Dict[str, Any]]:
        """Load model from checkpoint."""
        checkpoint = torch.load(filepath, map_location=map_location, weights_only=False)
        cfg = checkpoint["config"]
        model = cls(**cfg)
        model.load_state_dict(checkpoint["model_state_dict"])
        return model, checkpoint.get("metadata", {})
