"""
Checkpoint and Artifact Management Module.
Handles saving and loading of model weights, optimizer states, training metadata,
and computes cryptographic SHA-256 hashes to guarantee provenance.
"""

import os
import json
import hashlib
import torch
from typing import Dict, Any, Tuple, Optional

def compute_sha256(filepath: str) -> str:
    """Compute SHA-256 hash of a file."""
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            sha.update(chunk)
    return sha.hexdigest()

def save_checkpoint(
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    step: int,
    epoch: int,
    train_loss: float,
    val_loss: float,
    val_ppl: float,
    config: Dict[str, Any],
    output_path: str,
    extra_metadata: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Save full training checkpoint with state dictionaries and metadata."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    state = {
        "step": step,
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_ppl": val_ppl,
        "config": config,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
        "extra_metadata": extra_metadata or {}
    }

    torch.save(state, output_path)
    file_hash = compute_sha256(output_path)

    # Save accompanying human-readable JSON metadata card
    meta_path = output_path.replace(".pt", "_metadata.json")
    meta_record = {
        "checkpoint_file": os.path.basename(output_path),
        "sha256_hash": file_hash,
        "step": step,
        "epoch": epoch,
        "train_loss": round(train_loss, 4),
        "val_loss": round(val_loss, 4),
        "val_ppl": round(val_ppl, 2),
        "config": config,
        "parameter_counts": model.count_parameters() if hasattr(model, "count_parameters") else {},
        "extra_metadata": extra_metadata or {}
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_record, f, indent=2)

    print(f"[Checkpoint] Saved {output_path} (SHA-256: {file_hash[:16]}...)")
    return meta_record

def load_checkpoint(filepath: str, map_location: str = "cpu") -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load checkpoint and verify against existing metadata if present."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Checkpoint not found at: {filepath}")

    curr_hash = compute_sha256(filepath)
    checkpoint = torch.load(filepath, map_location=map_location, weights_only=False)

    meta_path = filepath.replace(".pt", "_metadata.json")
    metadata = {}
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        if metadata.get("sha256_hash") != curr_hash:
            print(f"[Warning] SHA-256 mismatch on checkpoint {filepath}!")

    metadata["current_sha256"] = curr_hash
    return checkpoint, metadata
