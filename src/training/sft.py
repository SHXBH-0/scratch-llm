"""
Supervised Fine-Tuning (SFT) Module.
Adapts the pretrained M1 model for instruction following and educational dialogue.
Applies prompt-loss masking so gradients are computed strictly on assistant responses.
Saves the M2 (Instruction-Tuned) checkpoint.
"""

import os
import json
import yaml
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer
from src.model.transformer import DecoderOnlyTransformer
from src.training.checkpoint import save_checkpoint, load_checkpoint
from src.training.train_logging import MetricsLogger

class SFTDataset(Dataset):
    def __init__(self, jsonl_file: str, tokenizer: Tokenizer, max_seq_len: int = 128):
        self.samples = []
        pad_id = tokenizer.token_to_id("<|pad|>") or 0

        with open(jsonl_file, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line.strip())
                prompt = item["prompt"]
                response = item["response"]

                # Encode prompt and full sequence
                prompt_ids = tokenizer.encode(prompt).ids
                full_ids = tokenizer.encode(prompt + response).ids

                if len(full_ids) > max_seq_len:
                    full_ids = full_ids[:max_seq_len]

                # Create target tensor with prompt tokens masked to -100
                targets = list(full_ids)
                prompt_len = min(len(prompt_ids), len(targets))
                for i in range(prompt_len):
                    targets[i] = -100 # PyTorch CrossEntropy ignore_index

                # Pad to max_seq_len
                pad_len = max_seq_len - len(full_ids)
                input_padded = full_ids + [pad_id] * pad_len
                targets_padded = targets + [-100] * pad_len

                self.samples.append((
                    torch.tensor(input_padded, dtype=torch.long),
                    torch.tensor(targets_padded, dtype=torch.long)
                ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def train_sft(
    m1_checkpoint_path: str = "artifacts/checkpoints/m1_pretrained.pt",
    sft_data_path: str = "data/processed/sft_data.jsonl",
    config_path: str = "configs/train.yaml",
    tokenizer_path: str = "artifacts/tokenizer/tokenizer.json",
    output_path: str = "artifacts/checkpoints/m2_sft.pt"
):
    with open(config_path) as f:
        train_cfg = yaml.safe_load(f)["sft"]

    # Select compute device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"[SFT] Using compute device: {device}")

    # Load Tokenizer
    tokenizer = Tokenizer.from_file(tokenizer_path)

    # Load M1 Pretrained Checkpoint
    checkpoint, meta = load_checkpoint(m1_checkpoint_path, map_location=device)
    model_cfg = checkpoint["config"]

    # Filter config keys matching DecoderOnlyTransformer constructor
    valid_args = {"vocab_size", "max_seq_len", "d_model", "n_layers", "n_heads", "d_ff", "dropout", "bias", "eps", "tie_weights"}
    clean_model_cfg = {k: v for k, v in model_cfg.items() if k in valid_args}

    model = DecoderOnlyTransformer(**clean_model_cfg).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"[SFT] Loaded base M1 model weights from {m1_checkpoint_path}")

    # Prepare SFT dataset
    seq_len = model_cfg.get("max_seq_len", 128)
    dataset = SFTDataset(sft_data_path, tokenizer, max_seq_len=seq_len)
    dataloader = DataLoader(dataset, batch_size=train_cfg.get("batch_size", 4), shuffle=True)
    print(f"[SFT] Prepared SFT dataset: {len(dataset)} instruction pairs")

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 2e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01))
    )

    logger = MetricsLogger(log_dir="reports", experiment_name="sft")
    max_steps = train_cfg.get("max_steps", 60)

    model.train()
    step = 0
    epoch = 0

    while step < max_steps:
        epoch += 1
        for inputs, targets in dataloader:
            if step >= max_steps:
                break
            step += 1

            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            _, loss = model(inputs, targets=targets)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg.get("grad_clip_norm", 1.0)))
            optimizer.step()

            if step % train_cfg.get("eval_interval", 15) == 0 or step == max_steps:
                logger.log(step, epoch, loss.item(), loss.item(), 0.0, float(train_cfg.get("learning_rate", 2e-4)))
                print(f"[SFT Step {step}/{max_steps}] Loss: {loss.item():.4f}")

    # Save M2 (Instruction Tuned) Checkpoint
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        step=step,
        epoch=epoch,
        train_loss=loss.item(),
        val_loss=loss.item(),
        val_ppl=0.0,
        config=model_cfg,
        output_path=output_path,
        extra_metadata={"model_stage": "M2", "description": "Supervised fine-tuned instruction model"}
    )
    print(f"[SFT Complete] Saved M2 instruction-tuned model to {output_path}")

if __name__ == "__main__":
    train_sft()
