"""
Training Metrics Logging Module.
Logs step-by-step training and validation loss, perplexity, and learning rate curves to CSV and JSON.
"""

import os
import json
import csv
from typing import Dict, Any, List

class MetricsLogger:
    def __init__(self, log_dir: str = "reports", experiment_name: str = "pretrain"):
        self.log_dir = log_dir
        self.experiment_name = experiment_name
        os.makedirs(log_dir, exist_ok=True)

        self.csv_path = os.path.join(log_dir, f"{experiment_name}_metrics.csv")
        self.json_path = os.path.join(log_dir, f"{experiment_name}_metrics.json")
        self.records: List[Dict[str, Any]] = []

        # Initialize CSV header
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "epoch", "train_loss", "val_loss", "val_ppl", "learning_rate"])

    def log(
        self,
        step: int,
        epoch: int,
        train_loss: float,
        val_loss: float,
        val_ppl: float,
        learning_rate: float
    ):
        record = {
            "step": step,
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_ppl": round(val_ppl, 2),
            "learning_rate": learning_rate
        }
        self.records.append(record)

        # Append to CSV
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([step, epoch, record["train_loss"], record["val_loss"], record["val_ppl"], learning_rate])

        # Write to JSON
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(self.records, f, indent=2)

    def get_summary(self) -> Dict[str, Any]:
        if not self.records:
            return {}
        initial_val_loss = self.records[0]["val_loss"]
        final_val_loss = self.records[-1]["val_loss"]
        initial_ppl = self.records[0]["val_ppl"]
        final_ppl = self.records[-1]["val_ppl"]
        return {
            "total_steps": len(self.records),
            "initial_val_loss": initial_val_loss,
            "final_val_loss": final_val_loss,
            "loss_reduction_pct": round((initial_val_loss - final_val_loss) / initial_val_loss * 100, 2),
            "initial_ppl": initial_ppl,
            "final_ppl": final_ppl
        }
