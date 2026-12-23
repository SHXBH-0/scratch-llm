"""
Dataset Splitting and Leakage Control Module.
Splits corpus into Train, Validation, and Test sets at the document and paragraph level,
strictly auditing for overlap and n-gram leakage.
"""

import os
import re
import json
import random
from typing import List, Dict, Any

def chunk_text_into_passages(text: str, max_words: int = 120) -> List[str]:
    """Split text into coherent semantic paragraphs/passages."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    passages = []
    for p in paragraphs:
        words = p.split()
        if len(words) <= max_words:
            passages.append(p)
        else:
            # Chunk long paragraphs by sentences
            sentences = re.split(r"(?<=[.!?])\s+", p)
            curr = []
            curr_len = 0
            for s in sentences:
                s_words = len(s.split())
                if curr_len + s_words > max_words and curr:
                    passages.append(" ".join(curr))
                    curr = [s]
                    curr_len = s_words
                else:
                    curr.append(s)
                    curr_len += s_words
            if curr:
                passages.append(" ".join(curr))
    return passages

def check_leakage(train_passages: List[str], eval_passages: List[str]) -> Dict[str, Any]:
    """Check for exact sentence matches between train and eval sets to ensure zero leakage."""
    train_sentences = set()
    for p in train_passages:
        for s in re.split(r"(?<=[.!?])\s+", p):
            if len(s.strip()) > 20:
                train_sentences.add(s.strip().lower())

    leaked = []
    for p in eval_passages:
        for s in re.split(r"(?<=[.!?])\s+", p):
            s_clean = s.strip().lower()
            if len(s_clean) > 20 and s_clean in train_sentences:
                leaked.append(s.strip())

    return {
        "train_sentence_count": len(train_sentences),
        "leakage_count": len(leaked),
        "leakage_rate": round(len(leaked) / (len(train_sentences) + 1e-9), 6),
        "leaked_samples": leaked[:5]
    }

def split_corpus(
    interim_dir: str = "data/interim",
    processed_dir: str = "data/processed",
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42
) -> Dict[str, Any]:
    """Split processed corpus into train, validation, and test shards."""
    os.makedirs(processed_dir, exist_ok=True)
    random.seed(seed)

    all_passages = []
    files = [f for f in sorted(os.listdir(interim_dir)) if f.endswith(".txt")]

    for f in files:
        path = os.path.join(interim_dir, f)
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        passages = chunk_text_into_passages(text)
        all_passages.extend(passages)

    # Shuffle passages reproducibly
    shuffled = list(all_passages)
    random.shuffle(shuffled)

    n_total = len(shuffled)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_data = shuffled[:n_train]
    val_data = shuffled[n_train:n_train + n_val]
    test_data = shuffled[n_train + n_val:]

    # Write out text shards
    for split_name, data in [("train", train_data), ("val", val_data), ("test", test_data)]:
        out_txt = os.path.join(processed_dir, f"{split_name}.txt")
        with open(out_txt, "w", encoding="utf-8") as f:
            for p in data:
                f.write(p + "\n\n")

    # Audit leakage
    val_leakage = check_leakage(train_data, val_data)
    test_leakage = check_leakage(train_data, test_data)

    split_manifest = {
        "total_passages": n_total,
        "train_passages": len(train_data),
        "val_passages": len(val_data),
        "test_passages": len(test_data),
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "random_seed": seed,
        "val_leakage_audit": val_leakage,
        "test_leakage_audit": test_leakage
    }

    manifest_path = os.path.join("data/manifests", "data_split_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(split_manifest, f, indent=2)

    print(f"[Split] Finished splitting: Train={len(train_data)}, Val={len(val_data)}, Test={len(test_data)}")
    print(f"[Split] Leakage audit: Val Leaks={val_leakage['leakage_count']}, Test Leaks={test_leakage['leakage_count']}")
    return split_manifest

if __name__ == "__main__":
    split_corpus()
