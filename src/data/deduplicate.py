"""
Data Deduplication Module.
Detects exact and near-duplicate passages using n-gram shingles and Jaccard similarity.
"""

import os
import json
import hashlib
from typing import List, Dict, Set, Tuple, Any

def get_character_ngrams(text: str, n: int = 5) -> Set[str]:
    """Extract character n-grams from normalized text."""
    clean = "".join(text.split()).lower()
    if len(clean) < n:
        return {clean}
    return {clean[i:i+n] for i in range(len(clean) - n + 1)}

def jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    """Calculate Jaccard similarity between two sets."""
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a.intersection(set_b))
    union = len(set_a.union(set_b))
    return intersection / union if union > 0 else 0.0

def deduplicate_corpus(
    interim_dir: str = "data/interim",
    threshold: float = 0.85
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Scan documents for exact and near-duplicate content."""
    files = [f for f in sorted(os.listdir(interim_dir)) if f.endswith(".txt")]
    docs = []

    for f in files:
        path = os.path.join(interim_dir, f)
        with open(path, "r", encoding="utf-8") as fh:
            content = fh.read()
        docs.append({
            "filename": f,
            "path": path,
            "content": content,
            "exact_hash": hashlib.md5(content.encode("utf-8")).hexdigest(),
            "ngrams": get_character_ngrams(content, n=5)
        })

    kept_files = []
    removed_files = []
    comparisons = []

    for i in range(len(docs)):
        is_dup = False
        for j in range(len(kept_files)):
            prev = kept_files[j]
            # Exact match check
            if docs[i]["exact_hash"] == prev["exact_hash"]:
                is_dup = True
                comparisons.append({
                    "doc_a": prev["filename"],
                    "doc_b": docs[i]["filename"],
                    "similarity": 1.0,
                    "type": "exact_duplicate",
                    "action": "drop_b"
                })
                break

            # Near-duplicate check
            sim = jaccard_similarity(docs[i]["ngrams"], prev["ngrams"])
            comparisons.append({
                "doc_a": prev["filename"],
                "doc_b": docs[i]["filename"],
                "similarity": round(sim, 4),
                "type": "near_duplicate" if sim >= threshold else "distinct",
                "action": "drop_b" if sim >= threshold else "keep"
            })
            if sim >= threshold:
                is_dup = True
                break

        if not is_dup:
            kept_files.append(docs[i])
        else:
            removed_files.append(docs[i]["filename"])

    report = {
        "total_documents": len(docs),
        "kept_documents": len(kept_files),
        "dropped_documents": len(removed_files),
        "removed_filenames": removed_files,
        "pairwise_comparisons": comparisons
    }

    report_path = os.path.join("data/manifests", "deduplication_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[Deduplicate] Kept {len(kept_files)}/{len(docs)} documents. Dropped {len(removed_files)}. Report: {report_path}")
    return [d["filename"] for d in kept_files], comparisons

if __name__ == "__main__":
    deduplicate_corpus()
