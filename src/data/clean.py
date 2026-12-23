"""
Data Cleaning and Normalization Module.
Implements configurable filters, Unicode normalization, PII sanitization, and quality validation.
"""

import os
import re
import unicodedata
import json
from typing import Dict, List, Tuple, Any

def normalize_text(text: str) -> str:
    """Normalize Unicode characters and whitespace."""
    # NFKC Unicode normalization
    text = unicodedata.normalize("NFKC", text)
    # Replace non-breaking spaces
    text = text.replace("\u00a0", " ")
    # Normalize smart quotes and dashes
    text = text.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    text = text.replace("—", " - ").replace("–", " - ")
    # Remove control characters except standard whitespace
    text = "".join(ch for ch in text if ch in "\n\r\t" or unicodedata.category(ch)[0] != "C")
    # Collapse multiple consecutive spaces and newlines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()

def sanitize_pii(text: str) -> str:
    """Sanitize potential Personally Identifiable Information (emails, phone numbers, roll numbers)."""
    # Email masking
    text = re.sub(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", "[EMAIL_REDACTED]", text)
    # Phone number masking
    text = re.sub(r"(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}", "[PHONE_REDACTED]", text)
    return text

def clean_document(content: str, min_chars: int = 50, max_chars: int = 20000) -> Tuple[str, Dict[str, Any]]:
    """Clean a document and generate quality metrics."""
    cleaned = normalize_text(content)
    cleaned = sanitize_pii(cleaned)

    is_valid = (min_chars <= len(cleaned) <= max_chars)
    metrics = {
        "original_chars": len(content),
        "cleaned_chars": len(cleaned),
        "word_count": len(cleaned.split()),
        "is_valid": is_valid
    }
    return cleaned, metrics

def clean_corpus(raw_dir: str = "data/raw", interim_dir: str = "data/interim") -> List[Dict[str, Any]]:
    """Clean all raw documents and save to interim directory with quality report."""
    os.makedirs(interim_dir, exist_ok=True)
    report = []

    for fname in os.listdir(raw_dir):
        if not fname.endswith(".txt"):
            continue
        raw_path = os.path.join(raw_dir, fname)
        with open(raw_path, "r", encoding="utf-8") as f:
            raw_text = f.read()

        cleaned_text, metrics = clean_document(raw_text)
        out_path = os.path.join(interim_dir, fname)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(cleaned_text)

        metrics["filename"] = fname
        metrics["saved_path"] = out_path
        report.append(metrics)

    report_path = os.path.join("data/manifests", "cleaning_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[Clean] Processed {len(report)} documents into {interim_dir}. Report saved to {report_path}")
    return report

if __name__ == "__main__":
    clean_corpus()
