"""
Document Chunking Module for RAG Knowledge Base.
Splits curriculum texts into semantically coherent passages with sliding window overlap,
preserving document titles, section headers, and unique chunk identifiers.
"""

import os
import re
import json
from typing import List, Dict, Any

def chunk_text(
    text: str,
    source_id: str,
    source_title: str,
    chunk_size: int = 150,
    chunk_overlap: int = 25
) -> List[Dict[str, Any]]:
    """
    Split text into word-based chunks with overlap, attaching metadata and citations.
    """
    # Split text into paragraphs first
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    chunk_counter = 1

    for p_idx, paragraph in enumerate(paragraphs):
        words = paragraph.split()
        if not words:
            continue

        if len(words) <= chunk_size:
            chunk_id = f"{source_id}_p{p_idx+1}_c{chunk_counter}"
            chunks.append({
                "chunk_id": chunk_id,
                "source_id": source_id,
                "source_title": source_title,
                "paragraph_idx": p_idx + 1,
                "text": paragraph,
                "word_count": len(words),
                "citation": f"[{source_title}, Chunk {chunk_counter}]"
            })
            chunk_counter += 1
        else:
            # Sliding window over long paragraphs
            step = chunk_size - chunk_overlap
            for start in range(0, len(words), step):
                end = min(start + chunk_size, len(words))
                sub_text = " ".join(words[start:end])
                chunk_id = f"{source_id}_p{p_idx+1}_c{chunk_counter}"
                chunks.append({
                    "chunk_id": chunk_id,
                    "source_id": source_id,
                    "source_title": source_title,
                    "paragraph_idx": p_idx + 1,
                    "text": sub_text,
                    "word_count": len(sub_text.split()),
                    "citation": f"[{source_title}, Chunk {chunk_counter}]"
                })
                chunk_counter += 1
                if end == len(words):
                    break

    return chunks

def build_knowledge_chunks(raw_dir: str = "data/raw", manifest_path: str = "data/manifests/raw_data_manifest.json") -> List[Dict[str, Any]]:
    """Generate chunks for all documents listed in the raw manifest."""
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Manifest missing at {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    all_chunks = []
    for item in manifest:
        filepath = item["filepath"]
        source_id = item["source_id"]
        source_title = item["title"]

        with open(filepath, "r", encoding="utf-8") as fh:
            content = fh.read()

        doc_chunks = chunk_text(content, source_id=source_id, source_title=source_title)
        all_chunks.extend(doc_chunks)

    print(f"[RAG Chunker] Created {len(all_chunks)} chunks across {len(manifest)} documents")
    return all_chunks

if __name__ == "__main__":
    chunks = build_knowledge_chunks()
