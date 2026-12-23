"""
Vector Index Creation and Persistence Module.
Fits DomainVectorizer on chunked curriculum knowledge base and builds inverted vector store.
"""

import os
import json
from typing import List, Dict, Any
from src.retrieval.chunk import build_knowledge_chunks
from src.retrieval.embed import DomainVectorizer

def build_and_save_index(
    output_index_path: str = "artifacts/vector_index/course_knowledge.json",
    raw_dir: str = "data/raw"
) -> Dict[str, Any]:
    os.makedirs(os.path.dirname(output_index_path), exist_ok=True)

    chunks = build_knowledge_chunks(raw_dir=raw_dir)
    corpus_texts = [c["text"] for c in chunks]

    # Fit DomainVectorizer
    vectorizer = DomainVectorizer(min_df=1, ngram_range=(1, 2))
    vectorizer.fit(corpus_texts)

    # Transform all chunks to sparse vectors
    indexed_chunks = []
    for c in chunks:
        vec = vectorizer.transform(c["text"])
        indexed_chunks.append({
            "chunk_id": c["chunk_id"],
            "source_id": c["source_id"],
            "source_title": c["source_title"],
            "paragraph_idx": c["paragraph_idx"],
            "text": c["text"],
            "word_count": c["word_count"],
            "citation": c["citation"],
            "vector": {str(k): round(v, 6) for k, v in vec.items()}
        })

    index_data = {
        "num_chunks": len(indexed_chunks),
        "vocab_size": len(vectorizer.vocab),
        "vocab": vectorizer.vocab,
        "idf": {k: round(v, 6) for k, v in vectorizer.idf.items()},
        "chunks": indexed_chunks
    }

    with open(output_index_path, "w", encoding="utf-8") as f:
        json.dump(index_data, f, indent=2)

    print(f"[RAG Index] Built vector index with {len(indexed_chunks)} chunks, vocab={len(vectorizer.vocab)} -> {output_index_path}")
    return index_data

if __name__ == "__main__":
    build_and_save_index()
