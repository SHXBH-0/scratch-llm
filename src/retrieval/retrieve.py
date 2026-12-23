"""
Knowledge Retrieval Module.
Loads indexed chunks and performs top-k cosine similarity search with threshold gating and citation formatting.
"""

import os
import json
from typing import List, Dict, Any
from src.retrieval.embed import DomainVectorizer

class KnowledgeRetriever:
    def __init__(self, index_path: str = "artifacts/vector_index/course_knowledge.json"):
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Knowledge index missing at {index_path}")

        with open(index_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.chunks = data["chunks"]
        self.vectorizer = DomainVectorizer()
        self.vectorizer.vocab = data["vocab"]
        self.vectorizer.idf = data["idf"]
        self.vectorizer.num_docs = data["num_chunks"]

        # Parse stored vectors
        self.parsed_vectors = []
        for c in self.chunks:
            parsed = {int(k): v for k, v in c["vector"].items()}
            self.parsed_vectors.append(parsed)

    def retrieve(self, query: str, top_k: int = 3, similarity_threshold: float = 0.05) -> List[Dict[str, Any]]:
        """Retrieve top-k relevant knowledge chunks for a given query."""
        query_vec = self.vectorizer.transform(query)
        if not query_vec:
            return []

        scored = []
        for idx, chunk_vec in enumerate(self.parsed_vectors):
            sim = self.vectorizer.compute_similarity(query_vec, chunk_vec)
            if sim >= similarity_threshold:
                c = self.chunks[idx]
                scored.append({
                    "chunk_id": c["chunk_id"],
                    "source_title": c["source_title"],
                    "citation": c["citation"],
                    "text": c["text"],
                    "score": round(sim, 4)
                })

        # Sort descending by similarity score
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def format_grounded_context(self, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """Format retrieved chunks into a grounded context prompt string."""
        if not retrieved_chunks:
            return "No relevant course material found."

        parts = ["Relevant Course Material:"]
        for idx, chunk in enumerate(retrieved_chunks):
            parts.append(f"[{idx+1}] {chunk['citation']} (Relevance: {chunk['score']}):\n{chunk['text']}")
        return "\n\n".join(parts)
