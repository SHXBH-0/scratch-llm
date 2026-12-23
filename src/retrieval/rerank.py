"""
Knowledge Reranking Module.
Reranks retrieved candidate chunks using query term coverage and lexical alignment.
"""

import re
from typing import List, Dict, Any

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "between", "by", "can", "compare",
    "could", "course", "define", "describe", "difference", "did", "do", "does",
    "explain", "for", "from", "give", "how", "in", "into", "is", "it", "make",
    "me", "notes", "of", "on", "or", "tell", "that", "the", "this", "to", "using",
    "what", "when", "where", "which", "who", "why", "with", "would",
}


class LexicalReranker:
    def __init__(self, length_penalty: float = 0.05):
        self.length_penalty = length_penalty

    def rerank(self, query: str, candidates: List[Dict[str, Any]], top_n: int = 3) -> List[Dict[str, Any]]:
        """Rerank candidates using stopword-filtered whole-term coverage and cosine score fusion."""
        if not candidates:
            return []

        raw_terms = set(re.findall(r"\b[a-zA-Z0-9_\-\^]+\b", query.lower()))
        query_terms = {t for t in raw_terms if t not in STOPWORDS and len(t) > 1} or raw_terms
        reranked = []

        for c in candidates:
            chunk_text = c["text"].lower()
            term_matches = sum(
                1 for term in query_terms
                if re.search(rf"\b{re.escape(term)}\b", chunk_text)
            )
            coverage = term_matches / max(1, len(query_terms))

            # Fused score: 0.5 * base_cosine + 0.5 * content-term coverage
            fused_score = 0.5 * c["score"] + 0.5 * coverage
            item = dict(c)
            item["fused_score"] = round(fused_score, 4)
            item["query_coverage"] = round(coverage, 4)
            item["content_matches"] = term_matches
            reranked.append(item)

        reranked.sort(key=lambda x: x["fused_score"], reverse=True)
        return reranked[:top_n]
