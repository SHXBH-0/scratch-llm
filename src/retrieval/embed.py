"""
Embedding and Vectorizer Module for Knowledge Retrieval.
Implements sublinear TF-IDF and n-gram term vectorization with L2 normalization
for exact cosine similarity search over domain chunks.
"""

import math
import re
from collections import Counter
from typing import List, Dict, Any, Tuple

class DomainVectorizer:
    def __init__(self, min_df: int = 1, ngram_range: Tuple[int, int] = (1, 2)):
        self.min_df = min_df
        self.ngram_range = ngram_range
        self.vocab: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.num_docs = 0

    def _tokenize(self, text: str) -> List[str]:
        # Extract alphanumeric words and basic mathematical/code symbols
        tokens = re.findall(r"\b[a-zA-Z0-9_\-\^]+\b", text.lower())
        ngrams = []
        n_min, n_max = self.ngram_range
        for n in range(n_min, n_max + 1):
            for i in range(len(tokens) - n + 1):
                ngrams.append(" ".join(tokens[i:i+n]))
        return ngrams

    def fit(self, documents: List[str]):
        """Fit vocabulary and compute inverse document frequency (IDF)."""
        self.num_docs = len(documents)
        df_counter = Counter()

        for doc in documents:
            tokens = set(self._tokenize(doc))
            df_counter.update(tokens)

        # Filter by min_df
        self.vocab = {}
        for token, count in df_counter.items():
            if count >= self.min_df:
                idx = len(self.vocab)
                self.vocab[token] = idx
                # Smooth IDF formula: log((1 + N) / (1 + df)) + 1
                self.idf[token] = math.log((1.0 + self.num_docs) / (1.0 + count)) + 1.0

        return self

    def transform(self, text: str) -> Dict[int, float]:
        """Convert a document into an L2-normalized sparse vector representation."""
        tokens = self._tokenize(text)
        tf_counts = Counter(tokens)
        sparse_vec = {}

        norm_sq = 0.0
        for token, count in tf_counts.items():
            if token in self.vocab:
                col = self.vocab[token]
                # Sublinear TF scaling: 1 + log(tf)
                tf_val = 1.0 + math.log(count)
                weight = tf_val * self.idf[token]
                sparse_vec[col] = weight
                norm_sq += weight * weight

        # L2 normalize
        norm = math.sqrt(norm_sq) if norm_sq > 0 else 1.0
        for col in sparse_vec:
            sparse_vec[col] /= norm

        return sparse_vec

    def compute_similarity(self, vec_a: Dict[int, float], vec_b: Dict[int, float]) -> float:
        """Compute cosine similarity between two normalized sparse vectors (dot product)."""
        if len(vec_a) > len(vec_b):
            vec_a, vec_b = vec_b, vec_a
        score = 0.0
        for col, val_a in vec_a.items():
            if col in vec_b:
                score += val_a * vec_b[col]
        return float(score)
