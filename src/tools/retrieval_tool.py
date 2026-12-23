"""
Knowledge Retrieval Tool.
Provides tool interface to query the curriculum vector store and fetch grounded citations.
"""

from typing import Dict, Any, List
from src.retrieval.retrieve import KnowledgeRetriever
from src.retrieval.rerank import LexicalReranker

# Cached singleton retriever to avoid re-reading index file on each query
_RETRIEVER_INSTANCE = None
_RERANKER_INSTANCE = None

def get_retriever() -> KnowledgeRetriever:
    global _RETRIEVER_INSTANCE
    if _RETRIEVER_INSTANCE is None:
        _RETRIEVER_INSTANCE = KnowledgeRetriever()
    return _RETRIEVER_INSTANCE

def retrieve_course_material(
    query: str,
    top_k: int = 3,
    use_reranker: bool = True
) -> Dict[str, Any]:
    """Retrieve grounded knowledge passages for a concept query."""
    retriever = get_retriever()
    chunks = retriever.retrieve(query, top_k=top_k * 2)

    if use_reranker and chunks:
        global _RERANKER_INSTANCE
        if _RERANKER_INSTANCE is None:
            _RERANKER_INSTANCE = LexicalReranker()
        chunks = _RERANKER_INSTANCE.rerank(query, chunks, top_n=top_k)
    else:
        chunks = chunks[:top_k]

    citations = [c["citation"] for c in chunks]
    formatted_context = retriever.format_grounded_context(chunks)

    return {
        "query": query,
        "num_chunks_retrieved": len(chunks),
        "citations": citations,
        "chunks": chunks,
        "formatted_context": formatted_context
    }
