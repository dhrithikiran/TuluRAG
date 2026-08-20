try:
    import streamlit as st
    cache_resource = st.cache_resource
except (ImportError, Exception):
    def cache_resource(fn):
        return fn

from sentence_transformers import CrossEncoder
from typing import List, Tuple

CROSS_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

_CACHED_RERANKER = None

@cache_resource
def get_reranker_model(model_name: str = CROSS_MODEL):
    """
    Loads and caches the cross-encoder model.
    """
    global _CACHED_RERANKER
    if _CACHED_RERANKER is None:
        _CACHED_RERANKER = CrossEncoder(model_name)
    return _CACHED_RERANKER

def rank(query: str, candidates: List[str]) -> List[Tuple[int, float]]:
    """
    Input: textual candidates list.
    Output: list of (candidate_index, score) descending.
    """
    model = get_reranker_model() # This will be instant after the first run
    
    texts = [[query, c] for c in candidates]
    scores = model.predict(texts, show_progress_bar=False) # Progress bar is not needed here
    
    indexed = list(enumerate(scores))
    indexed.sort(key=lambda x: x[1], reverse=True)
    return indexed

# Alias for API consistency
rerank = rank