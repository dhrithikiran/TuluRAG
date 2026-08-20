# src/retriever.py
import json
import os
from pathlib import Path
from typing import List, Tuple, Dict, Any
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Path configuration
SRC_DIR = Path(__file__).resolve().parent
MAIN_DIR = SRC_DIR.parent

MODEL_PATH = MAIN_DIR / "models" / "tulu_minilm_d" / "final"
FALLBACK_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

INDEX_PATH = MAIN_DIR / "indexes" / "experiment_d" / "faiss_index.bin"
PASSAGE_IDS_PATH = MAIN_DIR / "indexes" / "experiment_d" / "passage_ids.json"
DATA_PATH = MAIN_DIR / "data" / "processed" / "all_passages.jsonl"

_CACHE = {}


def load_retriever_components():
    """
    Loads and caches retriever model, FAISS index, and corpus passages.
    """
    if "model" in _CACHE:
        return _CACHE["model"], _CACHE["index"], _CACHE["passages"]

    model_target = str(MODEL_PATH) if MODEL_PATH.exists() else FALLBACK_MODEL
    print(f"Loading Tulu retrieval model from: {model_target}")
    model = SentenceTransformer(model_target)

    if not INDEX_PATH.exists():
        raise FileNotFoundError(f"FAISS index not found at {INDEX_PATH}")
    index = faiss.read_index(str(INDEX_PATH))

    passages = []
    with DATA_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            passages.append(json.loads(line))

    _CACHE["model"] = model
    _CACHE["index"] = index
    _CACHE["passages"] = passages
    return model, index, passages


def retrieve(query: str, top_k: int = 10) -> List[Tuple[int, float, str]]:
    """
    Retrieves top_k relevant passages for a query.
    Returns list of (passage_idx, similarity_score, passage_text).
    """
    model, index, passages = load_retriever_components()
    
    q_vec = model.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
    scores, indices = index.search(q_vec, top_k)
    
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(passages):
            continue
        results.append((int(idx), float(score), passages[idx]["text"]))
    return results