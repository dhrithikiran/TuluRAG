# src/embed_index.py
import json
import os
from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# --- Path configuration ---
SRC_DIR = Path(__file__).resolve().parent
MAIN_DIR = SRC_DIR.parent

DATASET_PATH = MAIN_DIR / "data" / "processed" / "all_passages.jsonl"
MODEL_PATH = MAIN_DIR / "models" / "tulu_minilm_d" / "final"
FALLBACK_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

INDEX_DIR = MAIN_DIR / "indexes" / "experiment_d"
INDEX_PATH = INDEX_DIR / "faiss_index.bin"
PASSAGE_IDS_PATH = INDEX_DIR / "passage_ids.json"


def main():
    if not DATASET_PATH.exists():
        print(f"ERROR: Dataset not found at {DATASET_PATH}")
        return

    model_target = str(MODEL_PATH) if MODEL_PATH.exists() else FALLBACK_MODEL
    print(f"Loading retrieval model from: {model_target}")
    model = SentenceTransformer(model_target)

    passages = []
    with DATASET_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            passages.append(json.loads(line))

    if not passages:
        print("ERROR: The dataset file is empty.")
        return

    texts = [p["text"] for p in passages]
    passage_ids = [str(p["id"]) for p in passages]
    print(f"Loaded {len(texts)} passages.")

    print("Encoding passages with cosine normalization...")
    embeddings = model.encode(
        texts,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True
    ).astype("float32")

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, str(INDEX_PATH))
    with PASSAGE_IDS_PATH.open("w", encoding="utf-8") as f:
        json.dump(passage_ids, f, ensure_ascii=False, indent=2)

    print(f"FAISS IndexFlatIP saved to: {INDEX_PATH}")
    print(f"Passage IDs saved to:        {PASSAGE_IDS_PATH}")


if __name__ == "__main__":
    main()