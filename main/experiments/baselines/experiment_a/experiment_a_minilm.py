"""
Experiment A — Tulu RAG Retrieval Evaluation
Model: sentence-transformers/all-MiniLM-L6-v2

Pipeline:
    Tulu query
        ↓ encode (no prefix, normalize_embeddings=True)
    all-MiniLM-L6-v2
        ↓
    FAISS IndexFlatIP (cosine similarity on unit vectors)
        ↓
    Top-20 retrieval
        ↓
    Recall@5, Recall@20, MRR@20 (and MRR@5 for comparison)

Corpus:  data/processed/all_passages.jsonl  (3,292 passages)
Queries: evaluation/eval_questions_tulu.json (90 Tulu/tcy queries)

Results saved to:
    experiments/results/exp_a_minilm_summary.json
    experiments/results/exp_a_minilm_results.json

IMPORTANT:
    This script builds its OWN FAISS index (IndexFlatIP, 384-dim).
    It does NOT use or overwrite the existing faiss_index.bin.
    The existing evaluation/results/ files are never touched.
"""

import json
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# MiniLM is a symmetric model — no instruction prefix needed.
# (E5 models require "query: " / "passage: " prefixes; MiniLM does not.)
QUERY_PREFIX = ""

# Normalize embeddings → unit vectors → cosine similarity via IndexFlatIP.
NORMALIZE = True

TOP_K_RETRIEVE = 20   # retrieve this many from FAISS
TOP_K_5        = 5    # slice for Recall@5 / MRR@5
TOP_K_20       = 20   # slice for Recall@20 / MRR@20

BATCH_SIZE = 64       # for corpus encoding


# ============================================================
# PATHS
# ============================================================

EXPERIMENTS_DIR = Path(__file__).resolve().parent
MAIN_DIR        = Path(__file__).resolve().parents[3]

CORPUS_FILE = MAIN_DIR / "data" / "processed" / "all_passages.jsonl"
EVAL_FILE   = MAIN_DIR / "evaluation" / "eval_questions_tulu.json"

RESULTS_DIR     = MAIN_DIR / "results"
SUMMARY_FILE    = RESULTS_DIR / "experiment_a_summary.json"
RESULTS_FILE    = RESULTS_DIR / "experiment_a_results.json"


# ============================================================
# LOAD PASSAGES
# ============================================================

def load_passages():
    passages = []
    with CORPUS_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            passage_id = record.get("id")
            text       = record.get("text")
            if passage_id is None:
                raise ValueError("Passage missing 'id' field.")
            if text is None:
                raise ValueError(f"Passage {passage_id} missing 'text' field.")
            passages.append({"id": str(passage_id), "text": text})
    return passages


# ============================================================
# LOAD TULU EVALUATION QUESTIONS
# ============================================================

def load_questions():
    with EVAL_FILE.open("r", encoding="utf-8") as f:
        questions = json.load(f)

    # Accept language codes "tulu" or "tcy"
    questions = [
        item for item in questions
        if str(item.get("language", "")).lower() in ("tulu", "tcy")
    ]

    if not questions:
        raise ValueError(
            "No Tulu questions found in eval file.\n"
            "Check the 'language' field in eval_questions_tulu.json."
        )
    return questions


# ============================================================
# BUILD FAISS INDEX (IndexFlatIP — cosine on unit vectors)
# ============================================================

def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype("float32"))
    return index


# ============================================================
# METRICS
# ============================================================

def recall_at_k(retrieved_ids, relevant_ids, k: int) -> int:
    """
    Binary hit: 1 if any of the top-k retrieved IDs is in relevant_ids.
    Returns 0 or 1.
    """
    return int(any(pid in relevant_ids for pid in retrieved_ids[:k]))


def reciprocal_rank_at_k(retrieved_ids, relevant_ids, k: int) -> float:
    """
    Reciprocal rank within the top-k retrieved results.
    Returns 1/rank of the first relevant hit, or 0.0 if not found.
    """
    for rank, pid in enumerate(retrieved_ids[:k], start=1):
        if pid in relevant_ids:
            return 1.0 / rank
    return 0.0


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 60)
    print("EXPERIMENT A — all-MiniLM-L6-v2")
    print("=" * 60)
    print()

    # --------------------------------------------------------
    # 1. Load corpus
    # --------------------------------------------------------

    print(f"Loading corpus from:\n  {CORPUS_FILE}")
    passages     = load_passages()
    passage_ids  = [p["id"]   for p in passages]
    passage_texts= [p["text"] for p in passages]
    print(f"  → {len(passages)} passages loaded.")
    print()

    # --------------------------------------------------------
    # 2. Load Tulu queries
    # --------------------------------------------------------

    print(f"Loading Tulu queries from:\n  {EVAL_FILE}")
    questions = load_questions()
    print(f"  → {len(questions)} Tulu queries loaded.")
    print()

    # --------------------------------------------------------
    # 3. Load embedding model
    # --------------------------------------------------------

    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    print("  → Model loaded.")
    print()

    # --------------------------------------------------------
    # 4. Encode corpus
    # --------------------------------------------------------

    print(f"Encoding {len(passage_texts)} passages ...")
    print(f"  normalize_embeddings = {NORMALIZE}")
    print(f"  batch_size           = {BATCH_SIZE}")

    t0 = time.perf_counter()
    corpus_embeddings = model.encode(
        passage_texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=NORMALIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype("float32")
    corpus_encode_sec = time.perf_counter() - t0

    print(f"  → Corpus embeddings shape: {corpus_embeddings.shape}")
    print(f"  → Encoding time: {corpus_encode_sec:.1f}s")
    print()

    # --------------------------------------------------------
    # 5. Build FAISS index (IndexFlatIP for cosine similarity)
    # --------------------------------------------------------

    print("Building FAISS IndexFlatIP ...")
    index = build_faiss_index(corpus_embeddings)
    print(f"  → Index built: {index.ntotal} vectors, dim={index.d}")
    print()

    # --------------------------------------------------------
    # 6. Evaluate each query
    # --------------------------------------------------------

    print("Evaluating queries ...")
    print()

    results = []

    r5_list  = []   # per-query Recall@5
    r20_list = []   # per-query Recall@20
    rr5_list = []   # per-query reciprocal rank @ 5
    rr20_list= []   # per-query reciprocal rank @ 20

    latencies_ms = []

    for i, item in enumerate(questions, start=1):

        question_id   = item["question_id"]
        question      = item["question"]
        language      = item.get("language", "tcy")
        category      = item.get("category", "")
        relevant_ids  = set(str(x) for x in item["relevant_passage_ids"])

        # -- Encode query (no prefix for MiniLM) --
        query_text = QUERY_PREFIX + question
        t_start    = time.perf_counter()

        query_vec = model.encode(
            [query_text],
            normalize_embeddings=NORMALIZE,
            convert_to_numpy=True,
        ).astype("float32")

        # -- FAISS search --
        scores, indices = index.search(query_vec, TOP_K_RETRIEVE)

        latency_ms = (time.perf_counter() - t_start) * 1000

        # -- Map indices → passage IDs --
        retrieved_ids = [
            passage_ids[int(idx)]
            for idx in indices[0]
            if idx >= 0
        ]

        # -- Compute metrics --
        r5  = recall_at_k(retrieved_ids, relevant_ids, TOP_K_5)
        r20 = recall_at_k(retrieved_ids, relevant_ids, TOP_K_20)
        rr5 = reciprocal_rank_at_k(retrieved_ids, relevant_ids, TOP_K_5)
        rr20= reciprocal_rank_at_k(retrieved_ids, relevant_ids, TOP_K_20)

        r5_list.append(r5)
        r20_list.append(r20)
        rr5_list.append(rr5)
        rr20_list.append(rr20)
        latencies_ms.append(latency_ms)

        results.append({
            "question_id"          : question_id,
            "question"             : question,
            "language"             : language,
            "category"             : category,
            "relevant_passage_ids" : list(relevant_ids),
            "top_20_ids"           : retrieved_ids,
            "recall_at_5"          : r5,
            "recall_at_20"         : r20,
            "reciprocal_rank_at_5" : rr5,
            "reciprocal_rank_at_20": rr20,
            "latency_ms"           : latency_ms,
        })

        if i % 10 == 0 or i == len(questions):
            print(f"  [{i:3d}/{len(questions)}]  "
                  f"R@5={r5}  R@20={r20}  RR@20={rr20:.4f}  "
                  f"({latency_ms:.1f} ms)")

    # --------------------------------------------------------
    # 7. Aggregate metrics
    # --------------------------------------------------------

    n = len(questions)

    recall_at_5  = sum(r5_list)   / n
    recall_at_20 = sum(r20_list)  / n
    mrr_at_5     = sum(rr5_list)  / n
    mrr_at_20    = sum(rr20_list) / n

    median_latency_ms = float(np.median(latencies_ms))
    p95_latency_ms    = float(np.percentile(latencies_ms, 95))

    # Count diagnostic breakdown
    in_top5          = sum(r5_list)
    in_top20_not_top5= sum(r20 - r5 for r5, r20 in zip(r5_list, r20_list))
    not_in_top20     = n - sum(r20_list)

    # --------------------------------------------------------
    # 8. Print report
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Model   : {MODEL_NAME}")
    print(f"Dataset : eval_questions_tulu.json")
    print(f"Queries : {n}")
    print(f"Corpus  : {len(passages)} passages")
    print(f"Index   : IndexFlatIP (cosine, normalized)")
    print(f"Prefix  : {'none' if not QUERY_PREFIX else repr(QUERY_PREFIX)}")
    print()
    print(f"  Recall@5   : {recall_at_5 * 100:.2f}%   ({sum(r5_list)}/{n})")
    print(f"  Recall@20  : {recall_at_20 * 100:.2f}%  ({sum(r20_list)}/{n})")
    print(f"  MRR@5      : {mrr_at_5:.4f}")
    print(f"  MRR@20     : {mrr_at_20:.4f}")
    print()
    print("  Retrieval diagnostic:")
    print(f"    Relevant in top-5            : {in_top5}")
    print(f"    Relevant in top-20, not top-5: {in_top20_not_top5}")
    print(f"    Not in top-20                : {not_in_top20}")
    print()
    print(f"  Latency (encode + search):")
    print(f"    Median : {median_latency_ms:.2f} ms")
    print(f"    P95    : {p95_latency_ms:.2f} ms")

    # --------------------------------------------------------
    # 9. Save results
    # --------------------------------------------------------

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    summary = {
        "experiment"   : "A",
        "model"        : MODEL_NAME,
        "dataset"      : "eval_questions_tulu.json",
        "query_prefix" : QUERY_PREFIX,
        "normalize"    : NORMALIZE,
        "index_type"   : "IndexFlatIP",
        "num_queries"  : n,
        "corpus_size"  : len(passages),
        "metrics": {
            "recall_at_5"  : recall_at_5,
            "recall_at_20" : recall_at_20,
            "mrr_at_5"     : mrr_at_5,
            "mrr_at_20"    : mrr_at_20,
        },
        "retrieval_diagnostic": {
            "relevant_in_top5"            : in_top5,
            "relevant_in_top20_not_top5"  : in_top20_not_top5,
            "relevant_not_in_top20"       : not_in_top20,
            "recall_at_5_pct"             : recall_at_5  * 100,
            "recall_at_20_pct"            : recall_at_20 * 100,
        },
        "latency": {
            "median_ms" : median_latency_ms,
            "p95_ms"    : p95_latency_ms,
        },
    }

    with SUMMARY_FILE.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    with RESULTS_FILE.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print()
    print(f"  Summary  → {SUMMARY_FILE}")
    print(f"  Results  → {RESULTS_FILE}")
    print()
    print("=" * 60)


if __name__ == "__main__":
    main()
