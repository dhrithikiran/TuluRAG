"""
Experiment E: Two-Stage Dense Retrieval + Cross-Encoder Reranker
Evaluates two-stage retrieval on the 90 frozen human-annotated Tulu queries.
Compares:
1. Experiment D Dense Retrieval alone (Top-20 candidates)
2. Experiment E: Dense Exp D (Top-20) + Multilingual Cross-Encoder (cross-encoder/mmarco-mMiniLMv2-L12-H384-v1)
3. Ablation: Dense Exp D (Top-20) + English Monolingual Cross-Encoder (cross-encoder/ms-marco-MiniLM-L-6-v2)
"""

import json
import time
import argparse
import numpy as np
import faiss
from pathlib import Path
from typing import List, Dict, Any, Tuple
from sentence_transformers import SentenceTransformer, CrossEncoder


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data" / "processed"
INDEX_DIR = ROOT_DIR / "indexes" / "experiment_d"
MODEL_DIR = ROOT_DIR / "models" / "tulu_minilm_d" / "final"
EVAL_FILE = ROOT_DIR / "evaluation" / "eval_questions_tulu.json"
RESULTS_DIR = ROOT_DIR / "results"


def compute_metrics(results: List[Dict[str, Any]]) -> Dict[str, float]:
    n = len(results)
    if n == 0:
        return {}
    r1 = sum(1 for r in results if r["hit_at_1"]) / n
    r5 = sum(1 for r in results if r["hit_at_5"]) / n
    r10 = sum(1 for r in results if r["hit_at_10"]) / n
    r20 = sum(1 for r in results if r["hit_at_20"]) / n
    mrr5 = float(np.mean([r["reciprocal_rank_5"] for r in results]))
    mrr10 = float(np.mean([r["reciprocal_rank_10"] for r in results]))
    mrr20 = float(np.mean([r["reciprocal_rank_20"] for r in results]))
    lat = float(np.median([r["latency_ms"] for r in results]))
    return {
        "recall_at_1": round(r1, 4),
        "recall_at_5": round(r5, 4),
        "recall_at_10": round(r10, 4),
        "recall_at_20": round(r20, 4),
        "mrr_at_5": round(mrr5, 4),
        "mrr_at_10": round(mrr10, 4),
        "mrr_at_20": round(mrr20, 4),
        "median_latency_ms": round(lat, 2),
        "num_queries": n,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Two-Stage Dense + Cross-Encoder Retrieval")
    parser.add_argument("--candidate_k", type=int, default=20, help="Number of dense candidates to rerank")
    parser.add_argument("--multilingual_ce", type=str, default="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    parser.add_argument("--english_ce", type=str, default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    args = parser.parse_args()

    print("=" * 70)
    print("EXPERIMENT E: TWO-STAGE DENSE RETRIEVAL + CROSS-ENCODER RERANKER")
    print("=" * 70)

    # 1. Load Corpus & Index
    corpus_file = DATA_DIR / "all_passages.jsonl"
    index_file = INDEX_DIR / "faiss_index.bin"
    pids_file = INDEX_DIR / "passage_ids.json"

    print(f"Loading corpus from: {corpus_file}")
    with corpus_file.open("r", encoding="utf-8") as f:
        corpus = [json.loads(line) for line in f]
    passages_text = [p["text"] for p in corpus]

    print(f"Loading FAISS index from: {index_file}")
    index = faiss.read_index(str(index_file))
    with pids_file.open("r", encoding="utf-8") as f:
        passage_ids = [str(pid) for pid in json.load(f)]

    # 2. Load Dense Model
    print(f"Loading Dense Model from: {MODEL_DIR}")
    dense_model = SentenceTransformer(str(MODEL_DIR))

    # 3. Load Cross-Encoders
    print(f"Loading Multilingual Cross-Encoder: {args.multilingual_ce}")
    multi_ce = CrossEncoder(args.multilingual_ce)

    print(f"Loading English Cross-Encoder: {args.english_ce}")
    eng_ce = CrossEncoder(args.english_ce)

    # 4. Load Evaluation Questions
    with EVAL_FILE.open("r", encoding="utf-8") as f:
        eval_questions = json.load(f)
    print(f"Loaded {len(eval_questions)} frozen Tulu evaluation queries.\n")

    dense_results = []
    multi_ce_results = []
    eng_ce_results = []

    for q in eval_questions:
        q_id = q.get("question_id", q.get("id", ""))
        q_text = q["question"]
        gold_ids = set(str(pid) for pid in q["relevant_passage_ids"])

        # Stage 1: Dense Retrieval (Top-K)
        t0 = time.perf_counter()
        q_emb = dense_model.encode([q_text], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        scores, indices = index.search(q_emb, args.candidate_k)
        t1 = time.perf_counter()
        dense_lat = (t1 - t0) * 1000

        top_indices = indices[0].tolist()
        top_pids = [passage_ids[idx] for idx in top_indices]
        top_texts = [passages_text[idx] for idx in top_indices]

        # Stage 1 Metrics
        rr5 = 0.0
        for r, pid in enumerate(top_pids[:5], start=1):
            if pid in gold_ids:
                rr5 = 1.0 / r
                break
        rr10 = 0.0
        for r, pid in enumerate(top_pids[:10], start=1):
            if pid in gold_ids:
                rr10 = 1.0 / r
                break
        rr20 = 0.0
        for r, pid in enumerate(top_pids[:20], start=1):
            if pid in gold_ids:
                rr20 = 1.0 / r
                break

        dense_results.append({
            "query_id": q_id,
            "query": q_text,
            "hit_at_1": any(pid in gold_ids for pid in top_pids[:1]),
            "hit_at_5": any(pid in gold_ids for pid in top_pids[:5]),
            "hit_at_10": any(pid in gold_ids for pid in top_pids[:10]),
            "hit_at_20": any(pid in gold_ids for pid in top_pids[:20]),
            "reciprocal_rank_5": rr5,
            "reciprocal_rank_10": rr10,
            "reciprocal_rank_20": rr20,
            "latency_ms": dense_lat,
        })

        # Stage 2A: Multilingual Cross-Encoder Reranking
        pairs = [[q_text, t] for t in top_texts]
        t2 = time.perf_counter()
        m_scores = multi_ce.predict(pairs, show_progress_bar=False)
        t3 = time.perf_counter()
        multi_lat = dense_lat + (t3 - t2) * 1000

        m_order = sorted(range(len(m_scores)), key=lambda i: m_scores[i], reverse=True)
        m_pids = [top_pids[i] for i in m_order]

        m_rr5 = 0.0
        for r, pid in enumerate(m_pids[:5], start=1):
            if pid in gold_ids:
                m_rr5 = 1.0 / r
                break
        m_rr10 = 0.0
        for r, pid in enumerate(m_pids[:10], start=1):
            if pid in gold_ids:
                m_rr10 = 1.0 / r
                break
        m_rr20 = 0.0
        for r, pid in enumerate(m_pids[:20], start=1):
            if pid in gold_ids:
                m_rr20 = 1.0 / r
                break

        multi_ce_results.append({
            "query_id": q_id,
            "query": q_text,
            "hit_at_1": any(pid in gold_ids for pid in m_pids[:1]),
            "hit_at_5": any(pid in gold_ids for pid in m_pids[:5]),
            "hit_at_10": any(pid in gold_ids for pid in m_pids[:10]),
            "hit_at_20": any(pid in gold_ids for pid in m_pids[:20]),
            "reciprocal_rank_5": m_rr5,
            "reciprocal_rank_10": m_rr10,
            "reciprocal_rank_20": m_rr20,
            "latency_ms": multi_lat,
        })

        # Stage 2B: English Cross-Encoder Reranking (Ablation)
        t4 = time.perf_counter()
        e_scores = eng_ce.predict(pairs, show_progress_bar=False)
        t5 = time.perf_counter()
        eng_lat = dense_lat + (t5 - t4) * 1000

        e_order = sorted(range(len(e_scores)), key=lambda i: e_scores[i], reverse=True)
        e_pids = [top_pids[i] for i in e_order]

        e_rr5 = 0.0
        for r, pid in enumerate(e_pids[:5], start=1):
            if pid in gold_ids:
                e_rr5 = 1.0 / r
                break
        e_rr10 = 0.0
        for r, pid in enumerate(e_pids[:10], start=1):
            if pid in gold_ids:
                e_rr10 = 1.0 / r
                break
        e_rr20 = 0.0
        for r, pid in enumerate(e_pids[:20], start=1):
            if pid in gold_ids:
                e_rr20 = 1.0 / r
                break

        eng_ce_results.append({
            "query_id": q_id,
            "query": q_text,
            "hit_at_1": any(pid in gold_ids for pid in e_pids[:1]),
            "hit_at_5": any(pid in gold_ids for pid in e_pids[:5]),
            "hit_at_10": any(pid in gold_ids for pid in e_pids[:10]),
            "hit_at_20": any(pid in gold_ids for pid in e_pids[:20]),
            "reciprocal_rank_5": e_rr5,
            "reciprocal_rank_10": e_rr10,
            "reciprocal_rank_20": e_rr20,
            "latency_ms": eng_lat,
        })

    dense_metrics = compute_metrics(dense_results)
    multi_metrics = compute_metrics(multi_ce_results)
    eng_metrics = compute_metrics(eng_ce_results)

    print("\n" + "=" * 70)
    print("EVALUATION RESULTS SUMMARY")
    print("=" * 70)
    print(f"{'System':<38} | {'R@1':<7} | {'R@5':<7} | {'R@10':<7} | {'R@20':<7} | {'MRR@10':<7} | {'Latency':<8}")
    print("-" * 92)
    print(f"{'Dense Exp D (Top-20)':<38} | {dense_metrics['recall_at_1']*100:>5.2f}% | {dense_metrics['recall_at_5']*100:>5.2f}% | {dense_metrics['recall_at_10']*100:>5.2f}% | {dense_metrics['recall_at_20']*100:>5.2f}% | {dense_metrics['mrr_at_10']:>7.4f} | {dense_metrics['median_latency_ms']:>6.1f} ms")
    print(f"{'Exp D + English CE (Ablation)':<38} | {eng_metrics['recall_at_1']*100:>5.2f}% | {eng_metrics['recall_at_5']*100:>5.2f}% | {eng_metrics['recall_at_10']*100:>5.2f}% | {eng_metrics['recall_at_20']*100:>5.2f}% | {eng_metrics['mrr_at_10']:>7.4f} | {eng_metrics['median_latency_ms']:>6.1f} ms")
    print(f"{'Exp E: Exp D + Multilingual CE':<38} | {multi_metrics['recall_at_1']*100:>5.2f}% | {multi_metrics['recall_at_5']*100:>5.2f}% | {multi_metrics['recall_at_10']*100:>5.2f}% | {multi_metrics['recall_at_20']*100:>5.2f}% | {multi_metrics['mrr_at_10']:>7.4f} | {multi_metrics['median_latency_ms']:>6.1f} ms")
    print("=" * 70)

    # Save summary
    summary_data = {
        "experiment_id": "experiment_e",
        "description": "Two-stage dense retrieval + cross-encoder reranking on 90 frozen Tulu queries",
        "dense_model": "main/models/tulu_minilm_d/final",
        "multilingual_cross_encoder": args.multilingual_ce,
        "english_cross_encoder": args.english_ce,
        "candidate_pool_k": args.candidate_k,
        "corpus_size": len(corpus),
        "metrics": {
            "dense_exp_d": dense_metrics,
            "experiment_e_multilingual_ce": multi_metrics,
            "english_ce_ablation": eng_metrics,
        },
    }

    summary_file = RESULTS_DIR / "experiment_e_summary.json"
    with summary_file.open("w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)
    print(f"\nSaved Experiment E summary to: {summary_file}")

    results_file = RESULTS_DIR / "experiment_e_results.json"
    with results_file.open("w", encoding="utf-8") as f:
        json.dump({
            "dense_results": dense_results,
            "multilingual_ce_results": multi_ce_results,
            "english_ce_results": eng_ce_results,
        }, f, indent=2)
    print(f"Saved Experiment E query-level results to: {results_file}")


if __name__ == "__main__":
    main()
