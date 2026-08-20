"""
Experiment D — Evaluation & Diagnostic Suite for Tulu-Adapted Retrieval Encoder

Pipeline:
1. Pre-Fine-Tuning Baseline Evaluation (Base paraphrase-multilingual-MiniLM-L12-v2)
2. Per-Epoch Diagnostic Evaluation (Checkpoints epoch 1, 2, 3)
3. Primary Experiment D Evaluation (Final trained model)
4. FAISS Index export to experiments/indexes/experiment_d/
5. Full Cross-Experiment Comparison (A vs B vs D)
6. Final Report Generation (JSON and CSV)
"""

import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


EXPERIMENTS_DIR = Path(__file__).resolve().parent
MAIN_DIR = Path(__file__).resolve().parents[2]

CORPUS_FILE = MAIN_DIR / "data" / "processed" / "all_passages.jsonl"
EVAL_FILE = MAIN_DIR / "evaluation" / "eval_questions_tulu.json"

EXP_A_SUMMARY = MAIN_DIR / "results" / "experiment_a_summary.json"
EXP_B_SUMMARY = MAIN_DIR / "results" / "experiment_b_summary.json"

MODEL_BASE_DIR = MAIN_DIR / "models" / "tulu_minilm_d"
FINAL_MODEL_PATH = MODEL_BASE_DIR / "final"

INDEX_DIR = MAIN_DIR / "indexes" / "experiment_d"
FAISS_INDEX_FILE = INDEX_DIR / "faiss_index.bin"
PASSAGE_IDS_FILE = INDEX_DIR / "passage_ids.json"

DATA_DIR = MAIN_DIR / "experiments" / "data"

RESULTS_DIR = MAIN_DIR / "results"
EXP_D_BASELINE_FILE = RESULTS_DIR / "experiment_d_pre_ft_baseline.json"
EXP_D_SUMMARY_FILE = RESULTS_DIR / "experiment_d_summary.json"
EXP_D_RESULTS_FILE = RESULTS_DIR / "experiment_d_results.json"
EXP_D_CSV_REPORT = RESULTS_DIR / "experiment_d_comparison.csv"
EXP_D_JSON_REPORT = DATA_DIR / "experiment_d_results.json"

NORMALIZE = True
BATCH_SIZE = 64


def load_passages():
    passages = []
    with CORPUS_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            passages.append({"id": str(rec["id"]), "text": rec["text"]})
    return passages


def load_questions():
    with EVAL_FILE.open("r", encoding="utf-8") as f:
        questions = json.load(f)
    return [q for q in questions if str(q.get("language", "")).lower() in ("tulu", "tcy")]


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype("float32"))
    return index


def recall_at_k(retrieved_ids, relevant_ids, k: int) -> int:
    return int(any(pid in relevant_ids for pid in retrieved_ids[:k]))


def reciprocal_rank_at_k(retrieved_ids, relevant_ids, k: int) -> float:
    for rank, pid in enumerate(retrieved_ids[:k], start=1):
        if pid in relevant_ids:
            return 1.0 / rank
    return 0.0


def evaluate_model_pipeline(model, passages, questions, model_label="Model"):
    """Evaluates a given model instance over the full corpus and evaluation queries."""
    passage_ids = [p["id"] for p in passages]
    passage_texts = [p["text"] for p in passages]

    # Encode corpus
    t0_enc = time.perf_counter()
    corpus_embeddings = model.encode(
        passage_texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=NORMALIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype("float32")
    corpus_enc_time = time.perf_counter() - t0_enc

    # Build Index
    index = build_faiss_index(corpus_embeddings)

    r1_list, r5_list, r10_list, r20_list = [], [], [], []
    rr5_list, rr10_list, rr20_list = [], [], []
    latencies_ms = []
    query_details = []

    for item in questions:
        relevant_ids = set(str(x) for x in item["relevant_passage_ids"])
        q_text = item["question"]

        t0_q = time.perf_counter()
        q_vec = model.encode(
            [q_text], normalize_embeddings=NORMALIZE, convert_to_numpy=True
        ).astype("float32")
        scores, indices = index.search(q_vec, 20)
        q_lat_ms = (time.perf_counter() - t0_q) * 1000

        retrieved_ids = [passage_ids[int(idx)] for idx in indices[0] if idx >= 0]

        r1 = recall_at_k(retrieved_ids, relevant_ids, 1)
        r5 = recall_at_k(retrieved_ids, relevant_ids, 5)
        r10 = recall_at_k(retrieved_ids, relevant_ids, 10)
        r20 = recall_at_k(retrieved_ids, relevant_ids, 20)

        rr5 = reciprocal_rank_at_k(retrieved_ids, relevant_ids, 5)
        rr10 = reciprocal_rank_at_k(retrieved_ids, relevant_ids, 10)
        rr20 = reciprocal_rank_at_k(retrieved_ids, relevant_ids, 20)

        r1_list.append(r1)
        r5_list.append(r5)
        r10_list.append(r10)
        r20_list.append(r20)

        rr5_list.append(rr5)
        rr10_list.append(rr10)
        rr20_list.append(rr20)
        latencies_ms.append(q_lat_ms)

        query_details.append({
            "question_id": item["question_id"],
            "question": q_text,
            "relevant_passage_ids": list(relevant_ids),
            "top_20_retrieved": retrieved_ids,
            "recall_at_1": r1,
            "recall_at_5": r5,
            "recall_at_10": r10,
            "recall_at_20": r20,
            "rr_at_5": rr5,
            "rr_at_10": rr10,
            "rr_at_20": rr20,
            "latency_ms": q_lat_ms
        })

    n = len(questions)
    metrics = {
        "model_label": model_label,
        "num_queries": n,
        "corpus_size": len(passages),
        "recall_at_1": sum(r1_list) / n,
        "recall_at_5": sum(r5_list) / n,
        "recall_at_10": sum(r10_list) / n,
        "recall_at_20": sum(r20_list) / n,
        "mrr_at_5": sum(rr5_list) / n,
        "mrr_at_10": sum(rr10_list) / n,
        "mrr_at_20": sum(rr20_list) / n,
        "median_latency_ms": float(np.median(latencies_ms)),
        "p95_latency_ms": float(np.percentile(latencies_ms, 95)),
        "corpus_encoding_time_sec": corpus_enc_time,
        "hits_at_1": sum(r1_list),
        "hits_at_5": sum(r5_list),
        "hits_at_10": sum(r10_list),
        "hits_at_20": sum(r20_list),
    }
    return metrics, query_details, index, corpus_embeddings


def main():
    print("=" * 70)
    print("EXPERIMENT D — COMPREHENSIVE RETRIEVAL EVALUATION & COMPARISON")
    print("=" * 70)
    print()

    passages = load_passages()
    questions = load_questions()
    print(f"Corpus Passages Loaded : {len(passages)}")
    print(f"Held-out Queries Loaded: {len(questions)}")
    print()

    # 1. Base Model (Pre-Fine-Tuning Baseline)
    base_model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    print(f"1. Evaluating Pre-Fine-Tuning Baseline ({base_model_name}) ...")
    base_model = SentenceTransformer(base_model_name)
    base_metrics, base_query_details, _, _ = evaluate_model_pipeline(
        base_model, passages, questions, model_label="Base paraphrase-multilingual-MiniLM-L12-v2 (Pre-fine-tuning)"
    )
    print(f"   → Recall@1={base_metrics['recall_at_1']*100:.2f}% | Recall@5={base_metrics['recall_at_5']*100:.2f}% | Recall@10={base_metrics['recall_at_10']*100:.2f}% | Recall@20={base_metrics['recall_at_20']*100:.2f}% | MRR@10={base_metrics['mrr_at_10']:.4f}")
    print()

    # 2. Checkpoint Diagnostic Evaluations
    diagnostic_epochs = {}
    for epoch in [1, 2, 3]:
        ckpt_dir = MODEL_BASE_DIR / f"checkpoint-epoch-{epoch}"
        if not ckpt_dir.exists():
            ckpt_dir = MODEL_BASE_DIR / "checkpoints" / f"checkpoint-epoch-{epoch}"
        if ckpt_dir.exists():
            print(f"2.{epoch} Evaluating Epoch {epoch} Checkpoint ({ckpt_dir.name}) ...")
            ckpt_model = SentenceTransformer(str(ckpt_dir))
            ckpt_metrics, _, _, _ = evaluate_model_pipeline(
                ckpt_model, passages, questions, model_label=f"Experiment D (Epoch {epoch} Checkpoint)"
            )
            print(f"      → Recall@1={ckpt_metrics['recall_at_1']*100:.2f}% | Recall@5={ckpt_metrics['recall_at_5']*100:.2f}% | Recall@10={ckpt_metrics['recall_at_10']*100:.2f}% | Recall@20={ckpt_metrics['recall_at_20']*100:.2f}% | MRR@10={ckpt_metrics['mrr_at_10']:.4f}")
            diagnostic_epochs[f"epoch_{epoch}"] = ckpt_metrics
            print()

    # 3. Final Experiment D Model
    print(f"3. Evaluating Final Experiment D Model ({FINAL_MODEL_PATH}) ...")
    final_model = SentenceTransformer(str(FINAL_MODEL_PATH))
    final_metrics, query_details, final_faiss_index, final_corpus_emb = evaluate_model_pipeline(
        final_model, passages, questions, model_label="Experiment D (Tulu-Adapted MiniLM - Final 3 Epochs)"
    )
    print(f"   → Recall@1={final_metrics['recall_at_1']*100:.2f}% | Recall@5={final_metrics['recall_at_5']*100:.2f}% | Recall@10={final_metrics['recall_at_10']*100:.2f}% | Recall@20={final_metrics['recall_at_20']*100:.2f}% | MRR@10={final_metrics['mrr_at_10']:.4f}")
    print()

    # 4. Save FAISS Index & Passage IDs
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(final_faiss_index, str(FAISS_INDEX_FILE))
    with PASSAGE_IDS_FILE.open("w", encoding="utf-8") as f:
        json.dump([p["id"] for p in passages], f, ensure_ascii=False, indent=2)
    print(f"FAISS Index Saved : {FAISS_INDEX_FILE}")
    print(f"Passage IDs Saved : {PASSAGE_IDS_FILE}")
    print()

    # 5. Load Experiment A & B for comparison
    exp_a_data = {}
    if EXP_A_SUMMARY.exists():
        with EXP_A_SUMMARY.open("r", encoding="utf-8") as f:
            exp_a_data = json.load(f)

    exp_b_data = {}
    if EXP_B_SUMMARY.exists():
        with EXP_B_SUMMARY.open("r", encoding="utf-8") as f:
            exp_b_data = json.load(f)

    # 6. Build Comprehensive Report
    full_report = {
        "experiment": "D",
        "title": "Tulu-Adapted Contrastive Fine-Tuning Retrieval Evaluation",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "base_model": base_model_name,
        "fine_tuned_model_path": str(FINAL_MODEL_PATH),
        "faiss_index_path": str(FAISS_INDEX_FILE),
        "training_configuration": {
            "training_dataset": "experiments/data/tulu_retrieval_train.jsonl",
            "num_training_pairs": 687,
            "unique_safe_passages": 548,
            "unique_source_documents": 548,
            "epochs": 3,
            "batch_size": 32,
            "learning_rate": 2e-5,
            "warmup_ratio": 0.1,
            "random_seed": 42,
            "loss_function": "MultipleNegativesRankingLoss"
        },
        "evaluation_dataset": {
            "file": "evaluation/eval_questions_tulu.json",
            "num_queries": len(questions),
            "corpus_size": len(passages),
            "status": "Frozen Held-Out Test Set (Zero Leakage)"
        },
        "metrics_summary": {
            "experiment_d_final": final_metrics,
            "pre_fine_tuning_baseline": base_metrics,
            "diagnostic_per_epoch": diagnostic_epochs
        },
        "cross_experiment_comparison": {
            "Experiment A (all-MiniLM-L6-v2)": {
                "Recall@5": f"{exp_a_data.get('metrics', {}).get('recall_at_5', 0)*100:.2f}%",
                "Recall@20": f"{exp_a_data.get('metrics', {}).get('recall_at_20', 0)*100:.2f}%",
                "MRR@5": f"{exp_a_data.get('metrics', {}).get('mrr_at_5', 0):.4f}",
                "MRR@20": f"{exp_a_data.get('metrics', {}).get('mrr_at_20', 0):.4f}",
            },
            "Experiment B (paraphrase-multilingual-MiniLM-L12-v2)": {
                "Recall@5": f"{exp_b_data.get('metrics', {}).get('recall_at_5', 0)*100:.2f}%",
                "Recall@20": f"{exp_b_data.get('metrics', {}).get('recall_at_20', 0)*100:.2f}%",
                "MRR@5": f"{exp_b_data.get('metrics', {}).get('mrr_at_5', 0):.4f}",
                "MRR@20": f"{exp_b_data.get('metrics', {}).get('mrr_at_20', 0):.4f}",
            },
            "Experiment D (Tulu-Adapted Multilingual MiniLM)": {
                "Recall@1": f"{final_metrics['recall_at_1']*100:.2f}%",
                "Recall@5": f"{final_metrics['recall_at_5']*100:.2f}%",
                "Recall@10": f"{final_metrics['recall_at_10']*100:.2f}%",
                "Recall@20": f"{final_metrics['recall_at_20']*100:.2f}%",
                "MRR@5": f"{final_metrics['mrr_at_5']:.4f}",
                "MRR@10": f"{final_metrics['mrr_at_10']:.4f}",
                "MRR@20": f"{final_metrics['mrr_at_20']:.4f}",
            }
        }
    }

    # Save JSON Report
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with EXP_D_JSON_REPORT.open("w", encoding="utf-8") as f:
        json.dump(full_report, f, ensure_ascii=False, indent=2)

    # Save CSV Report
    with EXP_D_CSV_REPORT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Model / Experiment", "Recall@1", "Recall@5", "Recall@10", "Recall@20", "MRR@5", "MRR@10", "MRR@20", "Median Latency (ms)"])
        writer.writerow([
            "Experiment A (all-MiniLM-L6-v2)",
            "-",
            f"{exp_a_data.get('metrics', {}).get('recall_at_5', 0)*100:.2f}%",
            "-",
            f"{exp_a_data.get('metrics', {}).get('recall_at_20', 0)*100:.2f}%",
            f"{exp_a_data.get('metrics', {}).get('mrr_at_5', 0):.4f}",
            "-",
            f"{exp_a_data.get('metrics', {}).get('mrr_at_20', 0):.4f}",
            f"{exp_a_data.get('latency', {}).get('median_ms', 0):.2f}"
        ])
        writer.writerow([
            "Experiment B (paraphrase-multilingual-MiniLM-L12-v2)",
            "-",
            f"{exp_b_data.get('metrics', {}).get('recall_at_5', 0)*100:.2f}%",
            "-",
            f"{exp_b_data.get('metrics', {}).get('recall_at_20', 0)*100:.2f}%",
            f"{exp_b_data.get('metrics', {}).get('mrr_at_5', 0):.4f}",
            "-",
            f"{exp_b_data.get('metrics', {}).get('mrr_at_20', 0):.4f}",
            f"{exp_b_data.get('latency', {}).get('median_ms', 0):.2f}"
        ])
        writer.writerow([
            "Pre-fine-tuning MiniLM Baseline",
            f"{base_metrics['recall_at_1']*100:.2f}%",
            f"{base_metrics['recall_at_5']*100:.2f}%",
            f"{base_metrics['recall_at_10']*100:.2f}%",
            f"{base_metrics['recall_at_20']*100:.2f}%",
            f"{base_metrics['mrr_at_5']:.4f}",
            f"{base_metrics['mrr_at_10']:.4f}",
            f"{base_metrics['mrr_at_20']:.4f}",
            f"{base_metrics['median_latency_ms']:.2f}"
        ])
        for ep, ep_m in diagnostic_epochs.items():
            writer.writerow([
                f"Experiment D ({ep})",
                f"{ep_m['recall_at_1']*100:.2f}%",
                f"{ep_m['recall_at_5']*100:.2f}%",
                f"{ep_m['recall_at_10']*100:.2f}%",
                f"{ep_m['recall_at_20']*100:.2f}%",
                f"{ep_m['mrr_at_5']:.4f}",
                f"{ep_m['mrr_at_10']:.4f}",
                f"{ep_m['mrr_at_20']:.4f}",
                f"{ep_m['median_latency_ms']:.2f}"
            ])
        writer.writerow([
            "Experiment D (Final 3 Epochs)",
            f"{final_metrics['recall_at_1']*100:.2f}%",
            f"{final_metrics['recall_at_5']*100:.2f}%",
            f"{final_metrics['recall_at_10']*100:.2f}%",
            f"{final_metrics['recall_at_20']*100:.2f}%",
            f"{final_metrics['mrr_at_5']:.4f}",
            f"{final_metrics['mrr_at_10']:.4f}",
            f"{final_metrics['mrr_at_20']:.4f}",
            f"{final_metrics['median_latency_ms']:.2f}"
        ])

    # Save summary and results for experiment tracker
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with EXP_D_BASELINE_FILE.open("w", encoding="utf-8") as f:
        json.dump({
            "experiment": "D_pre_finetuning_baseline",
            "model": base_model_name,
            "dataset": "eval_questions_tulu.json",
            "num_queries": len(questions),
            "corpus_size": len(passages),
            "metrics": base_metrics,
            "query_results": base_query_details
        }, f, ensure_ascii=False, indent=2)

    with EXP_D_SUMMARY_FILE.open("w", encoding="utf-8") as f:
        json.dump(full_report, f, ensure_ascii=False, indent=2)

    with EXP_D_RESULTS_FILE.open("w", encoding="utf-8") as f:
        json.dump(query_details, f, ensure_ascii=False, indent=2)

    print("=" * 70)
    print("FINAL SUMMARY REPORT")
    print("=" * 70)
    print(f"Baseline Report Saved: {EXP_D_BASELINE_FILE}")
    print(f"JSON Report Saved    : {EXP_D_JSON_REPORT}")
    print(f"CSV Report Saved     : {EXP_D_CSV_REPORT}")
    print(f"Results Summary Saved: {EXP_D_SUMMARY_FILE}")
    print(f"Query Logs Saved     : {EXP_D_RESULTS_FILE}")
    print("=" * 70)


if __name__ == "__main__":
    main()
