"""
Experiment D — Contrastive Fine-Tuning of paraphrase-multilingual-MiniLM-L12-v2

Base Model: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
Loss:       MultipleNegativesRankingLoss (in-batch negatives)
Dataset:    experiments/data/tulu_retrieval_train.jsonl (687 pairs)
Config:
    - batch_size: 32
    - epochs: 3
    - learning_rate: 2e-5
    - warmup_ratio: 0.1
    - seed: 42

Checkpoints saved to:
    experiments/models/tulu_minilm_d/checkpoint-epoch-1
    experiments/models/tulu_minilm_d/checkpoint-epoch-2
    experiments/models/tulu_minilm_d/checkpoint-epoch-3
    experiments/models/tulu_minilm_d/final
"""

import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
    losses
)


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42
BASE_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
BATCH_SIZE = 32
EPOCHS = 3
LEARNING_RATE = 2e-5
WARMUP_RATIO = 0.1
MAX_SEQ_LENGTH = 256

EXPERIMENTS_DIR = Path(__file__).resolve().parent
MAIN_DIR = Path(__file__).resolve().parents[2]
TRAIN_FILE = MAIN_DIR / "experiments" / "data" / "tulu_retrieval_train.jsonl"
OUTPUT_MODEL_DIR = MAIN_DIR / "models" / "tulu_minilm_d"
TRAIN_LOG_FILE = MAIN_DIR / "experiments" / "data" / "experiment_d_training_log.json"


def load_dataset():
    pairs = []
    with TRAIN_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            pairs.append(json.loads(line))

    dataset = Dataset.from_dict({
        "anchor": [p["query"] for p in pairs],
        "positive": [p["positive_passage"] for p in pairs],
    })
    return dataset, len(pairs)


def main():
    print("=" * 65)
    print("EXPERIMENT D — CONTRASTIVE FINE-TUNING")
    print("=" * 65)
    print(f"Base Model    : {BASE_MODEL_NAME}")
    print(f"Training Data : {TRAIN_FILE}")
    print(f"Epochs        : {EPOCHS}")
    print(f"Batch Size    : {BATCH_SIZE}")
    print(f"Learning Rate : {LEARNING_RATE}")
    print(f"Warmup Ratio  : {WARMUP_RATIO}")
    print(f"Random Seed   : {SEED}")
    print("=" * 65)
    print()

    # Load dataset
    train_dataset, n_pairs = load_dataset()
    print(f"Loaded {n_pairs} training pairs from {TRAIN_FILE.name}")
    print()

    # Load base model
    print(f"Loading base model: {BASE_MODEL_NAME} ...")
    model = SentenceTransformer(BASE_MODEL_NAME)
    model.max_seq_length = MAX_SEQ_LENGTH

    # Loss function: MultipleNegativesRankingLoss
    loss = losses.MultipleNegativesRankingLoss(model)

    # Set up Trainer Arguments
    OUTPUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    temp_checkpoint_dir = OUTPUT_MODEL_DIR / "raw_checkpoints"
    temp_checkpoint_dir.mkdir(parents=True, exist_ok=True)

    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(temp_checkpoint_dir),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        seed=SEED,
        save_strategy="epoch",
        logging_steps=5,
        save_total_limit=4,
        report_to="none",
        use_cpu=True,
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        loss=loss,
    )

    print("Starting training ...")
    t0 = time.perf_counter()
    train_output = trainer.train()
    train_duration = time.perf_counter() - t0

    print()
    print(f"Training completed in {train_duration:.1f} seconds.")
    print()

    # Save final model
    final_path = OUTPUT_MODEL_DIR / "final"
    final_path.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_path))
    print(f"Final Model Saved to: {final_path}")

    # Organize epoch checkpoints
    ckpt_dirs = sorted(
        [d for d in temp_checkpoint_dir.iterdir() if d.is_dir() and "checkpoint" in d.name],
        key=lambda x: int(x.name.split("-")[1]) if len(x.name.split("-")) > 1 and x.name.split("-")[1].isdigit() else str(x)
    )
    for idx, d in enumerate(ckpt_dirs, start=1):
        target_ckpt = OUTPUT_MODEL_DIR / f"checkpoint-epoch-{idx}"
        if target_ckpt.exists():
            shutil.rmtree(target_ckpt)
        shutil.copytree(d, target_ckpt)
        print(f"Saved Checkpoint Epoch {idx} to: {target_ckpt}")

    # Clean up raw_checkpoints dir
    if temp_checkpoint_dir.exists():
        shutil.rmtree(temp_checkpoint_dir)

    training_log = {
        "base_model": BASE_MODEL_NAME,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "warmup_ratio": WARMUP_RATIO,
        "total_pairs": n_pairs,
        "training_duration_seconds": train_duration,
        "train_loss": train_output.training_loss,
        "final_model_path": str(final_path),
        "checkpoints": [str(OUTPUT_MODEL_DIR / f"checkpoint-epoch-{i}") for i in range(1, EPOCHS + 1)]
    }

    with TRAIN_LOG_FILE.open("w", encoding="utf-8") as f:
        json.dump(training_log, f, ensure_ascii=False, indent=2)

    print()
    print("=" * 65)
    print("ALL MODEL ARTIFACTS AND CHECKPOINTS SAVED")
    print(f"Training Log: {TRAIN_LOG_FILE}")
    print("=" * 65)


if __name__ == "__main__":
    main()
