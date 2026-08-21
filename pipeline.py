"""
pipeline.py
Main entry point for the LLM MLOps Pipeline.
Runs the full pipeline: data → train → evaluate → log.
Run with: python pipeline.py
"""

import os
import json
import argparse
from datetime import datetime

from data.data_pipeline import DataConfig, build_dataset, print_dataset_stats
from training.trainer import TrainingConfig, train


def run_pipeline(
    model_name:    str   = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    num_epochs:    int   = 3,
    batch_size:    int   = 4,
    learning_rate: float = 2e-4,
    lora_r:        int   = 8,
    train_size:    int   = 5000,
    dry_run:       bool  = False,
) -> dict:
    """
    Runs the full MLOps pipeline end to end.

    Args:
        model_name:    HuggingFace model ID.
        num_epochs:    Number of training epochs.
        batch_size:    Per-device batch size.
        learning_rate: AdamW learning rate.
        lora_r:        LoRA rank (higher = more trainable params).
        train_size:    Number of training examples to use.
        dry_run:       If True, uses tiny dataset for smoke testing.

    Returns:
        dict with all training and evaluation metrics.
    """
    print("\n" + "=" * 65)
    print("  LLM MLOps PIPELINE — START")
    print(f"  Model: {model_name}")
    print(f"  Time:  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 65)

    os.makedirs("outputs", exist_ok=True)

    # ── Step 1: Data pipeline ─────────────────────────────────────────────────
    print("\n[Step 1/3] Building dataset...")

    data_config = DataConfig(
        model_name  = model_name,
        train_size  = 100 if dry_run else train_size,
        val_size    = 20  if dry_run else 500,
        test_size   = 20  if dry_run else 500,
    )

    dataset_dict = build_dataset(data_config, tokenizer=None)
    print_dataset_stats(dataset_dict, data_config)

    # ── Step 2: Training ──────────────────────────────────────────────────────
    print("\n[Step 2/3] Fine-tuning with LoRA...")

    train_config = TrainingConfig(
        model_name     = model_name,
        num_epochs     = 1 if dry_run else num_epochs,
        batch_size     = batch_size,
        learning_rate  = learning_rate,
        lora_r         = lora_r,
        run_name       = f"lora-r{lora_r}-ep{num_epochs}-{datetime.now().strftime('%H%M%S')}",
    )

    results = train(dataset_dict, train_config)

    # ── Step 3: Save pipeline results ─────────────────────────────────────────
    print("\n[Step 3/3] Saving pipeline results...")

    summary = {
        "pipeline_run":   datetime.now().isoformat(),
        "model_name":     model_name,
        "dry_run":        dry_run,
        "data_config": {
            "train_size": len(dataset_dict["train"]),
            "val_size":   len(dataset_dict["validation"]),
            "test_size":  len(dataset_dict["test"]),
        },
        "train_config": {
            "num_epochs":    train_config.num_epochs,
            "batch_size":    train_config.batch_size,
            "learning_rate": train_config.learning_rate,
            "lora_r":        train_config.lora_r,
        },
        "results": {
            "mlflow_run_id": results["run_id"],
            "model_path":    results["model_path"],
            "train_loss":    results["train_loss"],
            "eval_loss":     results["eval_loss"],
        }
    }

    summary_path = "outputs/pipeline_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*65}")
    print("  PIPELINE COMPLETE")
    print(f"  Train loss   : {results['train_loss']:.4f}")
    print(f"  Eval loss    : {results['eval_loss']:.4f}")
    print(f"  MLflow run   : {results['run_id']}")
    print(f"  Summary      : {summary_path}")
    print(f"  View MLflow  : mlflow ui --backend-store-uri outputs/mlflow")
    print(f"{'='*65}\n")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM MLOps Pipeline")
    parser.add_argument("--model",    default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--epochs",   type=int,   default=3)
    parser.add_argument("--batch",    type=int,   default=4)
    parser.add_argument("--lr",       type=float, default=2e-4)
    parser.add_argument("--lora-r",   type=int,   default=8)
    parser.add_argument("--train-size", type=int, default=5000)
    parser.add_argument("--dry-run",  action="store_true",
                        help="Run with tiny dataset for smoke testing")
    args = parser.parse_args()

    run_pipeline(
        model_name    = args.model,
        num_epochs    = args.epochs,
        batch_size    = args.batch,
        learning_rate = args.lr,
        lora_r        = args.lora_r,
        train_size    = args.train_size,
        dry_run       = args.dry_run,
    )