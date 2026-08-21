"""
evaluator.py
Evaluation module for the fine-tuned LLaMA 3.2 toxic content classifier.
Computes accuracy, F1, precision, recall, confusion matrix.
Logs all metrics to MLflow for experiment comparison.
"""

import os
import json
import numpy as np
import mlflow
from datetime import datetime
from dataclasses import dataclass
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch


# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class EvalConfig:
    model_path:        str   = "outputs/checkpoints/final_model"
    base_model_name:   str   = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    max_new_tokens:    int   = 5
    batch_size:        int   = 8
    mlflow_experiment: str   = "llama-toxic-classification"
    output_dir:        str   = "outputs/evaluation"


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class EvalResult:
    accuracy:          float
    f1_macro:          float
    f1_weighted:       float
    precision:         float
    recall:            float
    roc_auc:           float
    confusion_matrix:  list
    classification_rep: str
    total_samples:     int
    correct:           int
    toxic_detected:    int
    false_positives:   int
    false_negatives:   int

    def to_dict(self) -> dict:
        return {
            "accuracy":          round(self.accuracy, 4),
            "f1_macro":          round(self.f1_macro, 4),
            "f1_weighted":       round(self.f1_weighted, 4),
            "precision":         round(self.precision, 4),
            "recall":            round(self.recall, 4),
            "roc_auc":           round(self.roc_auc, 4),
            "confusion_matrix":  self.confusion_matrix,
            "total_samples":     self.total_samples,
            "correct":           self.correct,
            "toxic_detected":    self.toxic_detected,
            "false_positives":   self.false_positives,
            "false_negatives":   self.false_negatives,
        }

    def print_summary(self):
        print("\n" + "=" * 55)
        print("  EVALUATION RESULTS")
        print("=" * 55)
        print(f"  Accuracy          : {self.accuracy:.4f} ({self.accuracy*100:.1f}%)")
        print(f"  F1 (macro)        : {self.f1_macro:.4f}")
        print(f"  F1 (weighted)     : {self.f1_weighted:.4f}")
        print(f"  Precision         : {self.precision:.4f}")
        print(f"  Recall            : {self.recall:.4f}")
        print(f"  ROC-AUC           : {self.roc_auc:.4f}")
        print(f"\n  Total samples     : {self.total_samples}")
        print(f"  Correct           : {self.correct}")
        print(f"  False positives   : {self.false_positives}")
        print(f"  False negatives   : {self.false_negatives}")
        print(f"\n  Confusion matrix:")
        print(f"    TN={self.confusion_matrix[0][0]}  FP={self.confusion_matrix[0][1]}")
        print(f"    FN={self.confusion_matrix[1][0]}  TP={self.confusion_matrix[1][1]}")
        print("=" * 55)


# ── Inference ─────────────────────────────────────────────────────────────────

def load_finetuned_model(config: EvalConfig):
    """Loads the fine-tuned LoRA model for inference."""
    print(f"Loading fine-tuned model from: {config.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(config.model_path)
    base_model = AutoModelForCausalLM.from_pretrained(
        config.base_model_name,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, config.model_path)
    model.eval()
    return model, tokenizer


def predict_single(
    text:      str,
    model,
    tokenizer,
    config:    EvalConfig,
    prompt_fn = None,
) -> tuple[int, float]:
    """
    Generates a prediction for a single text.
    Returns (predicted_label, confidence).
    """
    from data.data_pipeline import PROMPT_TEMPLATE
    prompt = PROMPT_TEMPLATE.format(comment=text)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=256,
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=config.max_new_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    ).strip().lower()

    if "toxic" in generated:
        return 1, 0.9
    elif "safe" in generated:
        return 0, 0.9
    else:
        return 0, 0.5   # default safe if unclear


def predict_batch(
    texts:     list[str],
    labels:    list[int],
    model,
    tokenizer,
    config:    EvalConfig,
) -> tuple[list[int], list[float]]:
    """Runs prediction on a list of texts."""
    preds       = []
    confidences = []

    for i, text in enumerate(texts):
        if i % 10 == 0:
            print(f"  Evaluating {i}/{len(texts)}...")
        pred, conf = predict_single(text, model, tokenizer, config)
        preds.append(pred)
        confidences.append(conf)

    return preds, confidences


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(
    true_labels: list[int],
    pred_labels: list[int],
    confidences: list[float] = None,
) -> EvalResult:
    """Computes all evaluation metrics from predictions."""
    y_true = np.array(true_labels)
    y_pred = np.array(pred_labels)

    cm = confusion_matrix(y_true, y_pred).tolist()
    tn, fp, fn, tp = (
        cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    ) if len(cm) == 2 else (0, 0, 0, 0)

    try:
        scores = confidences if confidences else [0.5] * len(y_pred)
        roc = roc_auc_score(y_true, scores)
    except Exception:
        roc = 0.0

    return EvalResult(
        accuracy          = accuracy_score(y_true, y_pred),
        f1_macro          = f1_score(y_true, y_pred, average="macro", zero_division=0),
        f1_weighted       = f1_score(y_true, y_pred, average="weighted", zero_division=0),
        precision         = precision_score(y_true, y_pred, zero_division=0),
        recall            = recall_score(y_true, y_pred, zero_division=0),
        roc_auc           = roc,
        confusion_matrix  = cm,
        classification_rep = classification_report(y_true, y_pred, zero_division=0),
        total_samples     = len(y_true),
        correct           = int((y_true == y_pred).sum()),
        toxic_detected    = int(tp),
        false_positives   = int(fp),
        false_negatives   = int(fn),
    )


# ── MLflow logging ────────────────────────────────────────────────────────────

def log_eval_to_mlflow(
    result:     EvalResult,
    run_id:     str = None,
    config:     EvalConfig = None,
):
    """Logs evaluation metrics to an existing or new MLflow run."""
    if config is None:
        config = EvalConfig()

    os.makedirs("outputs/mlflow", exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///outputs/mlflow/mlflow.db")
    mlflow.set_experiment(config.mlflow_experiment)

    ctx = mlflow.start_run(run_id=run_id) if run_id else mlflow.start_run(
        run_name=f"eval-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    )

    with ctx:
        mlflow.log_metrics({
            "eval_accuracy":      result.accuracy,
            "eval_f1_macro":      result.f1_macro,
            "eval_f1_weighted":   result.f1_weighted,
            "eval_precision":     result.precision,
            "eval_recall":        result.recall,
            "eval_roc_auc":       result.roc_auc,
            "eval_false_positives": result.false_positives,
            "eval_false_negatives": result.false_negatives,
        })

        os.makedirs(config.output_dir, exist_ok=True)
        report_path = os.path.join(config.output_dir, "eval_report.json")
        with open(report_path, "w") as f:
            json.dump(result.to_dict(), f, indent=2)
        mlflow.log_artifact(report_path)

    print(f"Evaluation metrics logged to MLflow.")


# ── Full evaluation pipeline ───────────────────────────────────────────────────

def evaluate_model(
    test_texts:  list[str],
    test_labels: list[int],
    config:      EvalConfig = None,
    mlflow_run_id: str = None,
) -> EvalResult:
    """
    Full evaluation pipeline:
    1. Load fine-tuned model
    2. Run predictions on test set
    3. Compute all metrics
    4. Log to MLflow
    5. Return EvalResult

    Args:
        test_texts:    List of text samples to evaluate.
        test_labels:   Ground truth labels (0=safe, 1=toxic).
        config:        EvalConfig settings.
        mlflow_run_id: If provided, logs to existing MLflow run.

    Returns:
        EvalResult with all metrics.
    """
    if config is None:
        config = EvalConfig()

    model, tokenizer = load_finetuned_model(config)

    print(f"\nEvaluating on {len(test_texts)} samples...")
    preds, confs = predict_batch(test_texts, test_labels, model, tokenizer, config)

    result = compute_metrics(test_labels, preds, confs)
    result.print_summary()

    log_eval_to_mlflow(result, run_id=mlflow_run_id, config=config)

    os.makedirs(config.output_dir, exist_ok=True)
    report_path = os.path.join(config.output_dir, "eval_report.json")
    with open(report_path, "w") as f:
        json.dump(result.to_dict(), f, indent=2)
    print(f"Report saved: {report_path}")

    return result