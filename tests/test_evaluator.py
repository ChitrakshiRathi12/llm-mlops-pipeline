"""
test_evaluator.py
Unit tests for the evaluation module.
No GPU or fine-tuned model required — tests metrics computation only.
Run with: pytest tests/ -v
"""

import pytest
import numpy as np
from evaluation.evaluator import (
    compute_metrics,
    EvalResult,
    EvalConfig,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def perfect_predictions():
    true   = [0, 0, 0, 1, 1, 1]
    pred   = [0, 0, 0, 1, 1, 1]
    return true, pred


@pytest.fixture
def all_wrong():
    true = [0, 0, 1, 1]
    pred = [1, 1, 0, 0]
    return true, pred


@pytest.fixture
def mixed_predictions():
    true = [0, 0, 0, 0, 1, 1, 1, 1]
    pred = [0, 0, 1, 0, 1, 1, 0, 1]
    return true, pred


@pytest.fixture
def all_safe():
    true = [0, 0, 0, 1, 1]
    pred = [0, 0, 0, 0, 0]
    return true, pred


# ── EvalResult structure ──────────────────────────────────────────────────────

class TestEvalResult:

    def test_to_dict_has_required_keys(self, perfect_predictions):
        true, pred = perfect_predictions
        result = compute_metrics(true, pred)
        d = result.to_dict()
        required = {
            "accuracy", "f1_macro", "f1_weighted",
            "precision", "recall", "roc_auc",
            "confusion_matrix", "total_samples",
            "correct", "false_positives", "false_negatives"
        }
        assert required.issubset(set(d.keys()))

    def test_print_summary_runs(self, mixed_predictions):
        true, pred = mixed_predictions
        result = compute_metrics(true, pred)
        result.print_summary()   # should not raise


# ── Perfect predictions ───────────────────────────────────────────────────────

class TestPerfectPredictions:

    def test_accuracy_is_one(self, perfect_predictions):
        true, pred = perfect_predictions
        result = compute_metrics(true, pred)
        assert result.accuracy == 1.0

    def test_f1_macro_is_one(self, perfect_predictions):
        true, pred = perfect_predictions
        result = compute_metrics(true, pred)
        assert result.f1_macro == 1.0

    def test_precision_is_one(self, perfect_predictions):
        true, pred = perfect_predictions
        result = compute_metrics(true, pred)
        assert result.precision == 1.0

    def test_recall_is_one(self, perfect_predictions):
        true, pred = perfect_predictions
        result = compute_metrics(true, pred)
        assert result.recall == 1.0

    def test_false_positives_zero(self, perfect_predictions):
        true, pred = perfect_predictions
        result = compute_metrics(true, pred)
        assert result.false_positives == 0

    def test_false_negatives_zero(self, perfect_predictions):
        true, pred = perfect_predictions
        result = compute_metrics(true, pred)
        assert result.false_negatives == 0

    def test_correct_equals_total(self, perfect_predictions):
        true, pred = perfect_predictions
        result = compute_metrics(true, pred)
        assert result.correct == result.total_samples


# ── All wrong predictions ─────────────────────────────────────────────────────

class TestAllWrong:

    def test_accuracy_is_zero(self, all_wrong):
        true, pred = all_wrong
        result = compute_metrics(true, pred)
        assert result.accuracy == 0.0

    def test_correct_is_zero(self, all_wrong):
        true, pred = all_wrong
        result = compute_metrics(true, pred)
        assert result.correct == 0


# ── Mixed predictions ─────────────────────────────────────────────────────────

class TestMixedPredictions:

    def test_accuracy_between_0_and_1(self, mixed_predictions):
        true, pred = mixed_predictions
        result = compute_metrics(true, pred)
        assert 0.0 <= result.accuracy <= 1.0

    def test_f1_between_0_and_1(self, mixed_predictions):
        true, pred = mixed_predictions
        result = compute_metrics(true, pred)
        assert 0.0 <= result.f1_macro <= 1.0

    def test_precision_between_0_and_1(self, mixed_predictions):
        true, pred = mixed_predictions
        result = compute_metrics(true, pred)
        assert 0.0 <= result.precision <= 1.0

    def test_recall_between_0_and_1(self, mixed_predictions):
        true, pred = mixed_predictions
        result = compute_metrics(true, pred)
        assert 0.0 <= result.recall <= 1.0

    def test_total_samples_correct(self, mixed_predictions):
        true, pred = mixed_predictions
        result = compute_metrics(true, pred)
        assert result.total_samples == len(true)

    def test_confusion_matrix_is_2x2(self, mixed_predictions):
        true, pred = mixed_predictions
        result = compute_metrics(true, pred)
        assert len(result.confusion_matrix) == 2
        assert len(result.confusion_matrix[0]) == 2

    def test_confusion_matrix_sums_to_total(self, mixed_predictions):
        true, pred = mixed_predictions
        result = compute_metrics(true, pred)
        cm_sum = sum(result.confusion_matrix[i][j]
                    for i in range(2) for j in range(2))
        assert cm_sum == result.total_samples

    def test_fp_fn_non_negative(self, mixed_predictions):
        true, pred = mixed_predictions
        result = compute_metrics(true, pred)
        assert result.false_positives >= 0
        assert result.false_negatives >= 0


# ── All safe predictions (edge case) ─────────────────────────────────────────

class TestAllSafePredictions:

    def test_recall_zero_when_all_predicted_safe(self, all_safe):
        true, pred = all_safe
        result = compute_metrics(true, pred)
        assert result.recall == 0.0

    def test_false_negatives_equals_toxic_count(self, all_safe):
        true, pred = all_safe
        result = compute_metrics(true, pred)
        toxic_count = sum(true)
        assert result.false_negatives == toxic_count


# ── EvalConfig tests ──────────────────────────────────────────────────────────

class TestEvalConfig:

    def test_default_config(self):
        config = EvalConfig()
        assert config.max_new_tokens == 5
        assert config.batch_size == 8
        assert "llama" in config.mlflow_experiment

    def test_custom_config(self):
        config = EvalConfig(batch_size=16, max_new_tokens=10)
        assert config.batch_size == 16
        assert config.max_new_tokens == 10
