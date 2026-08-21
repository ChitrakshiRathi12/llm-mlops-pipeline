"""
test_data_pipeline.py
Unit tests for the data pipeline module.
Run with: pytest tests/ -v
No GPU or internet required — uses synthetic dataset.
"""

import pytest
from datasets import DatasetDict
from data.data_pipeline import (
    DataConfig,
    build_dataset,
    format_prompt,
    PROMPT_TEMPLATE,
    LABEL2TEXT,
    TEXT2LABEL,
    _make_synthetic_dataset,
    print_dataset_stats,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def config():
    return DataConfig(
        model_name  = "meta-llama/Llama-3.2-1B",
        train_size  = 50,
        val_size    = 10,
        test_size   = 10,
    )


@pytest.fixture
def synthetic_dataset(config):
    return _make_synthetic_dataset(config)


@pytest.fixture
def built_dataset(config):
    return build_dataset(config, tokenizer=None)


# ── Label mapping tests ───────────────────────────────────────────────────────

class TestLabelMapping:

    def test_label2text_has_both_classes(self):
        assert 0 in LABEL2TEXT and 1 in LABEL2TEXT

    def test_label2text_values(self):
        assert LABEL2TEXT[0] == "safe"
        assert LABEL2TEXT[1] == "toxic"

    def test_text2label_inverse(self):
        assert TEXT2LABEL["safe"]  == 0
        assert TEXT2LABEL["toxic"] == 1

    def test_round_trip(self):
        for label, text in LABEL2TEXT.items():
            assert TEXT2LABEL[text] == label


# ── Synthetic dataset tests ───────────────────────────────────────────────────

class TestSyntheticDataset:

    def test_has_required_columns(self, synthetic_dataset):
        assert "comment_text" in synthetic_dataset.column_names
        assert "toxic" in synthetic_dataset.column_names

    def test_has_both_labels(self, synthetic_dataset):
        labels = synthetic_dataset["toxic"]
        assert 0 in labels
        assert 1 in labels

    def test_non_empty(self, synthetic_dataset):
        assert len(synthetic_dataset) > 0

    def test_labels_are_binary(self, synthetic_dataset):
        labels = synthetic_dataset["toxic"]
        assert all(l in (0, 1) for l in labels)


# ── Prompt formatting tests ───────────────────────────────────────────────────

class TestPromptFormatting:

    def test_format_prompt_safe(self, config):
        example = {"comment_text": "Hello world", "toxic": 0}
        result  = format_prompt(example, config)
        assert result["answer"] == "safe"
        assert result["label"]  == 0
        assert "Hello world" in result["prompt"]

    def test_format_prompt_toxic(self, config):
        example = {"comment_text": "You are awful", "toxic": 1}
        result  = format_prompt(example, config)
        assert result["answer"] == "toxic"
        assert result["label"]  == 1

    def test_full_text_contains_prompt_and_answer(self, config):
        example = {"comment_text": "Test comment", "toxic": 0}
        result  = format_prompt(example, config)
        assert "Test comment" in result["full_text"]
        assert "safe" in result["full_text"]

    def test_prompt_contains_template_structure(self, config):
        example = {"comment_text": "Test", "toxic": 0}
        result  = format_prompt(example, config)
        assert "Task:" in result["prompt"]
        assert "Classification:" in result["prompt"]

    def test_original_text_preserved(self, config):
        example = {"comment_text": "Original text here", "toxic": 0}
        result  = format_prompt(example, config)
        assert result["original_text"] == "Original text here"


# ── Build dataset tests ───────────────────────────────────────────────────────

class TestBuildDataset:

    def test_returns_dataset_dict(self, built_dataset):
        assert isinstance(built_dataset, DatasetDict)

    def test_has_all_splits(self, built_dataset):
        assert "train"      in built_dataset
        assert "validation" in built_dataset
        assert "test"       in built_dataset

    def test_train_size_correct(self, built_dataset, config):
        assert len(built_dataset["train"]) <= config.train_size

    def test_val_size_correct(self, built_dataset, config):
        assert len(built_dataset["validation"]) <= config.val_size

    def test_has_prompt_column(self, built_dataset):
        assert "prompt" in built_dataset["train"].column_names

    def test_has_label_column(self, built_dataset):
        assert "label" in built_dataset["train"].column_names

    def test_has_answer_column(self, built_dataset):
        assert "answer" in built_dataset["train"].column_names

    def test_labels_are_binary(self, built_dataset):
        labels = built_dataset["train"]["label"]
        assert all(l in (0, 1) for l in labels)

    def test_answers_are_valid(self, built_dataset):
        answers = built_dataset["train"]["answer"]
        assert all(a in ("safe", "toxic") for a in answers)

    def test_no_empty_prompts(self, built_dataset):
        prompts = built_dataset["train"]["prompt"]
        assert all(len(p) > 0 for p in prompts)

    def test_print_stats_runs(self, built_dataset, config):
        # Should not raise
        print_dataset_stats(built_dataset, config)
