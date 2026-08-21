"""
data_pipeline.py
Loads, preprocesses, and splits the Jigsaw Toxic Comment dataset
for fine-tuning LLaMA 3.2 on toxic content classification.
"""

from datasets import load_dataset, Dataset, DatasetDict
from transformers import AutoTokenizer
import pandas as pd
from dataclasses import dataclass


# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class DataConfig:
    model_name:    str   = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    dataset_name:  str   = "jigsaw_toxicity_pred"
    max_length:    int   = 256
    train_size:    int   = 5000    # subset for fast training
    val_size:      int   = 500
    test_size:     int   = 500
    train_split:   float = 0.8
    seed:          int   = 42
    label_col:     str   = "toxic"
    text_col:      str   = "comment_text"


# ── Label mapping ──────────────────────────────────────────────────────────────

LABEL2TEXT = {0: "safe", 1: "toxic"}
TEXT2LABEL = {"safe": 0, "toxic": 1}

PROMPT_TEMPLATE = """### Task: Classify the following comment as toxic or safe.

### Comment:
{comment}

### Classification:"""


# ── Data loader ───────────────────────────────────────────────────────────────

def load_raw_dataset(config: DataConfig) -> DatasetDict:
    """
    Loads the Jigsaw Toxic Comment dataset from HuggingFace.
    Falls back to a small synthetic dataset if unavailable.
    """
    try:
        print("Loading Jigsaw Toxic Comment dataset...")
        dataset = load_dataset("jigsaw_toxicity_pred", split="train")
        print(f"Loaded {len(dataset)} examples.")
        return dataset
    except Exception as e:
        print(f"Could not load Jigsaw dataset: {e}")
        print("Falling back to synthetic dataset for testing...")
        return _make_synthetic_dataset(config)


def _make_synthetic_dataset(config: DataConfig) -> Dataset:
    """Creates a small synthetic dataset for testing without internet access."""
    safe_comments = [
        "I really enjoyed this article, it was very informative.",
        "Thank you for sharing this perspective.",
        "Great work on the project, looking forward to the next update.",
        "This is a fascinating topic that deserves more attention.",
        "I appreciate the effort that went into this research.",
        "The presentation was clear and well-structured.",
        "I learned a lot from reading this piece.",
        "Looking forward to more content like this.",
    ] * 40

    toxic_comments = [
        "This is the worst thing I have ever read, completely stupid.",
        "You are an idiot and your opinions are worthless.",
        "Nobody cares about your garbage writing.",
        "This author should be ashamed of themselves.",
        "Absolute trash content written by a moron.",
        "I cannot believe how dumb this is.",
        "This is garbage and you should feel bad.",
        "The stupidity in this article is astounding.",
    ] * 40

    texts  = safe_comments + toxic_comments
    labels = [0] * len(safe_comments) + [1] * len(toxic_comments)

    df = pd.DataFrame({"comment_text": texts, "toxic": labels})
    df = df.sample(frac=1, random_state=config.seed).reset_index(drop=True)
    return Dataset.from_pandas(df)


# ── Preprocessor ──────────────────────────────────────────────────────────────

def format_prompt(example: dict, config: DataConfig) -> dict:
    """Formats a single example into the instruction-tuning prompt format."""
    text   = example[config.text_col]
    label  = example[config.label_col]
    prompt = PROMPT_TEMPLATE.format(comment=text)
    answer = LABEL2TEXT[int(label)]
    return {
        "prompt":       prompt,
        "answer":       answer,
        "full_text":    prompt + " " + answer,
        "label":        int(label),
        "original_text": text,
    }


def tokenize_example(example: dict, tokenizer, config: DataConfig) -> dict:
    """Tokenizes a formatted example for training."""
    encoded = tokenizer(
        example["full_text"],
        truncation    = True,
        max_length    = config.max_length,
        padding       = "max_length",
        return_tensors = None,
    )
    encoded["labels"] = encoded["input_ids"].copy()
    return encoded


def build_dataset(
    config:    DataConfig,
    tokenizer = None,
) -> DatasetDict:
    """
    Full pipeline: load → format → tokenize → split.

    Args:
        config:    DataConfig with all settings.
        tokenizer: HuggingFace tokenizer. If None, skips tokenization.

    Returns:
        DatasetDict with train, validation, and test splits.
    """
    # Load
    raw = load_raw_dataset(config)

    # Subsample for speed
    total = min(config.train_size + config.val_size + config.test_size, len(raw))
    raw   = raw.select(range(total)).shuffle(seed=config.seed)

    # Format prompts
    print("Formatting prompts...")
    formatted = raw.map(
        lambda ex: format_prompt(ex, config),
        remove_columns=[c for c in raw.column_names
                       if c not in [config.text_col, config.label_col]],
    )

    # Split
    train_end = config.train_size
    val_end   = train_end + config.val_size

    train_ds = formatted.select(range(0, min(train_end, len(formatted))))
    val_ds   = formatted.select(range(min(train_end, len(formatted)),
                                      min(val_end, len(formatted))))
    test_ds  = formatted.select(range(min(val_end, len(formatted)),
                                      len(formatted)))

    dataset_dict = DatasetDict({
        "train":      train_ds,
        "validation": val_ds,
        "test":       test_ds,
    })

    # Tokenize if tokenizer provided
    if tokenizer is not None:
        print("Tokenizing dataset...")
        tokenize_fn = lambda ex: tokenize_example(ex, tokenizer, config)
        dataset_dict = dataset_dict.map(tokenize_fn, batched=False)

    print(f"Dataset ready — train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")
    return dataset_dict


# ── Stats ─────────────────────────────────────────────────────────────────────

def print_dataset_stats(dataset_dict: DatasetDict, config: DataConfig):
    """Prints class distribution statistics for each split."""
    print("\n=== Dataset Statistics ===")
    for split, ds in dataset_dict.items():
        if "label" in ds.column_names:
            labels = ds["label"]
            toxic  = sum(labels)
            safe   = len(labels) - toxic
            print(f"{split:12} — total: {len(ds):5} | safe: {safe:4} | toxic: {toxic:4} | "
                  f"toxic rate: {toxic/len(ds)*100:.1f}%")
    print("=" * 40)