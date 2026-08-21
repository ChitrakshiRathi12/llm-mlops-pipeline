"""
trainer.py
LoRA fine-tuning trainer for LLaMA 3.2 on toxic content classification.
Uses HuggingFace PEFT for memory-efficient fine-tuning.
Tracks all experiments with MLflow.
"""

import os
import json
from dataclasses import dataclass, field, asdict
from datetime import datetime

import mlflow
import mlflow.pytorch
from datasets import DatasetDict
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    EarlyStoppingCallback,
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    prepare_model_for_kbit_training,
)


# ── Training config ───────────────────────────────────────────────────────────

@dataclass
class TrainingConfig:
    # Model
    model_name:         str   = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    output_dir:         str   = "outputs/checkpoints"

    # LoRA
    lora_r:             int   = 8       # rank — higher = more params
    lora_alpha:         int   = 16      # scaling factor
    lora_dropout:       float = 0.05
    lora_target_modules: list = field(
        default_factory=lambda: ["q_proj", "v_proj"]
    )

    # Training
    num_epochs:         int   = 3
    batch_size:         int   = 4
    grad_accumulation:  int   = 4       # effective batch = 4 * 4 = 16
    learning_rate:      float = 2e-4
    warmup_ratio:       float = 0.03
    weight_decay:       float = 0.01
    max_grad_norm:      float = 0.3
    lr_scheduler:       str   = "cosine"

    # Evaluation
    eval_steps:         int   = 50
    save_steps:         int   = 50
    logging_steps:      int   = 10
    load_best_at_end:   bool  = True
    metric_for_best:    str   = "eval_loss"

    # MLflow
    mlflow_experiment:  str   = "llama-toxic-classification"
    run_name:           str   = field(
        default_factory=lambda: f"lora-run-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    )


# ── LoRA model builder ────────────────────────────────────────────────────────

def build_lora_model(config: TrainingConfig):
    """
    Loads LLaMA 3.2 and wraps it with LoRA adapters.

    LoRA (Low-Rank Adaptation) freezes the original model weights
    and injects small trainable matrices into attention layers.
    This reduces trainable parameters from ~1B to ~4M — making
    fine-tuning feasible on a standard GPU or even CPU.
    """
    print(f"Loading base model: {config.model_name}")

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        device_map  = "auto",
        trust_remote_code = True,
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r                  = config.lora_r,
        lora_alpha         = config.lora_alpha,
        lora_dropout       = config.lora_dropout,
        target_modules     = config.lora_target_modules,
        task_type          = TaskType.CAUSAL_LM,
        bias               = "none",
    )

    model = get_peft_model(model, lora_config)

    trainable, total = model.get_nb_trainable_parameters()
    print(f"Trainable parameters: {trainable:,} / {total:,} "
          f"({100 * trainable / total:.2f}%)")

    return model, tokenizer


# ── Trainer ───────────────────────────────────────────────────────────────────

def train(
    dataset_dict: DatasetDict,
    config:       TrainingConfig = None,
) -> dict:
    """
    Fine-tunes LLaMA 3.2 with LoRA and tracks the experiment with MLflow.

    Args:
        dataset_dict: DatasetDict with train and validation splits.
        config:       TrainingConfig with all hyperparameters.

    Returns:
        dict with training metrics, model path, and MLflow run ID.
    """
    if config is None:
        config = TrainingConfig()

    os.makedirs(config.output_dir, exist_ok=True)
    os.makedirs("outputs/mlflow", exist_ok=True)

    # ── MLflow setup ─────────────────────────────────────────────────────────
    os.makedirs("outputs/mlflow", exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///outputs/mlflow/mlflow.db")
    mlflow.set_experiment(config.mlflow_experiment)

    with mlflow.start_run(run_name=config.run_name) as run:

        # Log all hyperparameters
        mlflow.log_params({
            "model_name":      config.model_name,
            "lora_r":          config.lora_r,
            "lora_alpha":      config.lora_alpha,
            "lora_dropout":    config.lora_dropout,
            "num_epochs":      config.num_epochs,
            "batch_size":      config.batch_size,
            "learning_rate":   config.learning_rate,
            "lr_scheduler":    config.lr_scheduler,
            "train_size":      len(dataset_dict["train"]),
            "val_size":        len(dataset_dict["validation"]),
        })

        # Build model
        model, tokenizer = build_lora_model(config)

        # Tokenize dataset — remove non-tensor columns
        def tokenize_fn(example):
            encoded = tokenizer(
                example["full_text"],
                truncation=True,
                max_length=256,
                padding="max_length",
            )
            encoded["labels"] = encoded["input_ids"].copy()
            return encoded

        keep_cols = ["input_ids", "attention_mask", "labels"]
        train_ds  = dataset_dict["train"].map(tokenize_fn, batched=False)
        val_ds    = dataset_dict["validation"].map(tokenize_fn, batched=False)
        train_ds  = train_ds.remove_columns(
            [c for c in train_ds.column_names if c not in keep_cols]
        )
        val_ds    = val_ds.remove_columns(
            [c for c in val_ds.column_names if c not in keep_cols]
        )
        train_ds.set_format("torch")
        val_ds.set_format("torch")

        # Training arguments
        training_args = TrainingArguments(
            output_dir              = config.output_dir,
            num_train_epochs        = config.num_epochs,
            per_device_train_batch_size = config.batch_size,
            per_device_eval_batch_size  = config.batch_size,
            gradient_accumulation_steps = config.grad_accumulation,
            learning_rate           = config.learning_rate,
            warmup_steps            = 10,
            weight_decay            = config.weight_decay,
            max_grad_norm           = config.max_grad_norm,
            lr_scheduler_type       = config.lr_scheduler,
            eval_strategy           = "steps",
            eval_steps              = config.eval_steps,
            save_strategy           = "steps",
            save_steps              = config.save_steps,
            logging_steps           = config.logging_steps,
            load_best_model_at_end  = config.load_best_at_end,
            metric_for_best_model   = config.metric_for_best,
            report_to               = "none",
            fp16                    = False,
            dataloader_pin_memory   = False,
        )

        data_collator = DataCollatorForLanguageModeling(
            tokenizer = tokenizer,
            mlm       = False,
        )

        trainer = Trainer(
            model           = model,
            args            = training_args,
            train_dataset   = train_ds,
            eval_dataset    = val_ds,
            data_collator   = data_collator,
            callbacks       = [EarlyStoppingCallback(early_stopping_patience=3)],
        )

        # Train
        print(f"\nStarting training — run: {config.run_name}")
        train_result = trainer.train()

        # Log metrics to MLflow
        metrics = train_result.metrics
        mlflow.log_metrics({
            "train_loss":          metrics.get("train_loss", 0),
            "train_runtime_secs":  metrics.get("train_runtime", 0),
            "train_samples_per_sec": metrics.get("train_samples_per_second", 0),
        })

        # Evaluate
        eval_metrics = trainer.evaluate()
        mlflow.log_metrics({
            "eval_loss":     eval_metrics.get("eval_loss", 0),
            "eval_runtime":  eval_metrics.get("eval_runtime", 0),
        })

        # Save model and tokenizer
        model_path = os.path.join(config.output_dir, "final_model")
        trainer.save_model(model_path)
        tokenizer.save_pretrained(model_path)
        mlflow.log_artifact(model_path)

        # Save config
        config_path = os.path.join(config.output_dir, "training_config.json")
        with open(config_path, "w") as f:
            json.dump(asdict(config), f, indent=2)
        mlflow.log_artifact(config_path)

        print(f"\nTraining complete!")
        print(f"  Train loss : {metrics.get('train_loss', 0):.4f}")
        print(f"  Eval loss  : {eval_metrics.get('eval_loss', 0):.4f}")
        print(f"  Model saved: {model_path}")
        print(f"  MLflow run : {run.info.run_id}")

        return {
            "run_id":       run.info.run_id,
            "model_path":   model_path,
            "train_loss":   metrics.get("train_loss", 0),
            "eval_loss":    eval_metrics.get("eval_loss", 0),
            "train_metrics": metrics,
            "eval_metrics":  eval_metrics,
        }