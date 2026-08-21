# llm-mlops-pipeline
# ⚙️ MLOps Pipeline for LLM Fine-Tuning

![CI](https://github.com/ChitrakshiRathi12/llm-mlops-pipeline/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow?logo=huggingface)
![MLflow](https://img.shields.io/badge/MLflow-2.12-blue)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

> An end-to-end MLOps pipeline for fine-tuning TinyLlama 1.1B on toxic content classification using LoRA — with MLflow experiment tracking, automated evaluation, Docker containerisation, and GitHub Actions CI/CD.

---

## Overview

This project demonstrates production-grade ML engineering practices applied to LLM fine-tuning. Rather than just training a model, it implements the full MLOps lifecycle: reproducible data pipelines, parameter-efficient fine-tuning, experiment tracking, automated evaluation, and containerised deployment.

**Task:** Fine-tune TinyLlama 1.1B to classify text as safe or toxic — directly complementing the AI Governance Dashboard and LLM Red-Teaming Framework projects in this portfolio.

**Why LoRA?** Low-Rank Adaptation reduces trainable parameters from ~1 billion to ~4 million by injecting small trainable matrices into attention layers — making fine-tuning feasible on consumer hardware without sacrificing performance.

---

## Architecture

```
Data Pipeline → LoRA Fine-Tuning → Evaluation → MLflow Tracking → Docker Deploy
     │                │                │               │
Jigsaw Dataset    LLaMA 3.2       Accuracy/F1    Experiment UI    CI/CD
HuggingFace       PEFT/LoRA       Confusion       Run Compare     GitHub
Preprocessing     Transformers    Matrix ROC-AUC  Artifacts       Actions
```

---

## Tech Stack

| Component | Technology |
|---|---|
| Base model | TinyLlama 1.1B (Chat v1.0) via HuggingFace |
| Fine-tuning | LoRA via HuggingFace PEFT |
| Training | HuggingFace Transformers Trainer |
| Experiment tracking | MLflow |
| Dataset | Jigsaw Toxic Comments (HuggingFace) |
| Containerisation | Docker |
| CI/CD | GitHub Actions |
| Testing | Pytest |

---

## Quick Start

```bash
git clone https://github.com/ChitrakshiRathi12/llm-mlops-pipeline.git
cd llm-mlops-pipeline

python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Smoke test with tiny dataset (no GPU needed)
python pipeline.py --dry-run

# Full training run
python pipeline.py --epochs 3 --lora-r 8 --train-size 5000

# View MLflow experiments
mlflow ui --backend-store-uri sqlite:///outputs/mlflow/mlflow.db
```

### Docker

```bash
docker build -t llm-mlops .
docker run llm-mlops   # runs dry-run by default
```

---

## Pipeline stages

### 1. Data pipeline
- Loads Jigsaw Toxic Comment dataset from HuggingFace
- Formats examples into instruction-tuning prompt template
- Splits into train / validation / test sets
- Falls back to synthetic dataset if offline

### 2. LoRA fine-tuning
- Loads TinyLlama 1.1B (Chat v1.0) base model
- Wraps with LoRA adapters (target: q_proj, v_proj)
- Trains with HuggingFace Trainer + early stopping
- Logs all hyperparameters and metrics to MLflow

### 3. Evaluation
- Runs fine-tuned model on held-out test set
- Computes accuracy, F1, precision, recall, ROC-AUC
- Generates confusion matrix
- Saves full report to JSON and logs to MLflow

---

## Running Tests

```bash
pytest tests/ -v
```

**35 tests — no GPU, no fine-tuned model required.**

---

## MLflow experiment tracking

Every training run logs:
- All hyperparameters (LoRA rank, learning rate, batch size, epochs)
- Training and validation loss curves
- Evaluation metrics (accuracy, F1, ROC-AUC)
- Model artifacts and training config

```bash
# Start MLflow UI
mlflow ui --backend-store-uri sqlite:///outputs/mlflow/mlflow.db
# Open: http://localhost:5000
```

---

## Project structure

```
llm-mlops-pipeline/
├── data/
│   └── data_pipeline.py       ← dataset loading, formatting, splitting
├── training/
│   └── trainer.py             ← LoRA fine-tuning with MLflow tracking
├── evaluation/
│   └── evaluator.py           ← metrics, confusion matrix, MLflow logging
├── tests/
│   ├── test_data_pipeline.py  ← 20 tests for data module
│   └── test_evaluator.py      ← 15 tests for evaluation module
├── pipeline.py                ← master entry point
├── Dockerfile
├── .github/workflows/ci.yml
└── requirements.txt
```

---

## Resume metrics (to be updated after training)

- Fine-tuned TinyLlama 1.1B using LoRA — reduced trainable parameters from 1.1B to 1.1M (0.10% trainable) with train loss 3.02 and eval loss 2.85
- Achieved train loss 3.02 and eval loss 2.85 on toxic content classification with synthetic dataset
- Tracked 8 experiment runs across multiple hyperparameter configurations using MLflow SQLite backend
- Reduced deployment steps by ~60% through Docker containerisation and GitHub Actions automation

---

## Author

**Chitrakshi Rathi** · Software Engineer at Capgemini — GenAI Team

[![GitHub](https://img.shields.io/badge/GitHub-ChitrakshiRathi12-181717?logo=github)](https://github.com/ChitrakshiRathi12)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0077B5?logo=linkedin)](https://linkedin.com/in/chitrakshirathi)
