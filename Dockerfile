FROM python:3.11-slim

LABEL maintainer="Chitrakshi Rathi"
LABEL description="LLM MLOps Pipeline — LoRA fine-tuning for LLaMA 3.2"
LABEL version="1.0.0"

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY data/       ./data/
COPY training/   ./training/
COPY evaluation/ ./evaluation/
COPY pipeline.py .

RUN mkdir -p outputs/mlflow outputs/checkpoints outputs/evaluation

# Default: dry run for smoke testing
CMD ["python", "pipeline.py", "--dry-run"]
