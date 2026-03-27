#!/bin/bash

#SBATCH --partition=A100medium
#SBATCH --time=04:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=./log/vacancy-benchmark-%j.txt

set -euo pipefail

mkdir -p log

export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"
export VACANCY_BENCHMARK_MODELS="${VACANCY_BENCHMARK_MODELS:-MoritzLaurer/bge-m3-zeroshot-v2.0,MoritzLaurer/mDeBERTa-v3-base-mnli-xnli,MoritzLaurer/deberta-v3-large-zeroshot-v2.0}"
export VACANCY_LLM_BENCHMARK_MODELS="${VACANCY_LLM_BENCHMARK_MODELS:-Qwen/Qwen2.5-32B-Instruct}"

export ANNOTATION_DATA_PATH="${ANNOTATION_DATA_PATH:-$PWD/sandbox/handcoded.csv}"

echo "Host: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Annotation data: ${ANNOTATION_DATA_PATH}"
echo "Benchmark models: ${VACANCY_BENCHMARK_MODELS}"
echo "Benchmark LLMs: ${VACANCY_LLM_BENCHMARK_MODELS}"
nvidia-smi || true

pixi install -e gpu
pixi run -e gpu python - <<'PY'
import os
import pandas as pd

from text_pipelines.inference_vacancies.benchmark import (
    benchmark_models,
    get_benchmark_models,
    get_llm_benchmark_models,
    load_legacy_handcoded_flexible_hours,
)

annotation_data_path = os.environ["ANNOTATION_DATA_PATH"]
if annotation_data_path.endswith("handcoded.csv"):
    annotation_data = load_legacy_handcoded_flexible_hours(annotation_data_path)
else:
    annotation_data = pd.read_csv(annotation_data_path)

metrics, predictions = benchmark_models(
    annotation_data=annotation_data,
    model_ids=get_benchmark_models(),
    llm_model_ids=get_llm_benchmark_models(),
)

metrics_path = "bld/benchmark/vacancy_model_metrics.csv"
predictions_path = "bld/benchmark/vacancy_model_predictions.csv"
metrics.to_csv(metrics_path, index=False)
predictions.to_csv(predictions_path, index=False)

print(f"Wrote metrics to {metrics_path}")
print(f"Wrote predictions to {predictions_path}")
print(metrics.to_string(index=False))
PY
