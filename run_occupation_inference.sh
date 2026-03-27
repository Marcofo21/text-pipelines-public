#!/bin/bash

#SBATCH --partition=A100medium
#SBATCH --time=04:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=./log/occupation-inference-%j.txt

set -euo pipefail

mkdir -p log

export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"
export OCCUPATION_LLM_MODEL_ID="${OCCUPATION_LLM_MODEL_ID:-Qwen/Qwen2.5-32B-Instruct}"
export OCCUPATION_SHORTLIST_SIZE="${OCCUPATION_SHORTLIST_SIZE:-12}"

echo "Host: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Occupation model: ${OCCUPATION_LLM_MODEL_ID}"
echo "Shortlist size: ${OCCUPATION_SHORTLIST_SIZE}"
echo "HF_HOME: ${HF_HOME}"
nvidia-smi || true

pixi install -e gpu
pixi run -e gpu pytask build -f -k occupation
