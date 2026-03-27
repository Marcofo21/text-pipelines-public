# Vacancy Text Classification Pipelines

This repository is a public, sanitized portfolio version of a private research codebase used to classify German apprenticeship vacancies with modern NLP and LLM workflows.

It demonstrates how I structured production-style text pipelines for:

- binary attribute coding from vacancy text
- occupation classification with fuzzy retrieval plus LLM reranking
- reproducible task orchestration with `pytask`
- GPU execution on Slurm with `pixi` environments
- lightweight unit tests around prompt construction, parsing, and evaluation

No proprietary data is included here. The original project works on private vacancy text and annotations, so this public version contains code, tests, and public taxonomy assets only.

## What The Pipeline Does

### 1. Vacancy attribute inference

The code under [`src/text_pipelines/inference_vacancies`](src/text_pipelines/inference_vacancies) classifies structured vacancy attributes such as:

- flexible working hours
- employment guarantee
- training cost support
- soft skills requirements
- school-degree requirements

The implementation supports two model families:

- zero-shot classification models
- instruction-tuned LLMs constrained to `Yes` / `No`

### 2. Occupation inference

The code under [`src/text_pipelines/inference_occupations`](src/text_pipelines/inference_occupations) classifies a vacancy into one occupation label.

The current approach is a two-stage pipeline:

1. Build a fuzzy shortlist from the vacancy `job_title`
2. Ask an LLM to choose one exact label from that shortlist using the full vacancy text as context

This is designed to avoid prompting the model with the full occupation universe at once.

## Public Assets Included

The repository includes public taxonomy assets in [`public_assets`](public_assets):

- `occupations_list.yaml`: occupation labels used for candidate generation
- `occupation_codes.xlsx`: public occupation classification workbook

## Private Data Excluded

The original private repo contained:

- raw vacancy text
- handcoded annotations
- intermediate model outputs
- logs from cluster runs
- exploratory sandbox scripts that contained old experimental credentials

Those files are intentionally not present here, and this repository was created with a fresh git history so they are not recoverable from prior commits.

## Expected Private Input Shape

To run the occupation task locally, the private data should be provided separately at:

`src/text_pipelines/data/vacancies/all_texts.arrow`

with at least these columns:

- `id_vacancy`
- `job_title`
- `job_description`
- `worker_description`
- `benefits`

## Stack

- Python
- `pixi`
- `pytask`
- `pandas`
- `transformers`
- `torch`
- `pytest`

## Running

Install the environment:

```bash
pixi install
```

Run unit tests:

```bash
pixi run pytest tests/inference_occupations tests/inference_vacancies
```

Run the occupation pipeline once private data is mounted locally:

```bash
pixi run pytask build -f -k occupation
```

Run on Slurm:

```bash
sbatch run_occupation_inference.sh
```

## Portfolio Framing

This repository is meant to show:

- applied LLM engineering for classification tasks
- reproducible research and batch-compute workflows
- separation of prompt logic, parsing, evaluation, and execution orchestration
- practical handling of private-data constraints while still publishing the implementation
