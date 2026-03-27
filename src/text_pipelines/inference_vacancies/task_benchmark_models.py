"""Benchmark zero-shot models against hand-coded vacancy labels."""

from __future__ import annotations

import pandas as pd

from text_pipelines.config import BLD, ROOT
from text_pipelines.inference_vacancies.benchmark import (
    benchmark_models,
    get_benchmark_models,
    get_llm_benchmark_models,
    load_legacy_handcoded_flexible_hours,
)


def task_benchmark_vacancy_models(
    annotation_data_path=ROOT / "sandbox" / "handcoded.csv",
    produces_metrics=BLD / "benchmark" / "vacancy_model_metrics.csv",
    produces_predictions=BLD / "benchmark" / "vacancy_model_predictions.csv",
):
    """Benchmark candidate zero-shot models on annotated vacancy data."""
    if annotation_data_path.name == "handcoded.csv":
        annotation_data = load_legacy_handcoded_flexible_hours(annotation_data_path)
    else:
        annotation_data = pd.read_csv(annotation_data_path)

    metrics, predictions = benchmark_models(
        annotation_data,
        model_ids=get_benchmark_models(),
        llm_model_ids=get_llm_benchmark_models(),
    )
    produces_metrics.parent.mkdir(parents=True, exist_ok=True)
    produces_predictions.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(produces_metrics, index=False)
    predictions.to_csv(produces_predictions, index=False)
