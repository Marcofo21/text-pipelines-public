"""Benchmark helpers for vacancy classification models."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from text_pipelines.inference_vacancies.annotation import build_model_input
from text_pipelines.inference_vacancies.evaluation import summarize_binary_predictions
from text_pipelines.inference_vacancies.label_schema import VacancyLabel, get_label
from text_pipelines.inference_vacancies.task_inference import (
    classify_texts_with_llm,
    classify_texts_with_scores,
    load_instruction_classifier,
    load_zero_shot_classifier,
)


DEFAULT_BENCHMARK_MODELS = (
    "MoritzLaurer/bge-m3-zeroshot-v2.0",
    "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
    "MoritzLaurer/deberta-v3-large-zeroshot-v2.0",
)
DEFAULT_LLM_BENCHMARK_MODELS = ("mistralai/Mistral-Small-3.1-24B-Instruct-2503",)


def get_benchmark_models() -> tuple[str, ...]:
    """Return benchmark models from env or project defaults."""
    configured = os.environ.get("VACANCY_BENCHMARK_MODELS")
    if not configured:
        return DEFAULT_BENCHMARK_MODELS

    model_ids = tuple(
        model_id.strip()
        for model_id in configured.split(",")
        if model_id.strip()
    )
    return model_ids or DEFAULT_BENCHMARK_MODELS


def get_llm_benchmark_models() -> tuple[str, ...]:
    """Return benchmark LLMs from env or project defaults."""
    configured = os.environ.get("VACANCY_LLM_BENCHMARK_MODELS")
    if not configured:
        return DEFAULT_LLM_BENCHMARK_MODELS

    model_ids = tuple(
        model_id.strip()
        for model_id in configured.split(",")
        if model_id.strip()
    )
    return model_ids or DEFAULT_LLM_BENCHMARK_MODELS


def load_legacy_handcoded_flexible_hours(path: Path) -> pd.DataFrame:
    """Load the older hand-coded file and map it to the new label naming."""
    data = pd.read_csv(path)
    data["offers_flexible_hours__gold"] = data["flexible_hours"]
    return data


def get_gold_columns(data: pd.DataFrame) -> list[str]:
    """Return all gold label columns from an annotation frame."""
    return [column for column in data.columns if column.endswith("__gold")]


def benchmark_model_on_annotations(
    annotation_data: pd.DataFrame,
    label: VacancyLabel,
    model_id: str,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run one zero-shot model for one label on annotated data."""
    classifier = load_zero_shot_classifier(model_id=model_id)
    model_input = build_model_input(annotation_data, label.text_columns)
    predictions = classify_texts_with_scores(model_input, label=label, classifier=classifier)
    gold_column = f"{label.key}__gold"
    metrics = summarize_binary_predictions(
        gold=annotation_data[gold_column],
        predicted=predictions[label.key],
    )
    return predictions, metrics


def benchmark_llm_on_annotations(
    annotation_data: pd.DataFrame,
    label: VacancyLabel,
    model_id: str,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run one instruction model for one label on annotated data."""
    classifier = load_instruction_classifier(model_id=model_id)
    model_input = build_model_input(annotation_data, label.text_columns)
    predictions = classify_texts_with_llm(model_input, label=label, classifier=classifier)
    gold_column = f"{label.key}__gold"
    metrics = summarize_binary_predictions(
        gold=annotation_data[gold_column],
        predicted=predictions[label.key],
    )
    return predictions, metrics


def benchmark_models(
    annotation_data: pd.DataFrame,
    model_ids: tuple[str, ...] | None = None,
    llm_model_ids: tuple[str, ...] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Benchmark multiple models on all available annotated labels."""
    model_ids = model_ids or get_benchmark_models()
    llm_model_ids = llm_model_ids or get_llm_benchmark_models()
    gold_columns = get_gold_columns(annotation_data)
    metric_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []

    for gold_column in gold_columns:
        if annotation_data[gold_column].notna().sum() == 0:
            continue

        label_key = gold_column.removesuffix("__gold")
        label = get_label(label_key)

        base_columns = [column for column in ("id_vacancy", "job_title") if column in annotation_data.columns]
        base_frame = annotation_data.loc[:, base_columns].copy()
        base_frame[gold_column] = annotation_data[gold_column]

        for model_id in model_ids:
            predictions, metrics = benchmark_model_on_annotations(
                annotation_data=annotation_data,
                label=label,
                model_id=model_id,
            )
            model_slug = model_id.split("/")[-1]
            renamed_predictions = predictions.rename(
                columns={
                    label.key: f"{label.key}__pred__{model_slug}",
                    f"{label.key}__score": f"{label.key}__score__{model_slug}",
                },
            )
            metric_rows.append(
                {
                    "label_key": label.key,
                    "method": "zero_shot",
                    "model_id": model_id,
                    **metrics,
                },
            )
            base_frame = base_frame.join(renamed_predictions)

        for model_id in llm_model_ids:
            predictions, metrics = benchmark_llm_on_annotations(
                annotation_data=annotation_data,
                label=label,
                model_id=model_id,
            )
            model_slug = model_id.split("/")[-1]
            renamed_predictions = predictions.rename(
                columns={
                    label.key: f"{label.key}__pred__llm__{model_slug}",
                    f"{label.key}__score": f"{label.key}__score__llm__{model_slug}",
                },
            )
            metric_rows.append(
                {
                    "label_key": label.key,
                    "method": "llm",
                    "model_id": model_id,
                    **metrics,
                },
            )
            base_frame = base_frame.join(renamed_predictions)

        prediction_frames.append(base_frame)

    metrics_frame = pd.DataFrame(metric_rows).sort_values(
        by=["label_key", "f1", "accuracy", "method", "model_id"],
        ascending=[True, False, False, True, True],
    )
    predictions_frame = (
        pd.concat(prediction_frames, axis=1)
        if prediction_frames
        else pd.DataFrame()
    )
    predictions_frame = predictions_frame.loc[:, ~predictions_frame.columns.duplicated()]
    return metrics_frame, predictions_frame
