"""Utilities for manual annotation of vacancy labels."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from text_pipelines.inference_vacancies.label_schema import VacancyLabel


BASE_ANNOTATION_COLUMNS = [
    "id_vacancy",
    "job_title",
    "job_description",
    "worker_description",
    "benefits",
]


def build_model_input(data: pd.DataFrame, text_columns: tuple[str, ...]) -> pd.Series:
    """Combine relevant text columns into one model input string."""
    existing_columns = [column for column in text_columns if column in data.columns]
    if not existing_columns:
        return pd.Series("", index=data.index, dtype="object")

    combined = (
        data[existing_columns]
        .fillna("")
        .astype(str)
        .apply(lambda row: "\n\n".join(value.strip() for value in row if value.strip()), axis=1)
    )
    return combined.str.strip()


def build_annotation_frame(
    data: pd.DataFrame,
    labels: tuple[VacancyLabel, ...],
    sample_size: int,
    seed: int = 0,
) -> pd.DataFrame:
    """Build a reproducible annotation sample with blank coding columns."""
    available_columns = [column for column in BASE_ANNOTATION_COLUMNS if column in data.columns]
    annotation_frame = data.loc[:, available_columns].copy()
    if "id_vacancy" not in annotation_frame.columns:
        annotation_frame.insert(0, "id_vacancy", data.index.astype(str))

    annotation_frame["combined_text"] = build_model_input(
        data,
        ("job_description", "worker_description", "benefits"),
    )
    annotation_frame = annotation_frame.loc[annotation_frame["combined_text"] != ""]
    sample_n = min(sample_size, len(annotation_frame))
    annotation_frame = annotation_frame.sample(n=sample_n, random_state=seed).reset_index(drop=True)

    for label in labels:
        annotation_frame[f"{label.key}__gold"] = pd.Series(pd.NA, index=annotation_frame.index, dtype="Int64")
        annotation_frame[f"{label.key}__evidence"] = ""

    annotation_frame["annotation_notes"] = ""
    return annotation_frame


def build_annotation_codebook(labels: tuple[VacancyLabel, ...]) -> str:
    """Build a short markdown codebook for manual coding."""
    lines = [
        "# Vacancy annotation codebook",
        "",
        "Code each `__gold` column as `1` if the posting clearly contains the label and `0` otherwise.",
        "Use the matching `__evidence` column for a short supporting quote or phrase.",
        "If the text is ambiguous, default to `0` and explain in `annotation_notes`.",
        "",
    ]
    for label in labels:
        lines.extend(
            [
                f"## {label.key}",
                f"- Display name: {label.display_name}",
                f"- Type: {label.kind}",
                f"- Coding note: {label.coding_note}",
                f"- Positive hypothesis: {label.positive_hypothesis}",
                "",
            ],
        )
    return "\n".join(lines)


def write_annotation_materials(
    data: pd.DataFrame,
    labels: tuple[VacancyLabel, ...],
    sample_size: int,
    sample_path: Path,
    codebook_path: Path,
    seed: int = 0,
) -> None:
    """Write annotation sample and codebook to disk."""
    annotation_frame = build_annotation_frame(
        data=data,
        labels=labels,
        sample_size=sample_size,
        seed=seed,
    )
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    codebook_path.parent.mkdir(parents=True, exist_ok=True)
    annotation_frame.to_csv(sample_path, index=False)
    codebook_path.write_text(build_annotation_codebook(labels), encoding="utf-8")
