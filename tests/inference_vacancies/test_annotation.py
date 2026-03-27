import pandas as pd

from text_pipelines.inference_vacancies.annotation import (
    build_annotation_codebook,
    build_annotation_frame,
    build_model_input,
)
from text_pipelines.inference_vacancies.label_schema import OFFER_LABELS


def test_build_model_input_joins_non_empty_fields():
    data = pd.DataFrame(
        {
            "job_description": ["alpha", ""],
            "benefits": ["beta", "gamma"],
        },
    )

    got = build_model_input(data, ("job_description", "benefits"))

    assert got.tolist() == ["alpha\n\nbeta", "gamma"]


def test_build_annotation_frame_adds_blank_gold_columns():
    data = pd.DataFrame(
        {
            "id_vacancy": ["a", "b"],
            "job_title": ["title a", "title b"],
            "job_description": ["desc a", "desc b"],
            "worker_description": ["worker a", "worker b"],
            "benefits": ["benefit a", "benefit b"],
        },
    )

    got = build_annotation_frame(data, labels=OFFER_LABELS[:2], sample_size=2, seed=0)

    assert len(got) == 2
    assert "combined_text" in got.columns
    assert "offers_flexible_hours__gold" in got.columns
    assert got["offers_flexible_hours__gold"].isna().all()
    assert "offers_supportive_environment__evidence" in got.columns
    assert "annotation_notes" in got.columns


def test_build_annotation_codebook_contains_label_notes():
    codebook = build_annotation_codebook(OFFER_LABELS[:1])

    assert "# Vacancy annotation codebook" in codebook
    assert "offers_flexible_hours" in codebook
    assert "Code each `__gold` column as `1`" in codebook
