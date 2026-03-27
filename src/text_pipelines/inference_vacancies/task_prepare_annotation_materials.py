"""Prepare files for manual coding of vacancies."""

import pandas as pd

from text_pipelines.config import BLD, SRC
from text_pipelines.inference_vacancies.annotation import write_annotation_materials
from text_pipelines.inference_vacancies.label_schema import VACANCY_LABELS

ANNOTATION_SAMPLE_SIZE = 250
ANNOTATION_SEED = 20260326


def task_prepare_vacancy_annotation_materials(
    text_data_path=SRC / "data" / "vacancies" / "all_texts.arrow",
    sample_path=BLD / "annotation" / "vacancy_annotation_sample.csv",
    codebook_path=BLD / "annotation" / "vacancy_annotation_codebook.md",
):
    """Prepare a reproducible sample and codebook for hand coding."""
    text_data = pd.read_feather(text_data_path)
    write_annotation_materials(
        data=text_data,
        labels=VACANCY_LABELS,
        sample_size=ANNOTATION_SAMPLE_SIZE,
        sample_path=sample_path,
        codebook_path=codebook_path,
        seed=ANNOTATION_SEED,
    )
