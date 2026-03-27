"""Inference task for vacancy occupation coding."""

from __future__ import annotations

import os

import pandas as pd
import pytask
import torch
from pytask import task
from transformers import pipeline

from text_pipelines.config import BLD, ROOT, SRC
from text_pipelines.inference_occupations.inference import (
    build_exact_label_prompt,
    build_occupation_text,
    load_occupation_labels,
    parse_exact_label_answer,
    shortlist_occupation_labels,
)

DEFAULT_OCCUPATION_MODEL = "Qwen/Qwen2.5-32B-Instruct"
DEFAULT_SHORTLIST_SIZE = 12
LLM_MAX_NEW_TOKENS = 32
SYSTEM_PROMPT = (
    "You classify German apprenticeship vacancies into one occupation label. "
    "Always answer with exactly one candidate label and nothing else."
)


def get_device() -> int:
    """Return transformers device id."""
    return 0 if torch.cuda.is_available() else -1


def get_shortlist_size() -> int:
    """Return the configured candidate shortlist size."""
    return int(os.environ.get("OCCUPATION_SHORTLIST_SIZE", DEFAULT_SHORTLIST_SIZE))


def load_occupation_classifier(model_id: str | None = None):
    """Load an instruction model for occupation selection."""
    model_id = model_id or os.environ.get("OCCUPATION_LLM_MODEL_ID", DEFAULT_OCCUPATION_MODEL)
    token = os.environ.get("HF_TOKEN")
    model_kwargs = {"torch_dtype": torch.bfloat16} if torch.cuda.is_available() else {}
    return pipeline(
        task="text-generation",
        model=model_id,
        token=token,
        device=get_device(),
        model_kwargs=model_kwargs,
    )


def classify_occupations(
    text_data: pd.DataFrame,
    labels: tuple[str, ...],
    classifier,
) -> pd.DataFrame:
    """Classify vacancy texts into one occupation label from a fuzzy shortlist."""
    predictions: list[str | None] = []
    answer_scores: list[float] = []
    shortlist_labels: list[str] = []
    raw_answers: list[str] = []

    for _, row in text_data.iterrows():
        candidates = shortlist_occupation_labels(
            job_title=str(row.get("job_title", "")),
            labels=labels,
            limit=get_shortlist_size(),
        )
        prompt = build_exact_label_prompt(
            text=build_occupation_text(row),
            candidates=candidates,
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        output = classifier(
            messages,
            max_new_tokens=LLM_MAX_NEW_TOKENS,
            do_sample=False,
            return_full_text=False,
        )
        generated_text = output[0]["generated_text"]
        if isinstance(generated_text, list):
            answer = generated_text[-1]["content"]
        else:
            answer = str(generated_text)
        prediction, score = parse_exact_label_answer(answer, candidates)
        predictions.append(prediction)
        answer_scores.append(score)
        shortlist_labels.append(" || ".join(candidates))
        raw_answers.append(answer)

    result = pd.DataFrame(
        {
            "predicted_occupation": pd.Series(predictions, index=text_data.index),
            "predicted_occupation__score": pd.Series(answer_scores, index=text_data.index),
            "predicted_occupation__shortlist": pd.Series(shortlist_labels, index=text_data.index),
            "predicted_occupation__raw_answer": pd.Series(raw_answers, index=text_data.index),
        },
    )
    if "id_vacancy" in text_data.columns:
        result.insert(0, "id_vacancy", text_data["id_vacancy"])
    return result


@task
@pytask.mark.persist
def task_make_occupation_codings(
    text_data_path=SRC / "data" / "vacancies" / "all_texts.arrow",
    labels_path=ROOT / "public_assets" / "occupations_list.yaml",
    produces=BLD / "coded_vacancies" / "predicted_occupations.arrow",
):
    """Create one predicted occupation label for each vacancy."""
    text_data = pd.read_feather(text_data_path)
    labels = load_occupation_labels(labels_path)
    classifier = load_occupation_classifier()
    coded_text_data = classify_occupations(text_data=text_data, labels=labels, classifier=classifier)
    produces.parent.mkdir(parents=True, exist_ok=True)
    coded_text_data.to_feather(produces)
