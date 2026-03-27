"""Inference tasks for structured vacancy coding."""

from __future__ import annotations

import os

import pandas as pd
import pytask
import torch
from pytask import task
from transformers import pipeline

from text_pipelines.config import BLD, SRC
from text_pipelines.inference_vacancies.annotation import build_model_input
from text_pipelines.inference_vacancies.label_schema import VACANCY_LABELS, VacancyLabel

DEFAULT_ZERO_SHOT_MODEL = "MoritzLaurer/ModernBERT-large-zeroshot-v2.0"
DEFAULT_LLM_MODEL = "Qwen/Qwen2.5-32B-Instruct"
DEFAULT_CLASSIFIER_METHOD = "llm"
BATCH_SIZE = 16
LLM_MAX_NEW_TOKENS = 3

SYSTEM_PROMPT = (
    "You classify German job postings. "
    "Answer only Yes or No. "
    "Use Yes only when the text explicitly supports the claim."
)


def get_device() -> int:
    """Return transformers device id."""
    return 0 if torch.cuda.is_available() else -1


def get_classifier_method() -> str:
    """Return the configured production classifier method."""
    return os.environ.get("VACANCY_CLASSIFIER_METHOD", DEFAULT_CLASSIFIER_METHOD).strip().lower()


def load_zero_shot_classifier(model_id: str | None = None):
    """Load the zero-shot pipeline lazily to avoid side effects at import time."""
    model_id = model_id or os.environ.get("VACANCY_ZERO_SHOT_MODEL_ID", DEFAULT_ZERO_SHOT_MODEL)
    token = os.environ.get("HF_TOKEN")
    model_kwargs = {"torch_dtype": torch.bfloat16} if torch.cuda.is_available() else {}
    return pipeline(
        task="zero-shot-classification",
        model=model_id,
        token=token,
        device=get_device(),
        model_kwargs=model_kwargs,
    )


def load_instruction_classifier(model_id: str | None = None):
    """Load an instruction model for strict Yes/No classification."""
    model_id = model_id or os.environ.get("VACANCY_LLM_MODEL_ID", DEFAULT_LLM_MODEL)
    token = os.environ.get("HF_TOKEN")
    model_kwargs = {"torch_dtype": torch.bfloat16} if torch.cuda.is_available() else {}
    return pipeline(
        task="text-generation",
        model=model_id,
        token=token,
        device=get_device(),
        model_kwargs=model_kwargs,
    )


def classify_texts(
    texts: pd.Series,
    label: VacancyLabel,
    classifier,
    batch_size: int = BATCH_SIZE,
) -> pd.Series:
    """Classify a series of texts into Yes or No for one vacancy label."""
    return classify_texts_with_scores(
        texts=texts,
        label=label,
        classifier=classifier,
        batch_size=batch_size,
    )[label.key]


def classify_texts_with_scores(
    texts: pd.Series,
    label: VacancyLabel,
    classifier,
    batch_size: int = BATCH_SIZE,
) -> pd.DataFrame:
    """Classify texts and retain the top-label score."""
    texts = texts.fillna("").astype(str)
    outputs = classifier(
        texts.tolist(),
        candidate_labels=[label.positive_hypothesis, label.negative_hypothesis],
        multi_label=False,
        batch_size=batch_size,
    )
    if isinstance(outputs, dict):
        outputs = [outputs]

    predictions = [
        "Yes" if output["labels"][0] == label.positive_hypothesis else "No"
        for output in outputs
    ]
    scores = [float(output["scores"][0]) for output in outputs]
    return pd.DataFrame(
        {
            label.key: pd.Series(predictions, index=texts.index),
            f"{label.key}__score": pd.Series(scores, index=texts.index),
        },
    )


def build_llm_user_prompt(text: str, label: VacancyLabel) -> str:
    """Build a constrained Yes/No question for a label."""
    claim = label.positive_hypothesis.rstrip(".")
    return (
        f"Beantworte nur mit Yes oder No.\n"
        f"Frage: Trifft folgende Aussage auf die Stellenanzeige zu? {claim}.\n\n"
        f"Stellenanzeige:\n{text}"
    )


def parse_yes_no_answer(answer: str) -> tuple[str | None, float]:
    """Parse a model answer into Yes/No with a coarse confidence score."""
    normalized = answer.strip().lower()
    if normalized.startswith("yes"):
        return "Yes", 1.0
    if normalized.startswith("no"):
        return "No", 1.0
    return None, 0.0


def classify_texts_with_llm(
    texts: pd.Series,
    label: VacancyLabel,
    classifier,
) -> pd.DataFrame:
    """Classify texts with an instruction model under strict Yes/No output."""
    texts = texts.fillna("").astype(str)
    predictions: list[str | None] = []
    scores: list[float] = []

    for text in texts.tolist():
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_llm_user_prompt(text, label)},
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
        parsed_answer, score = parse_yes_no_answer(answer)
        predictions.append(parsed_answer)
        scores.append(score)

    return pd.DataFrame(
        {
            label.key: pd.Series(predictions, index=texts.index),
            f"{label.key}__score": pd.Series(scores, index=texts.index),
        },
    )


def run_label_inference(text_data: pd.DataFrame, label: VacancyLabel) -> pd.DataFrame:
    """Run one label against the vacancy data."""
    model_input = build_model_input(text_data, label.text_columns)
    classifier_method = get_classifier_method()

    if classifier_method == "llm":
        classifier = load_instruction_classifier()
        return classify_texts_with_llm(model_input, label=label, classifier=classifier)
    if classifier_method == "zero_shot":
        classifier = load_zero_shot_classifier()
        return classify_texts_with_scores(model_input, label=label, classifier=classifier)

    raise ValueError(
        f"Unsupported VACANCY_CLASSIFIER_METHOD {classifier_method!r}. "
        "Use 'llm' or 'zero_shot'."
    )


for vacancy_label in VACANCY_LABELS:

    @task(id=f"Make vacancy codings for: {vacancy_label.key}")
    @pytask.mark.persist
    def task_make_vacancy_codings(
        text_data_path=SRC / "data" / "vacancies" / "all_texts.arrow",
        label=vacancy_label,
        produces=BLD / "coded_vacancies" / f"vacancy_codings_{vacancy_label.key}.arrow",
    ):
        text_data = pd.read_feather(text_data_path)
        coded_text_data = run_label_inference(text_data=text_data, label=label)
        produces.parent.mkdir(parents=True, exist_ok=True)
        coded_text_data.to_feather(produces)
