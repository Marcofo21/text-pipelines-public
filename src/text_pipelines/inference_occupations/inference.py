"""Helpers for occupation inference."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
import yaml


DEFAULT_SHORTLIST_SIZE = 12
DEFAULT_PARSE_THRESHOLD = 0.7


def normalize_occupation_text(text: str | None) -> str:
    """Normalize occupation text for matching."""
    if text is None:
        return ""
    normalized = str(text).strip().lower()
    normalized = normalized.replace("–", "-").replace("—", "-")
    normalized = normalized.replace("(m/w/d)", " ")
    normalized = normalized.replace("(m/w/x)", " ")
    normalized = normalized.replace("(gn)", " ")
    normalized = normalized.replace(":", " ")
    normalized = normalized.replace("/", " / ")
    normalized = re.sub(r"\bzum\b|\bzur\b|\bfür\b|\bin\b", " ", normalized)
    normalized = re.sub(r"[^0-9a-zA-Zäöüß/\-\s]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def load_occupation_labels(path: Path) -> tuple[str, ...]:
    """Load occupation labels from a YAML file."""
    with path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file)
    return tuple(data["occupations"])


def score_candidate_label(job_title: str, label: str) -> float:
    """Return a fuzzy similarity score between a title and label."""
    normalized_title = normalize_occupation_text(job_title)
    normalized_label = normalize_occupation_text(label)
    if not normalized_title or not normalized_label:
        return 0.0
    title_tokens = set(normalized_title.split())
    label_tokens = set(normalized_label.split())
    overlap = len(title_tokens & label_tokens) / max(len(label_tokens), 1)
    ratio = SequenceMatcher(None, normalized_title, normalized_label).ratio()
    prefix_bonus = float(normalized_title.startswith(normalized_label[:10]))
    return (0.55 * ratio) + (0.4 * overlap) + (0.05 * prefix_bonus)


def shortlist_occupation_labels(
    job_title: str,
    labels: tuple[str, ...],
    limit: int = DEFAULT_SHORTLIST_SIZE,
) -> list[str]:
    """Return the top candidate occupation labels for a job title."""
    scored = sorted(
        ((label, score_candidate_label(job_title, label)) for label in labels),
        key=lambda item: (-item[1], item[0]),
    )
    return [label for label, _score in scored[:limit]]


def build_occupation_text(row: pd.Series) -> str:
    """Build a compact vacancy text for occupation classification."""
    fields = [
        ("Berufstitel", row.get("job_title", "")),
        ("Stellenbeschreibung", row.get("job_description", "")),
        ("Anforderungen", row.get("worker_description", "")),
        ("Benefits", row.get("benefits", "")),
    ]
    parts = [f"{name}: {value}".strip() for name, value in fields if str(value).strip()]
    return "\n".join(parts)


def build_exact_label_prompt(text: str, candidates: list[str]) -> str:
    """Build a constrained prompt that asks for one exact candidate label."""
    options = "\n".join(f"{index}. {label}" for index, label in enumerate(candidates, start=1))
    return (
        "Ordne die Stellenanzeige genau einem Ausbildungsberuf zu.\n"
        "Wähle genau eine Option aus der Liste.\n"
        "Antworte nur mit dem exakten Labeltext, ohne Zusatz.\n\n"
        f"Optionen:\n{options}\n\n"
        f"Stellenanzeige:\n{text}"
    )


def parse_exact_label_answer(
    answer: str,
    candidates: list[str],
    threshold: float = DEFAULT_PARSE_THRESHOLD,
) -> tuple[str | None, float]:
    """Parse a model answer back to one exact candidate label."""
    normalized_answer = normalize_occupation_text(answer)
    if not normalized_answer:
        return None, 0.0

    candidate_map = {normalize_occupation_text(candidate): candidate for candidate in candidates}
    if normalized_answer in candidate_map:
        return candidate_map[normalized_answer], 1.0

    numbered_match = re.match(r"^\s*(\d+)\s*[\).:-]?\s*", answer)
    if numbered_match:
        index = int(numbered_match.group(1)) - 1
        if 0 <= index < len(candidates):
            return candidates[index], 1.0

    scored = sorted(
        (
            (
                candidate,
                SequenceMatcher(
                    None,
                    normalized_answer,
                    normalize_occupation_text(candidate),
                ).ratio(),
            )
            for candidate in candidates
        ),
        key=lambda item: (-item[1], item[0]),
    )
    best_candidate, best_score = scored[0]
    if best_score >= threshold:
        return best_candidate, float(best_score)
    return None, 0.0
