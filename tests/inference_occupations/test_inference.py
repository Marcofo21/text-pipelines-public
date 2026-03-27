import pandas as pd

from text_pipelines.inference_occupations.inference import (
    build_exact_label_prompt,
    build_occupation_text,
    load_occupation_labels,
    parse_exact_label_answer,
    shortlist_occupation_labels,
)


def test_load_occupation_labels_reads_yaml(tmp_path):
    path = tmp_path / "occupations.yaml"
    path.write_text("occupations:\n  - Koch\n  - Elektroniker\n", encoding="utf-8")

    got = load_occupation_labels(path)

    assert got == ("Koch", "Elektroniker")


def test_shortlist_occupation_labels_prefers_close_titles():
    labels = ("Koch", "Elektroniker für Betriebstechnik/", "Bankkaufmann/Bankkauffrau")

    got = shortlist_occupation_labels(
        "Ausbildung Elektroniker für Betriebstechnik (m/w/d)",
        labels,
        limit=2,
    )

    assert got[0] == "Elektroniker für Betriebstechnik/"
    assert len(got) == 2


def test_build_occupation_text_joins_non_empty_fields():
    row = pd.Series(
        {
            "job_title": "Koch (m/w/d)",
            "job_description": "Zubereitung von Speisen",
            "worker_description": "",
            "benefits": "Jobticket",
        },
    )

    got = build_occupation_text(row)

    assert "Berufstitel: Koch (m/w/d)" in got
    assert "Stellenbeschreibung: Zubereitung von Speisen" in got
    assert "Benefits: Jobticket" in got


def test_build_exact_label_prompt_lists_candidates():
    got = build_exact_label_prompt("Berufstitel: Koch", ["Koch", "Baecker/Baeckerin"])

    assert "1. Koch" in got
    assert "2. Baecker/Baeckerin" in got
    assert "Berufstitel: Koch" in got


def test_parse_exact_label_answer_handles_exact_match():
    got, score = parse_exact_label_answer(
        "Elektroniker für Betriebstechnik/",
        ["Koch", "Elektroniker für Betriebstechnik/"],
    )

    assert got == "Elektroniker für Betriebstechnik/"
    assert score == 1.0


def test_parse_exact_label_answer_handles_numbered_choice():
    got, score = parse_exact_label_answer(
        "2",
        ["Koch", "Bankkaufmann/Bankkauffrau"],
    )

    assert got == "Bankkaufmann/Bankkauffrau"
    assert score == 1.0
