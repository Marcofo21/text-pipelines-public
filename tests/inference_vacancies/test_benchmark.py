import pandas as pd

from text_pipelines.inference_vacancies.benchmark import (
    get_benchmark_models,
    get_gold_columns,
    get_llm_benchmark_models,
    load_legacy_handcoded_flexible_hours,
)
from text_pipelines.inference_vacancies.task_inference import (
    get_classifier_method,
    parse_yes_no_answer,
)


def test_get_gold_columns_finds_annotation_targets():
    data = pd.DataFrame(
        {
            "offers_flexible_hours__gold": [1, 0],
            "offers_flexible_hours__evidence": ["a", "b"],
            "asks_soft_skills__gold": [1, 1],
        },
    )

    got = get_gold_columns(data)

    assert got == ["offers_flexible_hours__gold", "asks_soft_skills__gold"]


def test_load_legacy_handcoded_flexible_hours_maps_old_column(tmp_path):
    path = tmp_path / "handcoded.csv"
    pd.DataFrame(
        {
            "id_vacancy": ["a"],
            "benefits": ["Flexible Arbeitszeiten"],
            "flexible_hours": [1],
        },
    ).to_csv(path, index=False)

    got = load_legacy_handcoded_flexible_hours(path)

    assert "offers_flexible_hours__gold" in got.columns
    assert got.loc[0, "offers_flexible_hours__gold"] == 1


def test_get_benchmark_models_reads_env(monkeypatch):
    monkeypatch.setenv(
        "VACANCY_BENCHMARK_MODELS",
        "model/a, model/b ,model/c",
    )

    got = get_benchmark_models()

    assert got == ("model/a", "model/b", "model/c")


def test_get_llm_benchmark_models_reads_env(monkeypatch):
    monkeypatch.setenv(
        "VACANCY_LLM_BENCHMARK_MODELS",
        "llm/a,llm/b",
    )

    got = get_llm_benchmark_models()

    assert got == ("llm/a", "llm/b")


def test_parse_yes_no_answer_handles_strict_outputs():
    assert parse_yes_no_answer("Yes")[0] == "Yes"
    assert parse_yes_no_answer("No, not mentioned")[0] == "No"
    assert parse_yes_no_answer("Maybe")[0] is None


def test_get_classifier_method_reads_env(monkeypatch):
    monkeypatch.setenv("VACANCY_CLASSIFIER_METHOD", "zero_shot")

    got = get_classifier_method()

    assert got == "zero_shot"
