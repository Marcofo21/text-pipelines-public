import pandas as pd

from text_pipelines.inference_vacancies.evaluation import (
    normalize_binary_label,
    summarize_binary_predictions,
    validate_binary_frame,
)


def test_normalize_binary_label_handles_common_values():
    assert normalize_binary_label("Yes") == 1
    assert normalize_binary_label("nein") == 0
    assert normalize_binary_label(True) == 1
    assert normalize_binary_label(0) == 0
    assert normalize_binary_label("maybe") is None


def test_summarize_binary_predictions_scores_valid_rows_only():
    got = summarize_binary_predictions(
        gold=[1, 0, 1, None],
        predicted=["yes", "no", "no", "unknown"],
    )

    assert got["n_scored"] == 3.0
    assert got["coverage"] == 0.75
    assert round(got["accuracy"], 4) == 0.6667
    assert got["precision"] == 1.0
    assert got["recall"] == 0.5


def test_validate_binary_frame_flags_invalid_values():
    data = pd.DataFrame({"a": [1, 0], "b": ["Yes", "maybe"]})

    got = validate_binary_frame(data)

    assert len(got) == 1
    assert "maybe" in got[0]
