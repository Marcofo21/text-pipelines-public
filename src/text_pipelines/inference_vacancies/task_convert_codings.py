import pandas as pd
import pytask
from text_pipelines.config import BLD
from text_pipelines.inference_vacancies.evaluation import normalize_binary_label
from text_pipelines.inference_vacancies.label_schema import VACANCY_LABELS, VACANCY_LABEL_KEYS

def task_aggregate_vacancy_codings(
    vacancy_codings_paths=[
        BLD / "coded_vacancies" / f"vacancy_codings_{label.key}.arrow"
        for label in VACANCY_LABELS
    ],
    produces=BLD / "final_output" / "vacancy_codings.arrow",
):
    """ Process outputs for coding benefits in vacancies and merge them. """
    vacancy_codings = [pd.read_feather(path) for path in vacancy_codings_paths]
    merged_data = pd.concat(vacancy_codings, axis=1)
    for column in VACANCY_LABEL_KEYS:
        merged_data[column] = merged_data[column].map(codings_to_dummies).astype("Int64")
    produces.parent.mkdir(parents=True, exist_ok=True)
    merged_data.to_feather(produces)

def codings_to_dummies(string):
    """ Convert codings to 0/1 dummy with 1 equal to Yes and 0 to No. """
    value = normalize_binary_label(string)
    if value is None:
        raise ValueError(f"No binary coding found in value: {string}")
    return value
