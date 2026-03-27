import pandas as pd
import pytask
from text_pipelines.config import BLD
from text_pipelines.inference_vacancies.evaluation import validate_binary_frame

def verify_codings_in_dataframe(df: pd.DataFrame) -> list:
    """Return error messages for observations that are not valid binary codings."""
    return validate_binary_frame(df)

def task_verify_vacancy_codings(
        aggregated_codings_path= BLD / "final_output" / "vacancy_codings.arrow",
        produces=BLD / "checks" / "vacancy_codings_verification.txt"
    ):
    """Verify that all vacancy codings are 'Yes' or 'No' with no missing values and write a report with problematic observations."""
    df = pd.read_feather(aggregated_codings_path)
    errors = verify_codings_in_dataframe(df)
    produces.parent.mkdir(parents=True, exist_ok=True)
    with open(produces, "w") as file:
        if errors:
            file.write("Issues found in vacancy codings:\n")
            file.write("\n".join(errors))
        else:
            file.write("All vacancy codings are valid.")
