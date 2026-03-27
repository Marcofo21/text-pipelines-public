"""Label schema for vacancy inference."""

from dataclasses import dataclass
from typing import Literal

LabelKind = Literal["offer", "ask"]


@dataclass(frozen=True, slots=True)
class VacancyLabel:
    """Metadata for one vacancy classification target.

    Args:
        key: Stable column name used in outputs.
        display_name: Human-readable name for the label.
        kind: Whether the posting offers or asks for something.
        positive_hypothesis: Hypothesis used for zero-shot classification.
        negative_hypothesis: Negative hypothesis used for zero-shot classification.
        text_columns: Input columns relevant for this label.
        coding_note: Short note for human coders.
    """

    key: str
    display_name: str
    kind: LabelKind
    positive_hypothesis: str
    negative_hypothesis: str
    text_columns: tuple[str, ...]
    coding_note: str


OFFER_LABELS: tuple[VacancyLabel, ...] = (
    VacancyLabel(
        key="offers_flexible_hours",
        display_name="Flexible working hours",
        kind="offer",
        positive_hypothesis="Die Stellenanzeige bietet flexible Arbeitszeiten an.",
        negative_hypothesis="Die Stellenanzeige bietet keine flexiblen Arbeitszeiten an.",
        text_columns=("job_description", "benefits"),
        coding_note="Code 1 only if the posting explicitly mentions flexible or adjustable working time.",
    ),
    VacancyLabel(
        key="offers_supportive_environment",
        display_name="Supportive work environment",
        kind="offer",
        positive_hypothesis="Die Stellenanzeige bietet ein familiäres oder unterstützendes Arbeitsumfeld an.",
        negative_hypothesis="Die Stellenanzeige bietet kein familiäres oder unterstützendes Arbeitsumfeld an.",
        text_columns=("job_description", "benefits"),
        coding_note="Includes team culture, mentoring, or close support by trainers.",
    ),
    VacancyLabel(
        key="offers_employment_guarantee",
        display_name="Good chances of staying after training",
        kind="offer",
        positive_hypothesis="Die Stellenanzeige bietet gute Übernahmechancen nach der Ausbildung an.",
        negative_hypothesis="Die Stellenanzeige bietet keine guten Übernahmechancen nach der Ausbildung an.",
        text_columns=("job_description", "benefits"),
        coding_note="Use when the posting promises takeover or strong retention chances after training.",
    ),
    VacancyLabel(
        key="offers_training_cost_support",
        display_name="Support for training costs",
        kind="offer",
        positive_hypothesis="Die Stellenanzeige bietet finanzielle Unterstützung für Ausbildungskosten an.",
        negative_hypothesis="Die Stellenanzeige bietet keine finanzielle Unterstützung für Ausbildungskosten an.",
        text_columns=("job_description", "benefits"),
        coding_note="Includes paying for books, clothing, exams, or related training expenses.",
    ),
    VacancyLabel(
        key="offers_varied_work",
        display_name="Varied work environment",
        kind="offer",
        positive_hypothesis="Die Stellenanzeige bietet abwechslungsreiche Aufgaben oder Einsatzbereiche an.",
        negative_hypothesis="Die Stellenanzeige bietet keine abwechslungsreichen Aufgaben oder Einsatzbereiche an.",
        text_columns=("job_description", "benefits"),
        coding_note="Use for explicit variation in tasks, departments, or work setting.",
    ),
    VacancyLabel(
        key="offers_transit_support",
        display_name="Transport support",
        kind="offer",
        positive_hypothesis="Die Stellenanzeige bietet Unterstützung für den Arbeitsweg oder den öffentlichen Nahverkehr an.",
        negative_hypothesis="Die Stellenanzeige bietet keine Unterstützung für den Arbeitsweg oder den öffentlichen Nahverkehr an.",
        text_columns=("job_description", "benefits"),
        coding_note="Includes job ticket, public transport subsidy, or bike leasing.",
    ),
    VacancyLabel(
        key="offers_further_education",
        display_name="Further education and training",
        kind="offer",
        positive_hypothesis="Die Stellenanzeige bietet Weiterbildungs- oder Entwicklungsmöglichkeiten an.",
        negative_hypothesis="Die Stellenanzeige bietet keine Weiterbildungs- oder Entwicklungsmöglichkeiten an.",
        text_columns=("job_description", "benefits"),
        coding_note="Includes seminars, workshops, courses, and structured development support.",
    ),
    VacancyLabel(
        key="offers_company_events",
        display_name="Company events",
        kind="offer",
        positive_hypothesis="Die Stellenanzeige bietet Team- oder Firmenevents an.",
        negative_hypothesis="Die Stellenanzeige bietet keine Team- oder Firmenevents an.",
        text_columns=("job_description", "benefits"),
        coding_note="Includes team workshops, parties, trainee weekends, and similar events.",
    ),
    VacancyLabel(
        key="offers_company_devices",
        display_name="Company-provided devices",
        kind="offer",
        positive_hypothesis="Die Stellenanzeige bietet technische Arbeitsmittel oder Geräte an.",
        negative_hypothesis="Die Stellenanzeige bietet keine technischen Arbeitsmittel oder Geräte an.",
        text_columns=("job_description", "benefits"),
        coding_note="Use for tablets, laptops, phones, or comparable equipment.",
    ),
    VacancyLabel(
        key="offers_housing_or_relocation",
        display_name="Housing or relocation assistance",
        kind="offer",
        positive_hypothesis="Die Stellenanzeige bietet Unterstützung bei Wohnen oder Umzug an.",
        negative_hypothesis="Die Stellenanzeige bietet keine Unterstützung bei Wohnen oder Umzug an.",
        text_columns=("job_description", "benefits"),
        coding_note="Includes housing help, relocation support, or temporary accommodation.",
    ),
    VacancyLabel(
        key="offers_sustainability",
        display_name="Social responsibility or sustainability",
        kind="offer",
        positive_hypothesis="Die Stellenanzeige betont soziale Verantwortung oder Nachhaltigkeit als Vorteil.",
        negative_hypothesis="Die Stellenanzeige betont soziale Verantwortung oder Nachhaltigkeit nicht als Vorteil.",
        text_columns=("job_description", "benefits"),
        coding_note="Use only when sustainability or social responsibility is presented as part of the offer.",
    ),
    VacancyLabel(
        key="offers_bonus_pay",
        display_name="Bonuses or extra pay",
        kind="offer",
        positive_hypothesis="Die Stellenanzeige bietet Bonuszahlungen oder zusätzliche Vergütung an.",
        negative_hypothesis="Die Stellenanzeige bietet keine Bonuszahlungen oder zusätzliche Vergütung an.",
        text_columns=("job_description", "benefits"),
        coding_note="Includes bonuses, special pay, or performance-linked extra compensation.",
    ),
    VacancyLabel(
        key="offers_childcare_support",
        display_name="Childcare support",
        kind="offer",
        positive_hypothesis="Die Stellenanzeige bietet Unterstützung bei Kinderbetreuung an.",
        negative_hypothesis="Die Stellenanzeige bietet keine Unterstützung bei Kinderbetreuung an.",
        text_columns=("job_description", "benefits"),
        coding_note="Use for childcare on site or subsidies for childcare.",
    ),
    VacancyLabel(
        key="offers_retirement_benefits",
        display_name="Retirement or pension benefits",
        kind="offer",
        positive_hypothesis="Die Stellenanzeige bietet betriebliche Altersvorsorge oder ähnliche Vorsorgeleistungen an.",
        negative_hypothesis="Die Stellenanzeige bietet keine betriebliche Altersvorsorge oder ähnliche Vorsorgeleistungen an.",
        text_columns=("job_description", "benefits"),
        coding_note="Use for pension contributions, retirement plans, or equivalent benefits.",
    ),
    VacancyLabel(
        key="offers_exam_support",
        display_name="Exam preparation support",
        kind="offer",
        positive_hypothesis="Die Stellenanzeige bietet Unterstützung bei Prüfungsvorbereitung an.",
        negative_hypothesis="Die Stellenanzeige bietet keine Unterstützung bei Prüfungsvorbereitung an.",
        text_columns=("job_description", "benefits"),
        coding_note="Includes exam prep, tutoring, or dedicated preparation support.",
    ),
)

ASK_LABELS: tuple[VacancyLabel, ...] = (
    VacancyLabel(
        key="asks_soft_skills",
        display_name="Soft skills",
        kind="ask",
        positive_hypothesis="Die Stellenanzeige verlangt soziale oder kommunikative Kompetenzen.",
        negative_hypothesis="Die Stellenanzeige verlangt keine sozialen oder kommunikativen Kompetenzen.",
        text_columns=("worker_description", "job_description"),
        coding_note="Includes teamwork, communication, friendliness, reliability, or similar soft skills.",
    ),
    VacancyLabel(
        key="asks_interest_and_enthusiasm",
        display_name="Interest and enthusiasm",
        kind="ask",
        positive_hypothesis="Die Stellenanzeige verlangt Interesse, Motivation oder Begeisterung.",
        negative_hypothesis="Die Stellenanzeige verlangt kein Interesse, keine Motivation oder Begeisterung.",
        text_columns=("worker_description", "job_description"),
        coding_note="Use for enthusiasm, willingness to learn, curiosity, or motivation.",
    ),
    VacancyLabel(
        key="asks_performance_orientation",
        display_name="Performance orientation",
        kind="ask",
        positive_hypothesis="Die Stellenanzeige verlangt Leistungsbereitschaft oder hohe Einsatzbereitschaft.",
        negative_hypothesis="Die Stellenanzeige verlangt keine Leistungsbereitschaft oder hohe Einsatzbereitschaft.",
        text_columns=("worker_description", "job_description"),
        coding_note="Use when effort, drive, or performance orientation is explicitly requested.",
    ),
    VacancyLabel(
        key="asks_reasoning_skill",
        display_name="Cognitive and abstract reasoning",
        kind="ask",
        positive_hypothesis="Die Stellenanzeige verlangt kognitive, analytische oder abstrakte Denkfähigkeiten.",
        negative_hypothesis="Die Stellenanzeige verlangt keine kognitiven, analytischen oder abstrakten Denkfähigkeiten.",
        text_columns=("worker_description", "job_description"),
        coding_note="Use for analytical thinking, logical reasoning, or abstract problem solving.",
    ),
    VacancyLabel(
        key="asks_technical_understanding",
        display_name="Technical understanding",
        kind="ask",
        positive_hypothesis="Die Stellenanzeige verlangt technisches Verständnis.",
        negative_hypothesis="Die Stellenanzeige verlangt kein technisches Verständnis.",
        text_columns=("worker_description", "job_description"),
        coding_note="Use for explicit technical understanding, technical interest, or mechanical aptitude.",
    ),
    VacancyLabel(
        key="asks_mittlere_reife",
        display_name="Mittlere Reife",
        kind="ask",
        positive_hypothesis="Die Stellenanzeige verlangt mindestens Mittlere Reife.",
        negative_hypothesis="Die Stellenanzeige verlangt nicht mindestens Mittlere Reife.",
        text_columns=("worker_description", "job_description"),
        coding_note="Use when the posting explicitly requires Mittlere Reife or equivalent wording.",
    ),
    VacancyLabel(
        key="asks_abitur",
        display_name="Abitur",
        kind="ask",
        positive_hypothesis="Die Stellenanzeige verlangt Abitur oder allgemeine Hochschulreife.",
        negative_hypothesis="Die Stellenanzeige verlangt kein Abitur oder keine allgemeine Hochschulreife.",
        text_columns=("worker_description", "job_description"),
        coding_note="Use only for explicit Abitur or allgemeine Hochschulreife.",
    ),
    VacancyLabel(
        key="asks_fachabitur",
        display_name="Fachabitur",
        kind="ask",
        positive_hypothesis="Die Stellenanzeige verlangt Fachabitur oder fachgebundene Hochschulreife.",
        negative_hypothesis="Die Stellenanzeige verlangt kein Fachabitur oder keine fachgebundene Hochschulreife.",
        text_columns=("worker_description", "job_description"),
        coding_note="Use only for explicit Fachabitur or fachgebundene Hochschulreife.",
    ),
    VacancyLabel(
        key="asks_realschulabschluss",
        display_name="Realschulabschluss",
        kind="ask",
        positive_hypothesis="Die Stellenanzeige verlangt Realschulabschluss.",
        negative_hypothesis="Die Stellenanzeige verlangt keinen Realschulabschluss.",
        text_columns=("worker_description", "job_description"),
        coding_note="Use only for explicit Realschulabschluss.",
    ),
)

VACANCY_LABELS: tuple[VacancyLabel, ...] = OFFER_LABELS + ASK_LABELS
VACANCY_LABEL_KEYS: tuple[str, ...] = tuple(label.key for label in VACANCY_LABELS)


def get_label(key: str) -> VacancyLabel:
    """Return label metadata for a stable label key."""
    return next(label for label in VACANCY_LABELS if label.key == key)
