"""Build an evidence-backed first-pass coding file for explicit offer labels."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


EXPLICIT_LABEL_PATTERNS: dict[str, tuple[str, ...]] = {
    "offers_employment_guarantee": (
        r"\bübernahme(?:garantie|quote|chance|chancen|option)?\b",
        r"\bübernahme nach (?:der|erfolgreicher) ausbildung\b",
    ),
    "offers_training_cost_support": (
        r"\bkostenübernahme\b",
        r"\bübernahme der kosten\b",
        r"\bschul- und fachbücher\b",
        r"\bschulbücher\b",
        r"\blehrmittelzuschuss\b",
        r"\b1\.000 ?€ zum führerschein\b",
        r"\bübernahme lkw-/ anhänger-führerschein\b",
        r"\barbeitskleidung\b",
    ),
    "offers_transit_support": (
        r"\bdeutschlandticket\b",
        r"\böpnv\b",
        r"\bjobrad\b",
        r"\bbikeleasing\b",
        r"\bdienstfahrrad\b",
        r"\bfahrtkosten(?:zuschuss|pauschale|erstattung)?\b",
        r"\bmonats-busticket\b",
        r"\bjobticket\b",
        r"\bfirmenticket\b",
        r"\bvvs firmenticket\b",
        r"\bfahrkarte\b",
        r"\btankgutscheinkarte\b",
        r"\btankkarte\b",
    ),
    "offers_further_education": (
        r"\bweiterbildungs?möglichkeiten\b",
        r"\bweiterentwicklungsmöglichkeiten\b",
        r"\bfort- und weiterbildung\b",
        r"\bfortbildungsmöglichkeiten\b",
        r"\bseminare\b",
        r"\bschulungen\b",
        r"\bcoaching\b",
        r"\bsprachkurse\b",
        r"\bfachseminare\b",
        r"\bentwicklungsmöglichkeiten\b",
        r"\bwer[k]?sunterricht\b",
        r"\bförderunterricht\b",
        r"\bausbildungsprogramm\b",
        r"\bentwicklungsgespräche\b",
    ),
    "offers_company_events": (
        r"\bfirmenevents\b",
        r"\bbetriebsfeiern\b",
        r"\bsommerfest\b",
        r"\bweihnachtsfeier\b",
        r"\bteambuilding-?events\b",
        r"\bteam- und azubievents\b",
        r"\bazubi-ausflüge\b",
        r"\bazubi-frei[- ]?zeiten\b",
        r"\bausbildungsevents\b",
        r"\bstammtisch\b",
        r"\bworkshop[s]?\b",
        r"\bgemeinsame aktivitäten\b",
        r"\bgemeinsame ausflüge\b",
        r"\bevents\b",
    ),
    "offers_company_devices": (
        r"\btablet\b",
        r"\bipad\b",
        r"\blaptop[s]?\b",
        r"\bnotebook\b",
        r"\bgeschäftshandy\b",
        r"\barbeitsausstattung\b",
        r"\bmobile arbeitsgeräte\b",
        r"\barbeiten mit apple\b",
        r"\bmoderne technische ausstattung\b",
    ),
    "offers_housing_or_relocation": (
        r"\bwohnkostenzuschuss\b",
        r"\bunterkunft\b",
        r"\bunterbringung\b",
        r"\bumzug\b",
        r"\bwohnheim\b",
    ),
    "offers_bonus_pay": (
        r"\bsonderzahlungen\b",
        r"\bweihnachtsgeld\b",
        r"\burlaubsgeld\b",
        r"\bjahressonderzahlung\b",
        r"\bjahresprämie\b",
        r"\bbonus(?:programm|system)?\b",
        r"\bprämie(?:n|nsystem)?\b",
        r"\bgratifikationen\b",
        r"\bzuschläge\b",
    ),
    "offers_childcare_support": (
        r"\bkleinstkindern\b",
        r"\bkinderbetreuung\b",
        r"\bkita\b",
        r"\bbetreuung von kleinstkindern\b",
    ),
    "offers_retirement_benefits": (
        r"\bbetriebliche altersvorsorge\b",
        r"\bvermögenswirksame leistungen\b",
        r"\bvorsorgeleistungen\b",
    ),
    "offers_exam_support": (
        r"\bprüfungsvorbereitung\b",
        r"\bprüfungsvorbereitungskurse\b",
        r"\bvorbereitung auf deine abschlussprüfung\b",
        r"\bförderunterricht\b",
        r"\bwerksunterricht\b",
    ),
}

EXPLICIT_LABEL_KEYS: tuple[str, ...] = (
    "offers_flexible_hours",
    *EXPLICIT_LABEL_PATTERNS.keys(),
)


def find_matching_line(text: str, patterns: tuple[str, ...]) -> str:
    """Return the first matching line for any explicit pattern."""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        for pattern in patterns:
            if re.search(pattern, line, flags=re.IGNORECASE):
                return line
    return ""


def build_explicit_label_first_pass(input_path: Path, output_path: Path) -> None:
    """Create a transparent first-pass coding file for explicit offer labels."""
    data = pd.read_csv(input_path)
    combined_text = (
        data[["job_description", "benefits"]]
        .fillna("")
        .astype(str)
        .apply(lambda row: "\n".join(value for value in row if value), axis=1)
    )

    output = data.loc[
        :,
        ["id_vacancy", "job_title", "job_description", "worker_description", "benefits"],
    ].copy()

    output["offers_flexible_hours__gold"] = data["flexible_hours"].astype("Int64")
    output["offers_flexible_hours__evidence"] = combined_text.map(
        lambda text: find_matching_line(
            text,
            (
                r"\bflexible arbeitszeiten\b",
                r"\bflexible arbeitszeit\b",
                r"\bgleitzeit(?:modell)?\b",
                r"\bvertrauensarbeitszeit\b",
                r"\bflexibles arbeiten\b",
            ),
        ),
    )

    for label_key, patterns in EXPLICIT_LABEL_PATTERNS.items():
        evidence = combined_text.map(lambda text: find_matching_line(text, patterns))
        output[f"{label_key}__gold"] = evidence.ne("").astype("Int64")
        output[f"{label_key}__evidence"] = evidence

    output["coding_source"] = "assistant_first_pass_explicit_evidence"
    output["annotation_notes"] = ""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
