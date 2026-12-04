"""Search terms per condition, and which outcome each condition is modelled against.

DataForSEO rejects these characters in keywords: < > | " - + = ~ ! : * ( ) [ ] { }
so terms avoid hyphens (e.g. "covid symptoms", not "covid-19 symptoms").
"""
from __future__ import annotations

from dataclasses import dataclass, field

FORBIDDEN = set('<>|"-+=~!:*()[]{}')


@dataclass(frozen=True)
class Condition:
    key: str
    label: str
    terms: tuple[str, ...]
    # Model 1: weekly outcome columns in the state-week outcome table
    weekly_targets: tuple[str, ...] = ()
    # Model 2: PLACES measure id (state prevalence)
    places_measure: str | None = None
    # Model 3: Medicare inpatient DRG codes
    drgs: tuple[int, ...] = field(default=())


CONDITIONS: tuple[Condition, ...] = (
    # --- Respiratory, weekly (Model 1) ---
    Condition("flu", "Influenza",
              ("flu symptoms", "influenza", "flu test", "tamiflu", "fever"),
              weekly_targets=("nhsn_flu_adm_per100k", "nssp_pct_flu")),
    Condition("covid", "COVID-19",
              ("covid symptoms", "covid test", "paxlovid", "loss of taste", "covid"),
              weekly_targets=("nhsn_covid_adm_per100k", "nssp_pct_covid")),
    Condition("rsv", "RSV",
              ("rsv", "rsv symptoms", "bronchiolitis", "rsv vaccine"),
              weekly_targets=("nhsn_rsv_adm_per100k", "nssp_pct_rsv")),
    Condition("pneumonia", "Pneumonia",
              ("pneumonia", "pneumonia symptoms", "walking pneumonia"),
              drgs=(193, 194, 195)),
    Condition("resp_general", "General respiratory symptoms",
              ("cough", "sore throat", "shortness of breath", "urgent care near me"),
              weekly_targets=("nssp_pct_combined",)),
    # --- Chronic (Model 2) ---
    Condition("diabetes", "Diabetes", ("diabetes", "a1c", "metformin", "blood sugar"),
              places_measure="DIABETES"),
    Condition("copd", "COPD", ("copd", "inhaler", "emphysema", "oxygen concentrator"),
              places_measure="COPD", drgs=(190, 191, 192)),
    Condition("chd", "Coronary heart disease", ("chest pain", "angina", "cardiologist", "heart disease"),
              places_measure="CHD"),
    Condition("ami", "Heart attack", ("heart attack symptoms", "heart attack"),
              drgs=(280, 281, 282)),
    Condition("heart_failure", "Heart failure", ("heart failure", "congestive heart failure", "swollen ankles"),
              drgs=(291, 292, 293)),
    Condition("stroke", "Stroke", ("stroke symptoms", "stroke", "mini stroke"),
              places_measure="STROKE", drgs=(64, 65, 66)),
    Condition("hypertension", "High blood pressure", ("high blood pressure", "blood pressure", "lisinopril"),
              places_measure="BPHIGH"),
    Condition("obesity", "Obesity", ("weight loss", "ozempic", "bmi calculator"),
              places_measure="OBESITY"),
    Condition("depression", "Depression", ("depression", "anxiety", "therapist near me"),
              places_measure="DEPRESSION"),
    Condition("asthma", "Asthma", ("asthma", "albuterol", "asthma attack"),
              places_measure="CASTHMA"),
    Condition("smoking", "Smoking", ("quit smoking", "nicotine patch", "vape"),
              places_measure="CSMOKING"),
    Condition("sepsis", "Sepsis", ("sepsis", "sepsis symptoms", "blood infection"),
              drgs=(871, 872)),
)

CONDITION_BY_KEY = {c.key: c for c in CONDITIONS}


def all_terms() -> list[str]:
    seen: dict[str, None] = {}
    for c in CONDITIONS:
        for t in c.terms:
            seen.setdefault(t, None)
    return list(seen)


def weekly_terms() -> list[str]:
    """Terms pulled as weekly per-state time series (Model 1)."""
    seen: dict[str, None] = {}
    for c in CONDITIONS:
        if c.weekly_targets or c.key == "pneumonia":
            for t in c.terms:
                seen.setdefault(t, None)
    return list(seen)


def validate() -> None:
    for t in all_terms():
        bad = FORBIDDEN & set(t)
        if bad or not (2 <= len(t) <= 100):
            raise ValueError(f"Invalid DataForSEO keyword {t!r}: {bad or 'length'}")


validate()
