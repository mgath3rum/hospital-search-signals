"""Health topics people search for, and what outcome data (if any) each one can be trained against.

Searches decide which topics the app shows; this catalog says, for each topic:
  queries      the consumer search terms that make up the topic's search index
  group        issue group, used to borrow search effects for topics with no outcome data (Tier 4)
  nssp         Tier 1 at DMA level: CDC NSSP % of ER visits (county data rolled up to DMAs)
  nhsn         Tier 1 at state level: CDC NHSN hospital admissions per 100k
  nndss        Tier 2: CDC NNDSS weekly reported cases (state), with the share of cases hospitalised where known
  drgs         Medicare diagnosis groups giving the topic's baseline hospital volume (hospital-level, yearly)
  season       (peak week of year, amplitude 0..1) of normal search seasonality, used only by the demo generator
"""
from __future__ import annotations

from dataclasses import dataclass, field

GROUPS = {
    "respiratory": "Respiratory",
    "gi": "Stomach & food-borne",
    "infection": "Other infections",
    "cardio": "Heart & stroke",
    "injury": "Injuries",
    "environment": "Heat, cold & environment",
    "mental": "Mental health & substance use",
    "chronic": "Chronic flare-ups",
    "care": "General care-seeking",
}

# Share of reported cases that are hospitalised, from Scallan et al., "Foodborne Illness Acquired in the United
# States - Major Pathogens", Emerging Infectious Diseases 17(1):7-15, 2011 (Table 3). STEC: average of O157 (46.2%)
# and non-O157 (12.8%), since NNDSS reports them together.
HOSP_SHARE = {
    "Salmonellosis (excluding Salmonella Typhi infection and Salmonella Paratyphi infection)": 0.272,
    "Campylobacteriosis": 0.171,
    "Shigellosis": 0.202,
    "Shiga toxin-producing Escherichia coli (STEC)": 0.295,
    "Cryptosporidiosis": 0.250,
    "Cyclosporiasis": 0.065,
    "Giardiasis": 0.088,
    "Hepatitis A, Confirmed": 0.315,
    "Listeriosis, Confirmed": 0.940,
}


@dataclass(frozen=True)
class Topic:
    key: str
    label: str
    group: str
    queries: tuple[str, ...]
    nssp: str | None = None
    nhsn: str | None = None
    nndss: tuple[str, ...] = ()
    drgs: tuple[int, ...] = field(default=())
    season: tuple[int, float] = (4, 0.0)


T = Topic
TOPICS: tuple[Topic, ...] = (
    # --- respiratory
    T("flu", "Flu", "respiratory", ("flu symptoms", "influenza", "flu test", "tamiflu", "fever"),
      nssp="nssp_pct_flu", nhsn="nhsn_flu_adm_per100k", drgs=(193, 194, 195), season=(5, 0.8)),
    T("covid", "COVID-19", "respiratory", ("covid symptoms", "covid test", "paxlovid", "loss of taste"),
      nssp="nssp_pct_covid", nhsn="nhsn_covid_adm_per100k", drgs=(177, 178, 179), season=(2, 0.4)),
    T("rsv", "RSV", "respiratory", ("rsv", "rsv symptoms", "bronchiolitis", "rsv in babies"),
      nssp="nssp_pct_rsv", nhsn="nhsn_rsv_adm_per100k", drgs=(202, 203), season=(51, 0.8)),
    T("resp_general", "Cough, cold & sore throat", "respiratory", ("cough", "sore throat", "chest congestion", "cold medicine"),
      nssp="nssp_pct_combined", season=(3, 0.5)),
    T("pneumonia", "Pneumonia", "respiratory", ("pneumonia", "walking pneumonia", "pneumonia symptoms"),
      nndss=("Invasive pneumococcal disease, all ages, Confirmed",), drgs=(193, 194, 195), season=(4, 0.6)),
    T("whooping_cough", "Whooping cough", "respiratory", ("whooping cough", "pertussis", "cough that won't go away"),
      nndss=("Pertussis",), season=(30, 0.2)),
    T("measles", "Measles", "respiratory", ("measles", "measles symptoms", "measles rash"),
      nndss=("Measles, Indigenous",), season=(15, 0.2)),
    T("asthma", "Asthma attacks", "respiratory", ("asthma attack", "albuterol", "wheezing", "nebulizer"),
      drgs=(202, 203), season=(38, 0.3)),
    T("copd", "COPD flare-ups", "respiratory", ("copd flare", "copd", "oxygen concentrator", "short of breath"),
      drgs=(190, 191, 192), season=(3, 0.3)),
    # --- stomach & food-borne
    T("norovirus", "Norovirus / stomach bug", "gi", ("norovirus", "stomach bug", "stomach flu", "vomiting and diarrhea"),
      drgs=(391, 392), season=(6, 0.6)),
    T("food_poisoning", "Food poisoning", "gi", ("food poisoning", "salmonella", "e coli", "food poisoning symptoms"),
      nndss=("Salmonellosis (excluding Salmonella Typhi infection and Salmonella Paratyphi infection)",
             "Campylobacteriosis", "Shigellosis", "Shiga toxin-producing Escherichia coli (STEC)"),
      drgs=(371, 372, 373), season=(30, 0.5)),
    T("waterborne", "Waterborne parasites", "gi", ("cryptosporidium", "giardia", "parasite diarrhea", "cyclospora"),
      nndss=("Cryptosporidiosis", "Giardiasis", "Cyclosporiasis"), season=(31, 0.6)),
    T("hepatitis_a", "Hepatitis A", "gi", ("hepatitis a", "hepatitis a symptoms", "jaundice"),
      nndss=("Hepatitis A, Confirmed",), season=(30, 0.1)),
    T("listeria", "Listeria", "gi", ("listeria", "listeria outbreak", "listeria symptoms"),
      nndss=("Listeriosis, Confirmed",), season=(30, 0.2)),
    T("appendicitis", "Appendicitis", "gi", ("appendicitis", "appendix pain", "appendicitis symptoms"),
      drgs=(338, 339, 340, 341, 342, 343), season=(26, 0.05)),
    # --- other infections
    T("legionnaires", "Legionnaires' disease", "infection", ("legionnaires disease", "legionella"),
      nndss=("Legionellosis",), season=(32, 0.6)),
    T("west_nile", "West Nile virus", "infection", ("west nile virus", "west nile symptoms", "mosquito bite"),
      nndss=("Arboviral diseases, West Nile virus disease",), season=(34, 0.95)),
    T("chickenpox", "Chickenpox", "infection", ("chickenpox", "varicella", "chickenpox rash"),
      nndss=("Varicella disease",), season=(12, 0.3)),
    T("meningitis", "Meningitis", "infection", ("meningitis", "meningitis symptoms", "stiff neck fever"),
      nndss=("Meningococcal disease, All serogroups", "Haemophilus influenzae, invasive disease, All ages, all serotypes"),
      drgs=(75, 76), season=(8, 0.2)),
    T("mpox", "Mpox", "infection", ("mpox", "monkeypox", "mpox symptoms"), nndss=("Mpox",), season=(28, 0.2)),
    T("valley_fever", "Valley fever", "infection", ("valley fever", "coccidioidomycosis"),
      nndss=("Coccidioidomycosis, Total",), season=(45, 0.4)),
    T("vibrio", "Vibrio (flesh-eating bacteria)", "infection", ("vibrio", "flesh eating bacteria", "vibrio vulnificus"),
      nndss=("Vibriosis (any species of the family Vibrionaceae, other than toxigenic Vibrio cholerae O1 or O139), Confirmed",),
      season=(32, 0.8)),
    T("lyme", "Lyme disease", "infection", ("lyme disease", "tick bite", "bullseye rash"), season=(26, 0.8)),
    T("sepsis", "Sepsis", "infection", ("sepsis", "sepsis symptoms", "blood infection"), drgs=(871, 872), season=(3, 0.15)),
    T("uti", "UTI & kidney infection", "infection", ("uti", "kidney infection", "bladder infection"),
      drgs=(689, 690), season=(30, 0.15)),
    T("skin_infection", "Skin infections", "infection", ("cellulitis", "skin infection", "mrsa", "infected cut"),
      drgs=(602, 603), season=(30, 0.25)),
    # --- heart & stroke
    T("heart_attack", "Heart attack", "cardio", ("heart attack symptoms", "heart attack", "chest pain"),
      drgs=(280, 281, 282), season=(2, 0.1)),
    T("stroke", "Stroke", "cardio", ("stroke symptoms", "stroke", "mini stroke"), drgs=(64, 65, 66), season=(2, 0.05)),
    T("heart_failure", "Heart failure", "cardio", ("heart failure", "congestive heart failure", "swollen ankles"),
      drgs=(291, 292, 293), season=(2, 0.1)),
    T("afib", "Irregular heartbeat", "cardio", ("afib", "irregular heartbeat", "heart palpitations"),
      drgs=(308, 309, 310), season=(2, 0.05)),
    T("blood_pressure", "Blood pressure crisis", "cardio", ("high blood pressure", "blood pressure 180", "hypertensive crisis"),
      drgs=(304, 305), season=(2, 0.05)),
    # --- injuries
    T("fractures", "Falls & broken bones", "injury", ("broken bone", "hip fracture", "broken wrist", "slipped on ice"),
      drgs=(533, 534, 535, 536, 480, 481, 482), season=(3, 0.25)),
    T("car_crash", "Car crashes", "injury", ("car accident", "whiplash", "car crash injury"), drgs=(963, 964, 965), season=(50, 0.15)),
    T("head_injury", "Concussion & head injury", "injury", ("concussion", "head injury", "concussion symptoms"),
      drgs=(82, 83, 84, 85, 86, 87, 88, 89, 90), season=(40, 0.2)),
    T("burns", "Burns", "injury", ("burn treatment", "second degree burn", "burns"), drgs=(927, 928, 929, 933, 934, 935),
      season=(27, 0.3)),
    # --- environment
    T("heat", "Heat illness", "environment", ("heat stroke", "heat exhaustion", "dehydration"), season=(29, 0.95)),
    T("cold", "Cold exposure", "environment", ("frostbite", "hypothermia", "frostbite symptoms"), season=(4, 0.95)),
    T("carbon_monoxide", "Carbon monoxide poisoning", "environment", ("carbon monoxide poisoning", "co detector going off",
      "carbon monoxide symptoms"), drgs=(917, 918), season=(3, 0.7)),
    T("air_quality", "Smoke & air quality", "environment", ("wildfire smoke", "air quality", "smoke inhalation"),
      drgs=(190, 191, 192, 202, 203), season=(33, 0.6)),
    T("allergic_reaction", "Allergic reactions", "environment", ("allergic reaction", "anaphylaxis", "hives", "bee sting"),
      drgs=(915, 916), season=(24, 0.4)),
    # --- mental health & substance use
    T("overdose", "Overdoses", "mental", ("overdose", "narcan", "fentanyl"), drgs=(917, 918), season=(30, 0.05)),
    T("alcohol", "Alcohol poisoning & withdrawal", "mental", ("alcohol poisoning", "alcohol withdrawal", "dts"),
      drgs=(894, 895, 896, 897), season=(1, 0.2)),
    T("crisis", "Suicidal crisis", "mental", ("suicidal thoughts", "crisis hotline", "988"), drgs=(885,), season=(18, 0.1)),
    T("panic", "Panic & anxiety attacks", "mental", ("panic attack", "anxiety attack", "anxiety chest pain"),
      drgs=(880,), season=(40, 0.1)),
    # --- chronic flare-ups
    T("diabetes", "Diabetes emergencies", "chronic", ("high blood sugar", "diabetic ketoacidosis", "low blood sugar"),
      drgs=(637, 638, 639), season=(1, 0.05)),
    T("kidney_stones", "Kidney stones", "chronic", ("kidney stone", "kidney stone pain", "passing a kidney stone"),
      drgs=(693, 694), season=(30, 0.25)),
    T("migraine", "Severe headache", "chronic", ("migraine", "worst headache of my life", "headache wont go away"),
      drgs=(102, 103), season=(20, 0.05)),
    # --- general demand
    T("care_seeking", "Looking for urgent care or an ER", "care", ("urgent care near me", "emergency room near me",
      "er wait times"), season=(5, 0.3)),
)

TOPIC_BY_KEY = {t.key: t for t in TOPICS}


def tier(t: Topic) -> int:
    """Best tier the topic's data supports: 1 weekly hospital/ER data, 2 weekly cases, 4 borrowed effect."""
    if t.nssp or t.nhsn:
        return 1
    if t.nndss:
        return 2
    return 4
