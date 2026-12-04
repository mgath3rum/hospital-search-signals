"""Paths, environment and shared constants."""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "raw"
INTERIM = ROOT / "interim"
PROCESSED = ROOT / "processed"
TRENDS_RAW = RAW / "google_trends_dataforseo"  # raw API responses, kept as-is
REFERENCE = Path(__file__).resolve().parent / "reference"

load_dotenv(ROOT / ".env")


def dataforseo_credentials() -> tuple[str, str] | None:
    login = os.getenv("DATAFORSEO_LOGIN")
    password = os.getenv("DATAFORSEO_PASSWORD")
    if login and password:
        return login, password
    return None


@dataclass(frozen=True)
class State:
    abbr: str
    fips: str
    name: str
    dfs_location_code: int


_STATE_FIPS = {
    "AL": ("01", "Alabama"), "AK": ("02", "Alaska"), "AZ": ("04", "Arizona"), "AR": ("05", "Arkansas"),
    "CA": ("06", "California"), "CO": ("08", "Colorado"), "CT": ("09", "Connecticut"), "DE": ("10", "Delaware"),
    "DC": ("11", "District of Columbia"), "FL": ("12", "Florida"), "GA": ("13", "Georgia"), "HI": ("15", "Hawaii"),
    "ID": ("16", "Idaho"), "IL": ("17", "Illinois"), "IN": ("18", "Indiana"), "IA": ("19", "Iowa"),
    "KS": ("20", "Kansas"), "KY": ("21", "Kentucky"), "LA": ("22", "Louisiana"), "ME": ("23", "Maine"),
    "MD": ("24", "Maryland"), "MA": ("25", "Massachusetts"), "MI": ("26", "Michigan"), "MN": ("27", "Minnesota"),
    "MS": ("28", "Mississippi"), "MO": ("29", "Missouri"), "MT": ("30", "Montana"), "NE": ("31", "Nebraska"),
    "NV": ("32", "Nevada"), "NH": ("33", "New Hampshire"), "NJ": ("34", "New Jersey"), "NM": ("35", "New Mexico"),
    "NY": ("36", "New York"), "NC": ("37", "North Carolina"), "ND": ("38", "North Dakota"), "OH": ("39", "Ohio"),
    "OK": ("40", "Oklahoma"), "OR": ("41", "Oregon"), "PA": ("42", "Pennsylvania"), "RI": ("44", "Rhode Island"),
    "SC": ("45", "South Carolina"), "SD": ("46", "South Dakota"), "TN": ("47", "Tennessee"), "TX": ("48", "Texas"),
    "UT": ("49", "Utah"), "VT": ("50", "Vermont"), "VA": ("51", "Virginia"), "WA": ("53", "Washington"),
    "WV": ("54", "West Virginia"), "WI": ("55", "Wisconsin"), "WY": ("56", "Wyoming"),
}


def _load_states() -> tuple[list[State], int]:
    codes: dict[str, int] = {}
    us_code = 2840
    with open(REFERENCE / "dataforseo_us_states.csv", newline="") as f:
        for row in csv.DictReader(f):
            if row["geo_id"] == "US":
                us_code = int(row["location_code"])
            else:
                codes[row["geo_id"].removeprefix("US-")] = int(row["location_code"])
    states = [State(a, fips, name, codes[a]) for a, (fips, name) in _STATE_FIPS.items()]
    return states, us_code


STATES, US_LOCATION_CODE = _load_states()
STATE_BY_ABBR = {s.abbr: s for s in STATES}
STATE_BY_NAME = {s.name: s for s in STATES}
STATE_BY_FIPS = {s.fips: s for s in STATES}
