"""Synthetic search data, so the whole pipeline (models, map, charts) can be shown without pulling
anything from Google.

THIS IS NOT REAL SEARCH DATA. It is generated from the outcome data itself, so any model that uses it
will look better than it would with real searches. The app labels it as a demo everywhere.

How it is made (same shape and window as the Google Trends API would return):
  * weekly, per state: for terms tied to a weekly outcome, the state's outcome one week ahead
    (search leads admissions), blended with a winter seasonal curve and heavy random noise; other
    terms are seasonal curve plus noise
  * national: population-weighted average of the states
  * by state per year: for terms tied to a chronic condition, the state's PLACES prevalence plus
    noise; other terms are a random state effect plus noise
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from ..config import INTERIM, STATES
from ..terms import CONDITIONS, all_terms, weekly_terms
from . import store
from .google import MAP_YEARS, window

LEAD_WEEKS = 1
SIGNAL_WEIGHT = 0.55  # share of a term's weekly series that tracks the outcome
NOISE_SD = 0.18  # weekly noise, as a share of the 0-100 range


def _term_outcomes() -> dict[str, list[str]]:
    """term -> weekly outcome columns it is generated from (first available is used)."""
    out: dict[str, list[str]] = {}
    for c in CONDITIONS:
        targets = list(c.weekly_targets) or (["nssp_pct_combined"] if c.key == "pneumonia" else [])
        targets = sorted(targets, key=lambda t: not t.startswith("nhsn"))  # NHSN first: longer history
        for t in c.terms:
            out.setdefault(t, targets)
    return out


def _term_measure() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for c in CONDITIONS:
        for t in c.terms:
            out.setdefault(t, c.places_measure)
    return out


def _seasonal(weeks: pd.DatetimeIndex) -> np.ndarray:
    """Winter peak in late January, 0..1."""
    doy = weeks.day_of_year.to_numpy()
    return 0.5 + 0.5 * np.cos(2 * np.pi * (doy - 25) / 365.25)


def _scaled(x: pd.Series) -> pd.Series:
    peak = x.max()
    return x / peak if peak and peak > 0 else x * 0


def weekly(today: dt.date | None = None, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start, end = window(today)
    weeks = pd.date_range(pd.Timestamp(start) + pd.Timedelta(days=6), end, freq="W-SAT")
    season = _seasonal(weeks)
    sw = pd.read_parquet(INTERIM / "state_week.parquet")
    acs = pd.read_parquet(INTERIM / "state_acs.parquet")
    pop = acs[acs.acs_vintage == acs.acs_vintage.max()].set_index("state")["population"]
    outcomes = _term_outcomes()
    rows = []
    for s in STATES:
        g = sw[sw.state == s.abbr].set_index("week_end").reindex(weeks)
        for term in weekly_terms():
            signal = None
            for col in outcomes.get(term, []):
                ser = g[col].interpolate(limit=6, limit_area="inside")
                if ser.notna().sum() > 26:
                    signal = _scaled(ser.shift(-LEAD_WEEKS).fillna(ser))  # this week's search ~ next week's outcome
                    break
            w = SIGNAL_WEIGHT * rng.uniform(0.7, 1.0)
            base = season if signal is None else np.where(signal.isna(), season, w * signal.fillna(0) + (1 - w) * season)
            noisy = np.clip(base + rng.normal(0, NOISE_SD, len(weeks)), 0, None)
            level = rng.uniform(25, 75)  # terms differ in how much they are searched
            rows.append(pd.DataFrame({"week_end": weeks, "kind": "ts", "geo": s.abbr, "term": term,
                                      "value": np.round(level * noisy / max(noisy.max(), 1e-9) * 1.3, 1)}))
    ts = pd.concat(rows, ignore_index=True)
    # National: population-weighted average of the states; terms with no weekly state series get a seasonal curve.
    wts = ts.assign(w=ts.geo.map(pop)).dropna(subset=["w"])
    nat = (wts.assign(vw=wts.value * wts.w).groupby(["term", "week_end"], as_index=False)[["vw", "w"]].sum()
           .assign(value=lambda d: (d.vw / d.w).round(1))[["term", "week_end", "value"]])
    extra = []
    for term in [t for t in all_terms() if t not in set(weekly_terms())]:
        level = rng.uniform(20, 70)
        trend = np.linspace(0.9, 1.1, len(weeks)) * (0.85 + 0.15 * season)
        extra.append(pd.DataFrame({"term": term, "week_end": weeks,
                                   "value": np.round(level * trend * rng.normal(1, 0.06, len(weeks)), 1)}))
    nat = pd.concat([nat, *extra], ignore_index=True).assign(kind="national", geo="US")
    return pd.concat([ts, nat[store.WEEKLY_COLS]], ignore_index=True)[store.WEEKLY_COLS]


def by_state(today: dt.date | None = None, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start, end = window(today)
    prev = pd.read_parquet(INTERIM / "state_prevalence.parquet")
    measure = _term_measure()
    abbrs = [s.abbr for s in STATES]
    effect = {t: pd.Series(rng.normal(0, 1, len(abbrs)), index=abbrs) for t in all_terms()}  # stable per term
    rows = []
    for year in MAP_YEARS:
        if f"{year}-12-31" < start or f"{year}-01-01" > end:
            continue
        for term in all_terms():
            m = measure.get(term)
            z = None
            if m:
                p = prev[prev.measure == m]
                if len(p):
                    yr = p.data_year.unique()
                    p = p[p.data_year == yr[np.argmin(np.abs(yr - year))]].set_index("state")["prevalence"].reindex(abbrs)
                    z = ((p - p.mean()) / p.std()).fillna(0)
            score = (0.7 * z if z is not None else 0) + 0.5 * effect[term] + rng.normal(0, 0.6, len(abbrs))
            score = pd.Series(score, index=abbrs)
            value = (score - score.min()) / (score.max() - score.min()) * 100
            rows.append(pd.DataFrame({"term": term, "year": year, "state": abbrs, "value": value.round(0).to_numpy()}))
    return pd.concat(rows, ignore_index=True)[store.MAP_COLS]


def build(today: dt.date | None = None) -> dict[str, int]:
    return store.write(weekly(today), by_state(today), "demo",
                       note="Synthetic: generated from the outcome data plus noise. Not real search behaviour.")
