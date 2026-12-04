"""SYNTHETIC weekly search data for every DMA and topic, so the pipeline can be demonstrated without Google.

NOT REAL SEARCH DATA. For topics with outcome data it is built partly from that outcome one week ahead (so
search "leads" hospitals by construction); everything else is seasonality plus noise, random local surges, a
few national news spikes, and a handful of planted current outbreaks so the outlook has something to show.
Same shape as the Google Trends API would return: interest per (DMA, query topic, week), scaled consistently.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from ..config import INTERIM
from ..topics import TOPICS
from ..trends.google import window

LEAD_WEEKS = 1
SIGNAL_WEIGHT = {1: 0.55, 2: 0.45}  # share of the index that follows the outcome, by tier

# Planted current surges for the demo: (topic, DMA codes, multipliers for the last weeks, oldest first)
PLANTED = [
    ("norovirus", (506, 819, 751, 613), (1.5, 2.1, 2.8)),          # Boston, Seattle, Denver, Minneapolis
    ("food_poisoning", (753, 524), (1.4, 1.9, 2.5)),               # Phoenix, Atlanta
    ("fractures", (602, 505), (1.0, 1.8, 2.4)),                    # Chicago, Detroit: ice storm
    ("carbon_monoxide", (613, 514), (1.0, 2.2, 3.2)),              # Minneapolis, Buffalo: cold snap
    ("measles", (623,), (1.6, 2.6, 4.0)),                          # Dallas-Ft. Worth
    ("cold", (613, 505, 602, 514), (1.0, 1.7, 2.3)),
    ("whooping_cough", (807, 862), (1.3, 1.7, 2.1)),               # San Francisco, Sacramento
]
NEWS_SPIKES = [("stroke", "2024-03-16"), ("heart_attack", "2025-02-08"), ("listeria", "2024-08-03"),
               ("measles", "2025-03-01"), ("mpox", "2024-08-17"), ("sepsis", "2025-09-20")]


def _scaled(s: pd.Series) -> pd.Series:
    m = s.mean()
    return s / m if m and m > 0 else s * 0 + 1


def generate(today: dt.date | None = None, seed: int = 23) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start, end = window(today)
    weeks = pd.date_range(pd.Timestamp(start) + pd.Timedelta(days=6), end, freq="W-SAT")
    n = len(weeks)
    woy = weeks.isocalendar().week.to_numpy().astype(float)
    dma = pd.read_parquet(INTERIM / "dma.parquet")
    dw = pd.read_parquet(INTERIM / "dma_week.parquet").set_index(["dma", "week_end"])
    sw = pd.read_parquet(INTERIM / "state_week.parquet").set_index(["state", "week_end"])
    nn = pd.read_parquet(INTERIM / "nndss_week.parquet")
    acs = pd.read_parquet(INTERIM / "state_acs.parquet")
    pop = acs[acs.acs_vintage == acs.acs_vintage.max()].set_index("state")["population"]
    dw_dmas = set(dw.index.get_level_values(0))
    sw_states = set(sw.index.get_level_values(0))
    nn_w = nn.pivot_table(index=["topic", "state"], columns="week_end", values="cases").reindex(columns=weeks)

    frames = []
    for t in TOPICS:
        tier = 1 if (t.nssp or t.nhsn) else 2 if t.nndss else 4
        peak, amp = t.season
        season = 1 + amp * np.cos(2 * np.pi * (woy - peak) / 52.18)
        level = float(np.exp(rng.normal(3.0, 0.6))) * (3 if t.key == "care_seeking" else 1)
        news = np.ones(n)
        for key, wk in NEWS_SPIKES:
            if key == t.key:
                i = np.searchsorted(weeks, pd.Timestamp(wk))
                news[i:i + 2] *= (2.2, 1.5)[: len(news[i:i + 2])]
        for d in dma.itertuples():
            signal = None
            if tier == 1 and t.nssp:
                s = dw.loc[d.dma][t.nssp].reindex(weeks) if d.dma in dw_dmas else None
                if (s is None or s.notna().sum() < 52) and d.main_state in sw_states:
                    s = sw.loc[d.main_state][t.nssp].reindex(weeks)  # DMA has no ER data: use its main state's
                if s is not None and s.notna().sum() > 26:
                    s = s.interpolate(limit_area="inside")
                    signal = _scaled(s.shift(-LEAD_WEEKS).fillna(s))
            elif tier == 2 and (t.key, d.main_state) in nn_w.index:
                s = nn_w.loc[(t.key, d.main_state)].astype(float)
                if s.notna().sum() > 26 and s.sum() > 0:
                    s = s.rolling(3, min_periods=1, center=True).mean()
                    s = s.shift(-LEAD_WEEKS).fillna(s)
                    k = max(1.5 * s.mean(), 1.0)  # damp: a state going from 0 to 3 cases is not a 20x search jump
                    signal = ((s + k) / (s.mean() + k)).clip(upper=3.0)
            base = season / season.mean()
            if signal is not None:
                w = SIGNAL_WEIGHT[tier]
                base = np.where(signal.isna(), base, w * signal.fillna(1).to_numpy() + (1 - w) * base)
            # slow wander + occasional local surges
            wander = np.exp(np.cumsum(rng.normal(0, 0.02, n)))
            wander /= wander.mean()
            surge = np.ones(n)
            for i in np.flatnonzero(rng.random(n) < 1 / 156):  # about one every three years
                k = rng.integers(2, 5)
                surge[i:i + k] *= np.linspace(1 + rng.uniform(0.3, 0.9), 1.1, len(surge[i:i + k]))
            sd = min(0.08 + 0.5 / np.sqrt(max(d.population, 1) / 1e5), 0.35)
            noise = np.exp(rng.normal(0, sd, n))
            v = level * float(np.exp(rng.normal(0, 0.15))) * base * wander * surge * news * noise
            frames.append(pd.DataFrame({"dma": d.dma, "topic": t.key, "week_end": weeks, "value": v}))
    out = pd.concat(frames, ignore_index=True)
    for key, codes, mult in PLANTED:
        last = weeks[-len(mult):]
        for code in codes:
            for wk, m in zip(last, mult):
                sel = (out.topic == key) & (out.dma == code) & (out.week_end == wk)
                out.loc[sel, "value"] *= m
    out["value"] = out.value.round(3)
    return out


def build(today: dt.date | None = None) -> dict[str, int]:
    df = generate(today)
    df.to_parquet(INTERIM / "search_dma.parquet", index=False)
    (INTERIM / "search_source.json").write_text(pd.Series({
        "source": "demo", "label": "Synthetic demo data", "level": "dma",
        "note": "Generated from outcome data plus noise and planted surges. Not real search behaviour.",
        "built_at": dt.datetime.now().isoformat(timespec="seconds"),
        "weeks": [df.week_end.min().strftime("%Y-%m-%d"), df.week_end.max().strftime("%Y-%m-%d")],
        "planted": [{"topic": k, "dmas": list(c)} for k, c, _ in PLANTED]}).to_json(indent=2))
    return {"rows": len(df), "dmas": df.dma.nunique(), "topics": df.topic.nunique()}
