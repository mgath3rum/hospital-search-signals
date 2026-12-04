"""Outcome tables for the DMA model (see docs/MODEL_PLAN.md).

Outputs (interim/):
  state_load.parquet       state x week: all-cause inpatient and ICU beds occupied / available (NHSN)
  dma_week.parquet         DMA x week: NSSP % of ER visits (flu, COVID-19, RSV, combined), from county data
  nndss_week.parquet       state x week x topic: reported cases (NNDSS), and expected admissions where known
  dma_baseline.parquet     DMA x topic: usual yearly hospital admissions (Medicare discharges x all-payer ratio)
  hospital_topic.parquet   hospital x topic: yearly admissions estimate, for sharing DMA forecasts out to hospitals
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from ..config import INTERIM, RAW, STATE_BY_ABBR, STATE_BY_NAME
from ..topics import HOSP_SHARE, TOPICS
from .build import NHSN_VOLUNTARY

NSSP_COLS = {"percent_visits_combined": "nssp_pct_combined", "percent_visits_covid": "nssp_pct_covid",
             "percent_visits_influenza": "nssp_pct_flu", "percent_visits_rsv": "nssp_pct_rsv"}


def build_state_load() -> pd.DataFrame:
    cols = {"Week Ending Date": "week_end", "Geographic aggregation": "state",
            "Number of Inpatient Beds Occupied": "inpt_occ", "Number of Inpatient Beds": "inpt_beds",
            "Number of ICU Beds Occupied": "icu_occ", "Number of ICU Beds": "icu_beds"}
    df = pd.read_csv(RAW / "nhsn_hospital_respiratory" / "NHSN_HRD_by_jurisdiction_ua7e-t2fy.csv", usecols=list(cols))
    df = df.rename(columns=cols)
    df = df[df.state.isin(STATE_BY_ABBR)].copy()
    df["week_end"] = pd.to_datetime(df.week_end)
    df["occ_pct"] = df.inpt_occ / df.inpt_beds * 100
    df["icu_pct"] = df.icu_occ / df.icu_beds * 100
    # Voluntary reporting (fewer hospitals): bed counts drop, but the occupied share is still meaningful.
    df["voluntary_period"] = df.week_end.between(*NHSN_VOLUNTARY)
    return df.sort_values(["state", "week_end"]).reset_index(drop=True)


def build_dma_week() -> pd.DataFrame:
    nssp = pd.read_csv(RAW / "nssp_ed_visits" / "NSSP_ED_trajectories_state_substate_rdmq-nq56.csv",
                       usecols=["week_end", "county", "fips", *NSSP_COLS])
    nssp = nssp[(nssp.county != "All") & nssp.fips.notna()].rename(columns=NSSP_COLS)
    nssp["county_fips"] = nssp.fips.astype(int).astype(str).str.zfill(5)
    nssp["week_end"] = pd.to_datetime(nssp.week_end)
    cd = pd.read_parquet(INTERIM / "county_dma.parquet")
    df = nssp.merge(cd, on="county_fips")
    out = []
    for col in NSSP_COLS.values():
        d = df.dropna(subset=[col])
        g = (d.assign(wv=d[col] * d["pop"]).groupby(["dma", "week_end"], as_index=False)[["wv", "pop"]].sum())
        g[col] = g.wv / g["pop"]
        out.append(g.set_index(["dma", "week_end"])[[col]])
    return pd.concat(out, axis=1).reset_index().sort_values(["dma", "week_end"])


def _mmwr_week_end(year: int, week: int) -> dt.date:
    jan4 = dt.date(year, 1, 4)
    start = jan4 - dt.timedelta(days=(jan4.weekday() + 1) % 7)  # Sunday of the week holding Jan 4
    return start + dt.timedelta(days=7 * (week - 1) + 6)


def build_nndss_week() -> pd.DataFrame:
    df = pd.read_csv(RAW / "nndss" / "NNDSS_weekly_2022on_selected_x9gk-5huc.csv")
    df["geo"] = df.states.str.upper()
    names = {k.upper(): v.abbr for k, v in STATE_BY_NAME.items()}
    names["NEW YORK CITY"] = "NY"  # NNDSS reports NYC separately from the rest of New York State
    df = df[df.geo.isin(names)].copy()
    df["state"] = df.geo.map(names)
    # "-" means no cases reported; "N" not notifiable there; "U" unavailable
    df["cases"] = df.m1.where(df.m1.notna(), np.where(df.m1_flag.eq("-"), 0.0, np.nan))
    df.loc[df.m1_flag.isin(["N", "U"]), "cases"] = np.nan
    df["week_end"] = pd.to_datetime([_mmwr_week_end(int(y), int(w)) for y, w in zip(df.year, df.week)])
    label_topic = {lab: t.key for t in TOPICS for lab in t.nndss}
    df["topic"] = df.label.map(label_topic)
    df["adm"] = df.cases * df.label.map(HOSP_SHARE)
    agg = df.groupby(["state", "week_end", "topic"], as_index=False).agg(
        cases=("cases", lambda s: s.sum(min_count=1)), adm=("adm", lambda s: s.sum(min_count=1)),
        known_share=("label", lambda s: s.isin(HOSP_SHARE).all()))
    agg.loc[~agg.known_share, "adm"] = np.nan  # only where every disease in the topic has a published share
    return agg.drop(columns="known_share").sort_values(["topic", "state", "week_end"]).reset_index(drop=True)


def build_baselines() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Usual yearly admissions per topic for each hospital and DMA (Medicare 2024 x all-payer ratio by state)."""
    inp = pd.read_csv(RAW / "cms_inpatient_by_provider_service" / "MUP_INP_DY24_PrvSvc.csv", encoding="latin-1",
                      usecols=["Rndrng_Prvdr_CCN", "Rndrng_Prvdr_State_Abrvtn", "DRG_Cd", "Tot_Dschrgs"],
                      dtype={"Rndrng_Prvdr_CCN": str})
    inp["ccn"] = inp.Rndrng_Prvdr_CCN.str.zfill(6)
    inp["drg"] = pd.to_numeric(inp.DRG_Cd, errors="coerce")
    cr = pd.read_csv(RAW / "cms_hospital_provider_cost_report" / "CostReport_2024_Final.csv",
                     usecols=["State Code", "Total Discharges Title XVIII", "Total Discharges (V + XVIII + XIX + Unknown)"])
    cr = cr.groupby("State Code")[["Total Discharges Title XVIII", "Total Discharges (V + XVIII + XIX + Unknown)"]].sum()
    ratio = (cr["Total Discharges (V + XVIII + XIX + Unknown)"] / cr["Total Discharges Title XVIII"]).clip(1, 8)
    hd = pd.read_parquet(INTERIM / "hospital_dma.parquet")
    rows = []
    for t in TOPICS:
        if not t.drgs:
            continue
        sub = inp[inp.drg.isin(t.drgs)].groupby(["ccn", "Rndrng_Prvdr_State_Abrvtn"], as_index=False)["Tot_Dschrgs"].sum()
        sub["topic"] = t.key
        rows.append(sub)
    h = pd.concat(rows, ignore_index=True).rename(columns={"Rndrng_Prvdr_State_Abrvtn": "state", "Tot_Dschrgs": "medicare"})
    h["all_payer_ratio"] = h.state.map(ratio).fillna(ratio.median())
    h["yearly_adm"] = h.medicare * h.all_payer_ratio
    h = h.merge(hd[["ccn", "dma"]], on="ccn", how="inner")
    dma = h.groupby(["dma", "topic"], as_index=False).agg(yearly_adm=("yearly_adm", "sum"), hospitals=("ccn", "nunique"))
    return dma, h[["ccn", "dma", "topic", "medicare", "yearly_adm"]]


def build(log=print) -> dict[str, int]:
    out = {}
    load = build_state_load()
    load.to_parquet(INTERIM / "state_load.parquet", index=False)
    out["state_load"] = len(load)
    dw = build_dma_week()
    dw.to_parquet(INTERIM / "dma_week.parquet", index=False)
    out["dma_week"] = len(dw)
    nn = build_nndss_week()
    nn.to_parquet(INTERIM / "nndss_week.parquet", index=False)
    out["nndss_week"] = len(nn)
    base, hosp = build_baselines()
    base.to_parquet(INTERIM / "dma_baseline.parquet", index=False)
    hosp.to_parquet(INTERIM / "hospital_topic.parquet", index=False)
    out["dma_baseline"] = len(base)
    return out
