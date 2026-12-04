"""Shared loaders and metrics for the three models."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import INTERIM, PROCESSED
from ..terms import Condition


def read_interim(name: str) -> pd.DataFrame:
    path = INTERIM / f"{name}.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def trends_weekly_wide(cond: Condition) -> pd.DataFrame:
    """State x week table of the condition's search terms (each series 0-100 within its state),
    plus `idx`, the mean across available terms. Empty if no Trends data has been collected."""
    tw = read_interim("trends_weekly")
    if tw.empty:
        return tw
    tw = tw[(tw.kind == "ts") & tw.term.isin(cond.terms)]
    if tw.empty:
        return pd.DataFrame()
    wide = tw.pivot_table(index=["geo", "week_end"], columns="term", values="value").reset_index()
    wide = wide.rename(columns={"geo": "state"})
    term_cols = [t for t in cond.terms if t in wide.columns]
    wide["idx"] = wide[term_cols].mean(axis=1)
    wide.columns = ["state", "week_end", *[f"tr_{c}" for c in wide.columns[2:]]]
    return wide


def trends_map_wide(cond: Condition) -> pd.DataFrame:
    """State x year table of the condition's terms from the US-by-state snapshots, plus `tr_idx`."""
    tm = read_interim("trends_map")
    if tm.empty:
        return tm
    tm = tm[tm.term.isin(cond.terms)]
    if tm.empty:
        return pd.DataFrame()
    wide = tm.pivot_table(index=["state", "year"], columns="term", values="value").reset_index()
    term_cols = [t for t in cond.terms if t in wide.columns]
    wide["idx"] = wide[term_cols].mean(axis=1)
    wide.columns = ["state", "year", *[f"tr_{c}" for c in wide.columns[2:]]]
    return wide


def mae(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    m = ~(np.isnan(y) | np.isnan(yhat))
    return float(np.mean(np.abs(y[m] - yhat[m]))) if m.any() else float("nan")


def r2(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    m = ~(np.isnan(y) | np.isnan(yhat))
    if m.sum() < 3:
        return float("nan")
    ss_res = np.sum((y[m] - yhat[m]) ** 2)
    ss_tot = np.sum((y[m] - y[m].mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def write_outputs(prefix: str, tables: dict[str, pd.DataFrame], info: dict) -> None:
    from ..trends.store import source
    PROCESSED.mkdir(exist_ok=True)
    src = source()
    info["trends_source"] = src["source"] if src and info.get("trends_available") else None
    for name, df in tables.items():
        df.to_parquet(PROCESSED / f"{prefix}_{name}.parquet", index=False)
    (PROCESSED / f"{prefix}_info.json").write_text(json.dumps(info, indent=2, default=str))


def read_info(prefix: str) -> dict:
    path: Path = PROCESSED / f"{prefix}_info.json"
    return json.loads(path.read_text()) if path.exists() else {}
