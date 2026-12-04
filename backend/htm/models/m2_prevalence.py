"""Model 2: explain each state's chronic-disease prevalence from its search interest.

Unit: state x data year (PLACES 2021-2023, adult crude prevalence, population-weighted from tracts).
Features: the condition's Google Trends US-by-state snapshot for the same year (0-100 across states),
plus ACS controls (65+ share, poverty share, uninsured share). Compared, with whole states held out:
  controls         ridge on ACS controls only
  trends           ridge on search interest only
  controls_trends  ridge on both
With 51 states this is an explanatory comparison, not a high-powered predictive model.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..terms import CONDITIONS
from .common import mae, r2, read_interim, trends_map_wide, write_outputs

CONTROLS = ["share_65plus", "share_poverty", "share_uninsured"]


def _cv_predict(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    pred = np.full(len(df), np.nan)
    X, y, groups = df[cols].to_numpy(), df["prevalence"].to_numpy(), df["state"].to_numpy()
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
        model.fit(X[tr], y[tr])
        pred[te] = model.predict(X[te])
    return pred


def run(log=print) -> dict:
    prev = read_interim("state_prevalence")
    acs = read_interim("state_acs")
    if prev.empty or acs.empty:
        raise RuntimeError("Run `htm build-outcomes` first.")
    acs = acs.assign(data_year=acs.acs_vintage - 1)  # 5-year ACS ending the year after the BRFSS year
    metrics, preds, corrs, notes = [], [], [], {}
    for cond in (c for c in CONDITIONS if c.places_measure):
        df = prev[prev.measure == cond.places_measure].merge(acs[["state", "data_year", *CONTROLS]], on=["state", "data_year"])
        tw = trends_map_wide(cond)
        tcols: list[str] = []
        if not tw.empty:
            df = df.merge(tw.rename(columns={"year": "data_year"}), on=["state", "data_year"], how="left")
            # Search data covers ~5 years (Google's window). Compare every variant on the years it covers.
            covered = df.groupby("data_year")["tr_idx"].apply(lambda s: s.notna().mean() > 0.8)
            if covered.any():
                df = df[df.data_year.isin(covered[covered].index)].reset_index(drop=True)
            tcols = [c for c in tw.columns if c.startswith("tr_") and df[c].notna().mean() > 0.8]
            for c in tcols:
                df[c] = df[c].fillna(df[c].median())
        variants = {"controls": CONTROLS}
        if tcols:
            variants["trends"] = tcols
            variants["controls_trends"] = CONTROLS + tcols
        for name, cols in variants.items():
            p = _cv_predict(df, cols)
            metrics.append({"condition": cond.key, "measure": cond.places_measure, "model": name, "n": len(df),
                            "r2": r2(df.prevalence, p), "mae": mae(df.prevalence, p)})
            preds.append(df[["state", "data_year", "prevalence"]].assign(condition=cond.key, model=name, predicted=p))
        if tcols:
            for c in tcols:
                for year, g in df.groupby("data_year"):
                    corrs.append({"condition": cond.key, "term": c.removeprefix("tr_"), "data_year": int(year),
                                  "spearman": float(g[c].corr(g.prevalence, method="spearman"))})
        best = max((m for m in metrics if m["condition"] == cond.key), key=lambda m: m["r2"])
        notes[cond.key] = {"best_model": best["model"], "r2": {m["model"]: round(m["r2"], 3) for m in metrics if m["condition"] == cond.key}}
        log(f"  {cond.places_measure}: " + "  ".join(f"{k} R2={v}" for k, v in notes[cond.key]["r2"].items()))
    out = {"metrics": pd.DataFrame(metrics), "predictions": pd.concat(preds, ignore_index=True),
           "term_correlations": pd.DataFrame(corrs, columns=["condition", "term", "data_year", "spearman"])}
    info = {"run_at": dt.datetime.now().isoformat(timespec="seconds"), "conditions": notes,
            "trends_available": any(len(v["r2"]) > 1 for v in notes.values())}
    write_outputs("m2", out, info)
    return info
