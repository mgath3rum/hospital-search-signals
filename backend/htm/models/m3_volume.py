"""Model 3: predict each hospital's yearly Medicare discharges for a condition (DRG group).

Unit: hospital x condition x year. Train on 2023 (with 2022 as last year), test on 2024 (with 2023).
  last_year   this year = last year (the bar to clear)
  base        gradient boosting on last year's volume, beds, hospital type, state prevalence
  base_trends the same plus the state's search interest for the condition this year and its change
Then refit on 2023+2024 and project 2025. CMS hides counts under 11, so only hospital-condition
pairs reported in both years are modelled.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ..terms import CONDITIONS
from .common import mae, read_interim, trends_map_wide, write_outputs

TRAIN_YEAR, TEST_YEAR, PROJECT_YEAR = 2023, 2024, 2025
# PLACES measure most related to each DRG condition (state-level context feature)
RELATED_MEASURE = {"ami": "CHD", "heart_failure": "CHD", "stroke": "STROKE", "copd": "COPD",
                   "pneumonia": "COPD", "sepsis": "DIABETES"}


def _frame(vol: pd.DataFrame, hosp: pd.DataFrame, prev: pd.DataFrame) -> pd.DataFrame:
    lag = vol.assign(year=vol.year + 1).rename(columns={"discharges": "last_year"})
    # rows for every year that has a previous year, including the projection year
    keys = pd.concat([vol[["ccn", "state", "condition", "year"]], lag[["ccn", "state", "condition", "year"]]]).drop_duplicates()
    df = keys.merge(vol, on=["ccn", "state", "condition", "year"], how="left").merge(
        lag[["ccn", "condition", "year", "last_year"]], on=["ccn", "condition", "year"], how="inner")
    df = df.merge(hosp[["ccn", "beds", "hospital_type"]], on="ccn", how="left")
    df["is_cah"] = (df.hospital_type == "Critical Access Hospitals").astype(float)
    df["log_beds"] = np.log1p(df.beds)
    df["log_last"] = np.log1p(df.last_year)
    latest_prev = prev.sort_values("data_year").groupby(["state", "measure"], as_index=False).last()
    df["measure"] = df.condition.map(RELATED_MEASURE)
    df = df.merge(latest_prev[["state", "measure", "prevalence"]], on=["state", "measure"], how="left")
    return df


def _model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                         min_samples_leaf=30, l2_regularization=1.0,
                                         categorical_features=["cond_code"], random_state=0)


def run(log=print) -> dict:
    vol, hosp, prev = read_interim("hospital_volume"), read_interim("hospitals"), read_interim("state_prevalence")
    if vol.empty:
        raise RuntimeError("Run `htm build-outcomes` first.")
    df = _frame(vol, hosp, prev)
    df["cond_code"] = df.condition.astype("category").cat.codes
    base = ["log_last", "log_beds", "is_cah", "prevalence", "cond_code"]

    # state search interest per condition and year, and its change from last year
    tr_rows = []
    for cond in (c for c in CONDITIONS if c.drgs):
        tw = trends_map_wide(cond)
        if tw.empty:
            continue
        tw = tw[["state", "year", "tr_idx"]].sort_values(["state", "year"])
        tw["tr_idx_change"] = tw.tr_idx - tw.groupby("state").tr_idx.shift(1)
        tr_rows.append(tw.assign(condition=cond.key))
    tcols: list[str] = []
    if tr_rows:
        df = df.merge(pd.concat(tr_rows), on=["state", "year", "condition"], how="left")
        if df.tr_idx.notna().any():
            tcols = ["tr_idx", "tr_idx_change"]
    variants = {"base": base}
    if tcols:
        variants["base_trends"] = base + tcols

    known = df.dropna(subset=["discharges"])
    train, test = known[known.year == TRAIN_YEAR], known[known.year == TEST_YEAR]
    y_test = test.discharges.to_numpy()
    out_preds = {"last_year": test.last_year.to_numpy()}
    for name, cols in variants.items():
        m = _model().fit(train[cols], np.log1p(train.discharges) - train.log_last)
        out_preds[name] = np.expm1(test.log_last.to_numpy() + m.predict(test[cols])).clip(min=0)
    metrics, preds = [], []
    for name, yhat in out_preds.items():
        for cond, idx in test.groupby("condition").groups.items():
            pos = test.index.get_indexer(idx)
            metrics.append({"condition": cond, "model": name, "n": len(pos), "mae": mae(y_test[pos], yhat[pos]),
                            "median_ape": float(np.median(np.abs(y_test[pos] - yhat[pos]) / np.maximum(y_test[pos], 1)))})
        metrics.append({"condition": "all", "model": name, "n": len(test), "mae": mae(y_test, yhat),
                        "median_ape": float(np.median(np.abs(y_test - yhat) / np.maximum(y_test, 1)))})
        preds.append(test[["ccn", "state", "condition", "year", "discharges"]].assign(model=name, predicted=yhat))
    mt = pd.DataFrame(metrics)
    overall = mt[mt.condition == "all"].set_index("model")["mae"]
    best = overall.idxmin()

    # projection for 2025 from 2024 volumes, refit on 2023 + 2024
    proj = df[df.year == PROJECT_YEAR].copy()
    if best == "last_year":
        proj["predicted"] = proj.last_year
    else:
        m = _model().fit(known[variants[best]], np.log1p(known.discharges) - known.log_last)
        proj["predicted"] = np.expm1(proj.log_last + m.predict(proj[variants[best]])).clip(lower=0)
    proj = proj[["ccn", "state", "condition", "year", "last_year", "predicted"]].assign(model=best)
    log("  overall MAE: " + "  ".join(f"{k}={v:.2f}" for k, v in overall.items()) + f"  -> {best}")
    info = {"run_at": dt.datetime.now().isoformat(timespec="seconds"), "chosen_model": best,
            "overall_mae": overall.round(3).to_dict(), "trends_available": bool(tcols),
            "train_year": TRAIN_YEAR, "test_year": TEST_YEAR, "projection_year": PROJECT_YEAR}
    write_outputs("m3", {"metrics": mt, "test_predictions": pd.concat(preds, ignore_index=True),
                         "projections": proj}, info)
    return info
