"""Model 1: forecast weekly respiratory admissions / ED-visit share per state, 1-3 weeks ahead.

For each outcome series and horizon h, three forecasters are compared on seasons the model never saw:
  persistence  next value = this week's value (the bar any model must clear)
  ar           gradient boosting on recent values + seasonality, no search data
  ar_trends    the same plus Google Trends features for that condition
The model predicts the change in log1p(value) from this week to week t+h.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ..terms import CONDITIONS
from .common import mae, read_interim, trends_weekly_wide, write_outputs

HORIZONS = (1, 2, 3)
MIN_TRAIN_ROWS = 300


def season(d: pd.Series) -> pd.Series:
    """Respiratory season label by start year: Aug 2023 - Jul 2024 -> 2023."""
    return d.dt.year.where(d.dt.month >= 8, d.dt.year - 1)


def _grid(sw: pd.DataFrame, target: str) -> pd.DataFrame:
    frames = []
    for state, g in sw[["state", "week_end", target]].dropna().groupby("state"):
        weeks = pd.date_range(g.week_end.min(), g.week_end.max(), freq="7D")
        frames.append(g.set_index("week_end").reindex(weeks).rename_axis("week_end").reset_index().assign(state=state))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["week_end", "state", target])


def features(sw: pd.DataFrame, target: str, trends: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    df = _grid(sw, target).sort_values(["state", "week_end"])
    df["y"] = np.log1p(df[target].clip(lower=0))
    g = df.groupby("state")["y"]
    df["lag0"], df["lag1"], df["lag2"] = df.y, g.shift(1), g.shift(2)
    df["d1"] = df.lag0 - df.lag1
    woy = df.week_end.dt.isocalendar().week.astype(float)
    df["woy_sin"], df["woy_cos"] = np.sin(2 * np.pi * woy / 52.18), np.cos(2 * np.pi * woy / 52.18)
    base = ["lag0", "lag1", "lag2", "d1", "woy_sin", "woy_cos"]
    trend_cols: list[str] = []
    if not trends.empty:
        df = df.merge(trends, on=["state", "week_end"], how="left")
        tcols = [c for c in trends.columns if c.startswith("tr_")]
        for c in tcols:
            df[c] = df[c] / 100.0
        gt = df.groupby("state")["tr_idx"]
        df["tr_idx_lag1"] = gt.shift(1)
        df["tr_idx_d2"] = df.tr_idx - gt.shift(2)
        trend_cols = tcols + ["tr_idx_lag1", "tr_idx_d2"]
        if df["tr_idx"].notna().sum() == 0:
            trend_cols = []
    for h in HORIZONS:
        df[f"y_h{h}"] = g.shift(-h)
    return df, base, trend_cols


def _model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                         min_samples_leaf=20, l2_regularization=1.0, random_state=0)


def _fit_predict(train: pd.DataFrame, test: pd.DataFrame, cols: list[str], h: int) -> np.ndarray:
    tr = train.dropna(subset=["lag0", f"y_h{h}"])
    m = _model().fit(tr[cols], tr[f"y_h{h}"] - tr.lag0)
    return test.lag0.to_numpy() + m.predict(test[cols])


def run(log=print) -> dict:
    sw = read_interim("state_week")
    if sw.empty:
        raise RuntimeError("Run `htm build-outcomes` first.")
    metrics, preds, forecasts, notes = [], [], [], {}
    for cond in CONDITIONS:
        trends = trends_weekly_wide(cond) if cond.weekly_targets else pd.DataFrame()
        for target in cond.weekly_targets:
            df, base, tcols = features(sw, target, trends)
            df["season"] = season(df.week_end)
            variants = {"ar": base}
            if tcols:
                variants["ar_trends"] = base + tcols
            seasons = sorted(df.dropna(subset=["lag0"]).season.unique())
            resid: dict[tuple[str, int], list[np.ndarray]] = {}
            for h in HORIZONS:
                for s in seasons[1:]:
                    start = pd.Timestamp(f"{s}-08-01")
                    target_week = df.week_end + pd.Timedelta(weeks=h)
                    train = df[target_week < start]
                    test = df[(df.season == s)].dropna(subset=["lag0", f"y_h{h}"])
                    if test.empty or train.dropna(subset=["lag0", f"y_h{h}"]).shape[0] < MIN_TRAIN_ROWS:
                        continue
                    # Search data only covers Google's ~5-year window. Score every model on the same
                    # seasons, and only those where the search-data model has enough to train on.
                    if tcols and train.dropna(subset=["lag0", f"y_h{h}", "tr_idx"]).shape[0] < MIN_TRAIN_ROWS:
                        continue
                    y_true = np.expm1(test[f"y_h{h}"]).to_numpy()
                    out = {"persistence": test.lag0.to_numpy()}
                    for name, cols in variants.items():
                        out[name] = _fit_predict(train, test, cols, h)
                    for name, yhat_log in out.items():
                        yhat = np.expm1(yhat_log).clip(min=0)
                        metrics.append({"condition": cond.key, "target": target, "h": h, "season": int(s),
                                        "model": name, "n": len(test), "mae": mae(y_true, yhat)})
                        resid.setdefault((name, h), []).append(test[f"y_h{h}"].to_numpy() - yhat_log)
                        preds.append(pd.DataFrame({"condition": cond.key, "target": target, "h": h, "model": name,
                                                   "state": test.state.to_numpy(),
                                                   "target_week": (test.week_end + pd.Timedelta(weeks=h)).to_numpy(),
                                                   "actual": y_true, "predicted": yhat}))
            # pick the forecaster with the lowest backtest MAE across seasons/horizons
            m = pd.DataFrame([r for r in metrics if r["target"] == target])
            if m.empty:
                notes[target] = "not enough history to backtest"
                continue
            score = m.groupby("model").apply(lambda g: np.average(g["mae"], weights=g["n"]), include_groups=False)
            best = score.idxmin()
            notes[target] = {"chosen_model": best, "weighted_mae": score.round(4).to_dict(),
                             "trends_features": bool(tcols)}
            # final fit on everything, forecast from each state's latest observed week
            latest = df.dropna(subset=["lag0"]).sort_values("week_end").groupby("state").tail(1)
            for h in HORIZONS:
                if best == "persistence":
                    yhat_log = latest.lag0.to_numpy()
                else:
                    yhat_log = _fit_predict(df, latest, variants[best], h)
                r = np.concatenate(resid.get((best, h), [np.zeros(1)]))
                lo, hi = np.nanquantile(r, [0.1, 0.9]) if len(r) > 10 else (0.0, 0.0)
                forecasts.append(pd.DataFrame({
                    "condition": cond.key, "target": target, "h": h, "model": best, "state": latest.state.to_numpy(),
                    "origin_week": latest.week_end.to_numpy(),
                    "target_week": (latest.week_end + pd.Timedelta(weeks=h)).to_numpy(),
                    "last_value": np.expm1(latest.lag0.to_numpy()),
                    "predicted": np.expm1(yhat_log).clip(min=0),
                    "lo80": np.expm1(yhat_log + lo).clip(min=0), "hi80": np.expm1(yhat_log + hi).clip(min=0)}))
            log(f"  {target}: chosen {best}  " + "  ".join(f"{k}={v:.3f}" for k, v in score.items()))
    out = {
        "backtest_metrics": pd.DataFrame(metrics),
        "backtest_predictions": pd.concat(preds, ignore_index=True) if preds else pd.DataFrame(),
        "forecasts": pd.concat(forecasts, ignore_index=True) if forecasts else pd.DataFrame(),
    }
    info = {"run_at": dt.datetime.now().isoformat(timespec="seconds"), "targets": notes,
            "trends_available": any(isinstance(v, dict) and v["trends_features"] for v in notes.values())}
    write_outputs("m1", out, info)
    return info
