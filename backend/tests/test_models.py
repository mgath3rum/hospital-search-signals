"""Model feature paths with synthetic Trends data (checks wiring, not predictive value)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from htm.models import common, m1_forecast
from htm.terms import CONDITION_BY_KEY


def _synthetic_state_week():
    weeks = pd.date_range("2021-08-07", "2025-07-26", freq="7D")
    rows = []
    for i, state in enumerate(["NY", "CA", "TX"]):
        season_wave = np.exp(-((weeks.day_of_year.to_numpy() - 20) % 365 - 30) ** 2 / 800) * (20 + 5 * i)
        rows.append(pd.DataFrame({"state": state, "week_end": weeks, "nhsn_flu_adm_per100k": season_wave + 0.5}))
    return pd.concat(rows, ignore_index=True)


def _synthetic_trends(sw):
    # searches run one week ahead of admissions
    t = sw.copy()
    t["week_end"] = t.week_end - pd.Timedelta(weeks=1)
    out = []
    for term in CONDITION_BY_KEY["flu"].terms:
        out.append(pd.DataFrame({"kind": "ts", "geo": t.state, "term": term, "week_end": t.week_end,
                                 "value": t.nhsn_flu_adm_per100k / t.nhsn_flu_adm_per100k.max() * 100}))
    return pd.concat(out, ignore_index=True)


def test_features_include_trends(tmp_path, monkeypatch):
    sw = _synthetic_state_week()
    _synthetic_trends(sw).to_parquet(tmp_path / "trends_weekly.parquet")
    monkeypatch.setattr(common, "INTERIM", tmp_path)
    trends = common.trends_weekly_wide(CONDITION_BY_KEY["flu"])
    df, base, tcols = m1_forecast.features(sw, "nhsn_flu_adm_per100k", trends)
    assert "tr_idx" in tcols and "tr_idx_d2" in tcols
    assert df["y_h1"].notna().sum() > 100
    # the leading search signal should help a one-week-ahead fit on held-out data
    train, test = df[df.week_end < "2024-08-01"], df[df.week_end >= "2024-08-01"].dropna(subset=["lag0", "y_h1"])
    err_base = np.abs(m1_forecast._fit_predict(train, test, base, 1) - test.y_h1).mean()
    err_tr = np.abs(m1_forecast._fit_predict(train, test, base + tcols, 1) - test.y_h1).mean()
    assert err_tr < err_base


def test_no_trends_means_no_trend_features(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "INTERIM", tmp_path)
    assert common.trends_weekly_wide(CONDITION_BY_KEY["flu"]).empty
