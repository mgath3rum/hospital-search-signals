"""Turn saved DataForSEO responses into tables.

Outputs (interim/):
  trends_weekly_raw.parquet   one row per task x week, as returned (values 0-100 per task)
  trends_weekly.parquet       one continuous series per (geo, term): windows stitched, rescaled to max 100
  trends_map.parquet          one row per (year, term, state): relative interest across states, 0-100
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import INTERIM, STATE_BY_ABBR, TRENDS_RAW
from . import store


def _iter_responses(directory: Path):
    for p in sorted(directory.glob("*.json")):
        yield json.loads(p.read_text())


def parse_responses(directory: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    directory = directory or TRENDS_RAW / "responses"
    ts_rows, map_rows = [], []
    for task in _iter_responses(directory):
        tag = (task.get("data") or {}).get("tag", "")
        parts = tag.split("|")
        if len(parts) != 5:
            continue
        kind, geo, term, d0, d1 = parts
        for result in task.get("result") or []:
            for item in (result or {}).get("items") or []:
                if item.get("type") == "google_trends_graph":
                    for row in item.get("data") or []:
                        vals = row.get("values") or [None]
                        ts_rows.append({
                            "kind": kind, "geo": geo, "term": term, "window_from": d0, "window_to": d1,
                            "week_start": row.get("date_from"), "week_end": row.get("date_to"),
                            "value": vals[0], "missing": bool(row.get("missing_data")),
                        })
                elif item.get("type") == "google_trends_map":
                    for row in item.get("data") or []:
                        geo_id = row.get("geo_id") or ""
                        abbr = geo_id.removeprefix("US-")
                        if abbr not in STATE_BY_ABBR:
                            continue
                        vals = row.get("values") or [None]
                        map_rows.append({"term": term, "year": int(d0[:4]), "state": abbr, "value": vals[0]})
    ts = pd.DataFrame(ts_rows, columns=["kind", "geo", "term", "window_from", "window_to", "week_start", "week_end", "value", "missing"])
    mp = pd.DataFrame(map_rows, columns=["term", "year", "state", "value"])
    if not ts.empty:
        ts["week_start"] = pd.to_datetime(ts["week_start"])
        ts["week_end"] = pd.to_datetime(ts["week_end"])
        ts["value"] = pd.to_numeric(ts["value"], errors="coerce")
        ts.loc[ts["missing"], "value"] = np.nan
        span = (ts["week_end"] - ts["week_start"]).dt.days
        if not span.eq(6).all():
            bad = ts.loc[~span.eq(6), ["geo", "term", "window_from", "window_to"]].drop_duplicates()
            raise ValueError(f"Non-weekly rows returned for {len(bad)} task(s); check the window lengths:\n{bad.head()}")
    if not mp.empty:
        mp["value"] = pd.to_numeric(mp["value"], errors="coerce")
    return ts, mp


def stitch(ts: pd.DataFrame) -> pd.DataFrame:
    """Join the historical and the latest recent window for each (geo, term) into one series.

    Each window is scaled 0-100 on its own, so the recent window is rescaled by the ratio of the
    two windows' means over the weeks they share. The result is rescaled to a maximum of 100.
    """
    out = []
    for (kind, geo, term), g in ts.groupby(["kind", "geo", "term"]):
        wins = g[["window_from", "window_to"]].drop_duplicates().sort_values("window_from")
        hist = wins.iloc[0]
        recent = wins[wins.window_from > hist.window_from].sort_values("window_to").tail(1)
        a = g[(g.window_from == hist.window_from) & (g.window_to == hist.window_to)].set_index("week_end")["value"]
        if recent.empty:
            combined, ratio, overlap = a, 1.0, 0
        else:
            r = recent.iloc[0]
            b = g[(g.window_from == r.window_from) & (g.window_to == r.window_to)].set_index("week_end")["value"]
            shared = a.index.intersection(b.index)
            both = pd.concat([a.loc[shared], b.loc[shared]], axis=1).dropna()
            both = both[(both.iloc[:, 0] > 0) & (both.iloc[:, 1] > 0)]
            overlap = len(both)
            ratio = float(both.iloc[:, 0].mean() / both.iloc[:, 1].mean()) if overlap >= 8 else np.nan
            if np.isnan(ratio):
                combined = a  # too little overlap to join reliably: keep the historical window only
            else:
                b_scaled = b * ratio
                combined = pd.concat([a, b_scaled], axis=1).mean(axis=1)  # average where both exist
        peak = combined.max()
        series = combined / peak * 100 if peak and peak > 0 else combined
        frame = series.rename("value").reset_index()
        frame["kind"], frame["geo"], frame["term"] = kind, geo, term
        frame["stitch_ratio"], frame["overlap_weeks"] = ratio, overlap
        frame["zero_share"] = float((combined.fillna(0) == 0).mean())
        out.append(frame)
    if not out:
        return pd.DataFrame(columns=["week_end", "value", "kind", "geo", "term", "stitch_ratio", "overlap_weeks", "zero_share"])
    return pd.concat(out, ignore_index=True)


def build(directory: Path | None = None) -> dict[str, int]:
    INTERIM.mkdir(exist_ok=True)
    ts, mp = parse_responses(directory)
    ts.to_parquet(INTERIM / "trends_weekly_raw.parquet", index=False)
    stitched = stitch(ts)
    return store.write(stitched, mp, "dataforseo")
