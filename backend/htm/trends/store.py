"""The search-data tables every provider writes, and a record of which provider wrote them.

Whatever the source (Google Trends API, DataForSEO, or the synthetic demo), the models and the app
read the same two tables in interim/:

  trends_weekly.parquet   week_end, kind ("ts" = one state, "national" = whole US), geo, term, value
  trends_map.parquet      term, year, state, value   (interest across states for one year)

trends_source.json says which provider produced them, so the app can label demo data.
"""
from __future__ import annotations

import datetime as dt
import json

import pandas as pd

from ..config import INTERIM

WEEKLY_COLS = ["week_end", "kind", "geo", "term", "value"]
MAP_COLS = ["term", "year", "state", "value"]
SOURCE_FILE = INTERIM / "trends_source.json"
SOURCES = {
    "google": "Google Trends API",
    "dataforseo": "DataForSEO (Google Trends)",
    "demo": "Synthetic demo data",
}


def write(weekly: pd.DataFrame, mp: pd.DataFrame, source: str, note: str = "") -> dict[str, int]:
    if source not in SOURCES:
        raise ValueError(f"Unknown trends source {source!r}")
    INTERIM.mkdir(exist_ok=True)
    weekly = weekly.reindex(columns=[*WEEKLY_COLS, *[c for c in weekly.columns if c not in WEEKLY_COLS]])
    weekly["week_end"] = pd.to_datetime(weekly["week_end"])
    weekly.to_parquet(INTERIM / "trends_weekly.parquet", index=False)
    mp.reindex(columns=MAP_COLS).to_parquet(INTERIM / "trends_map.parquet", index=False)
    SOURCE_FILE.write_text(json.dumps({
        "source": source, "label": SOURCES[source], "note": note,
        "built_at": dt.datetime.now().isoformat(timespec="seconds"),
        "weeks": [weekly.week_end.min().strftime("%Y-%m-%d"), weekly.week_end.max().strftime("%Y-%m-%d")] if len(weekly) else None,
        "terms": int(weekly.term.nunique()) if len(weekly) else 0,
    }, indent=2))
    return {"weekly_rows": len(weekly), "weekly_series": weekly.groupby(["geo", "term"]).ngroups if len(weekly) else 0,
            "map_rows": len(mp)}


def source() -> dict | None:
    """Which provider wrote the current tables, or None if there are none."""
    if not (INTERIM / "trends_weekly.parquet").exists() and not (INTERIM / "trends_map.parquet").exists():
        return None
    if SOURCE_FILE.exists():
        return json.loads(SOURCE_FILE.read_text())
    return {"source": "dataforseo", "label": SOURCES["dataforseo"], "note": "", "built_at": None}


def clear() -> list[str]:
    """Remove the search-data tables, so the models go back to running without search data."""
    removed = []
    for name in ("trends_weekly.parquet", "trends_weekly_raw.parquet", "trends_map.parquet", "trends_source.json"):
        p = INTERIM / name
        if p.exists():
            p.unlink()
            removed.append(name)
    return removed
