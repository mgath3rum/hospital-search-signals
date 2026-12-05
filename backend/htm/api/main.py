"""FastAPI backend for the React app. Reads the Parquet tables in interim/ and processed/."""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ..config import INTERIM, PROCESSED, ROOT, STATE_BY_ABBR, STATES, TRENDS_RAW
from ..terms import CONDITION_BY_KEY, CONDITIONS
from ..trends import google, store

app = FastAPI(title="Hospital Search Signals API", version="0.1.0")

TARGET_LABELS = {
    "nhsn_flu_adm_per100k": "Flu hospital admissions per 100k",
    "nhsn_covid_adm_per100k": "COVID-19 hospital admissions per 100k",
    "nhsn_rsv_adm_per100k": "RSV hospital admissions per 100k",
    "nssp_pct_flu": "% of ER visits for flu",
    "nssp_pct_covid": "% of ER visits for COVID-19",
    "nssp_pct_rsv": "% of ER visits for RSV",
    "nssp_pct_combined": "% of ER visits for flu, COVID-19 or RSV",
}


# ------------------------------------------------------------------ data access
def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@lru_cache(maxsize=64)
def _read(path_str: str, mtime: float) -> pd.DataFrame:
    path = Path(path_str)
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def table(name: str, where: Path = PROCESSED) -> pd.DataFrame:
    path = where / f"{name}.parquet"
    return _read(str(path), _mtime(path))


def info(prefix: str) -> dict:
    path = PROCESSED / f"{prefix}_info.json"
    return json.loads(path.read_text()) if path.exists() else {}


def records(df: pd.DataFrame) -> list[dict]:
    if df.empty:
        return []
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d")
    rows = out.to_dict(orient="records")
    return [{k: (None if isinstance(v, float) and (math.isnan(v) or math.isinf(v)) else v) for k, v in r.items()} for r in rows]


def _state(abbr: str):
    s = STATE_BY_ABBR.get(abbr.upper())
    if not s:
        raise HTTPException(404, f"Unknown state {abbr}")
    return s


# ------------------------------------------------------------------ endpoints
@app.get("/api/meta")
def meta():
    ledger = []
    db = TRENDS_RAW / "ledger.sqlite"
    if db.exists():
        import sqlite3
        con = sqlite3.connect(db)
        ledger = [{"kind": k, "status": s, "count": n, "cost": c} for k, s, n, c in con.execute(
            "SELECT kind, status, COUNT(*), ROUND(COALESCE(SUM(cost),0),4) FROM tasks GROUP BY kind, status")]
    sw = table("state_week", INTERIM)
    src = store.source()
    return {
        "conditions": [{"key": c.key, "label": c.label, "terms": list(c.terms), "weekly_targets": list(c.weekly_targets),
                        "places_measure": c.places_measure, "drgs": list(c.drgs)} for c in CONDITIONS],
        "targets": [{"key": k, "label": v} for k, v in TARGET_LABELS.items()],
        "states": [{"abbr": s.abbr, "name": s.name, "fips": s.fips} for s in STATES],
        "models": {f"m{n}": info(f"m{n}") for n in (1, 2, 3)},
        "trends": {"tasks": ledger, "collected": src is not None, "source": src,
                   "google": {"configured": bool(google.credentials()), "base_url": google.API_SPEC["base_url"],
                              "requests_saved": len(list(google.CACHE.glob("*.json"))) if google.CACHE.exists() else 0,
                              "requests_planned": len(google.plan())}},
        "data_through": sw.week_end.max().strftime("%Y-%m-%d") if not sw.empty else None,
    }


@app.get("/api/map")
def map_layer(layer: str = Query("forecast", pattern="^(forecast|prevalence|trends|prevalence_gap)$"),
              target: str = "nhsn_flu_adm_per100k", h: int = 1, condition: str = "diabetes"):
    """One value per state for the choropleth."""
    if layer == "forecast":
        f = table("m1_forecasts")
        f = f[(f.target == target) & (f.h == h)] if not f.empty else f
        if f.empty:
            return {"layer": layer, "values": []}
        f = f.assign(value=f.predicted, change_pct=(f.predicted - f.last_value) / f.last_value.replace(0, np.nan) * 100)
        return {"layer": layer, "label": TARGET_LABELS.get(target, target), "unit": "forecast",
                "values": records(f[["state", "value", "last_value", "change_pct", "lo80", "hi80", "target_week"]])}
    cond = CONDITION_BY_KEY.get(condition)
    if not cond:
        raise HTTPException(404, f"Unknown condition {condition}")
    if layer == "prevalence":
        p = table("state_prevalence", INTERIM)
        p = p[p.measure == cond.places_measure] if cond.places_measure else p.iloc[0:0]
        p = p[p.data_year == p.data_year.max()] if not p.empty else p
        return {"layer": layer, "label": f"{cond.label} prevalence (% adults)", "values": records(p.rename(columns={"prevalence": "value"})[["state", "value", "data_year"]] if not p.empty else p)}
    if layer == "trends":
        tm = table("trends_map", INTERIM)
        tm = tm[tm.term.isin(cond.terms)] if not tm.empty else tm
        if tm.empty:
            return {"layer": layer, "label": f"Search interest: {cond.label}", "values": []}
        latest = tm[tm.year == tm.year.max()].groupby("state", as_index=False)["value"].mean()
        return {"layer": layer, "label": f"Search interest: {cond.label} ({int(tm.year.max())})", "values": records(latest)}
    # prevalence_gap: actual minus the controls+trends prediction (Model 2), latest year
    pr = table("m2_predictions")
    pr = pr[pr.condition == cond.key] if not pr.empty else pr
    if pr.empty:
        return {"layer": layer, "values": []}
    best = info("m2").get("conditions", {}).get(cond.key, {}).get("best_model", "controls")
    pr = pr[(pr.model == best) & (pr.data_year == pr.data_year.max())]
    return {"layer": layer, "label": f"{cond.label}: actual minus predicted prevalence ({best})",
            "values": records(pr.assign(value=pr.prevalence - pr.predicted)[["state", "value", "prevalence", "predicted"]])}


@app.get("/api/states/{abbr}/weekly")
def state_weekly(abbr: str, target: str = "nhsn_flu_adm_per100k"):
    s = _state(abbr)
    if target not in TARGET_LABELS:
        raise HTTPException(404, f"Unknown target {target}")
    cond = next(c for c in CONDITIONS if target in c.weekly_targets)
    sw = table("state_week", INTERIM)
    hist = sw[sw.state == s.abbr][["week_end", target]].dropna().rename(columns={target: "actual"})
    tw = table("trends_weekly", INTERIM)
    search = pd.DataFrame()
    if not tw.empty:
        tw = tw[(tw.kind == "ts") & (tw.geo == s.abbr) & tw.term.isin(cond.terms)]
        search = tw.groupby("week_end", as_index=False)["value"].mean().rename(columns={"value": "search_index"})
    bt = table("m1_backtest_predictions")
    chosen = (info("m1").get("targets", {}).get(target) or {}).get("chosen_model")
    backtest = pd.DataFrame()
    if not bt.empty and chosen:
        backtest = bt[(bt.state == s.abbr) & (bt.target == target) & (bt.h == 1) & (bt.model.isin([chosen, "persistence"]))]
        backtest = backtest.pivot_table(index="target_week", columns="model", values="predicted").reset_index()
    fc = table("m1_forecasts")
    fc = fc[(fc.state == s.abbr) & (fc.target == target)] if not fc.empty else fc
    m = table("m1_backtest_metrics")
    m = m[m.target == target] if not m.empty else m
    skill = m.groupby(["h", "model"]).apply(lambda g: np.average(g["mae"], weights=g["n"]), include_groups=False).rename("mae").reset_index() if not m.empty else m
    return {"state": s.abbr, "target": target, "label": TARGET_LABELS[target], "condition": cond.key,
            "chosen_model": chosen, "history": records(hist), "search": records(search),
            "backtest": records(backtest), "forecast": records(fc), "metrics": records(skill)}


RESPIRATORY = (("flu", "nhsn_flu_adm_per100k", "nssp_pct_flu"),
               ("covid", "nhsn_covid_adm_per100k", "nssp_pct_covid"),
               ("rsv", "nhsn_rsv_adm_per100k", "nssp_pct_rsv"))
SPARK_WEEKS = 16
# A change smaller than this (in the series' own units) is "steady", whatever the percentage.
STEADY_ABS = {"adm": 0.15, "pct": 0.1}


def _trend(latest: float | None, ahead: float | None, unit: str) -> tuple[str, float | None]:
    if latest is None or ahead is None or pd.isna(latest) or pd.isna(ahead):
        return "unknown", None
    change = (ahead - latest) / latest * 100 if latest > 0 else None
    if abs(ahead - latest) < STEADY_ABS[unit] or change is None or abs(change) < 10:
        return "steady", change
    return ("rising" if change > 0 else "falling"), change


def _series_summary(abbr: str, target: str, sw: pd.DataFrame, fc: pd.DataFrame, pop: float | None) -> dict | None:
    hist = sw[sw.state == abbr][["week_end", target]].dropna().sort_values("week_end")
    if hist.empty:
        return None
    f = fc[(fc.state == abbr) & (fc.target == target)].sort_values("h") if not fc.empty else fc
    latest = float(hist[target].iloc[-1])
    ahead = float(f.predicted.iloc[-1]) if len(f) else None
    unit = "adm" if target.startswith("nhsn") else "pct"
    trend, change = _trend(latest, ahead, unit)
    to_count = (lambda v: None if v is None or pop is None else v * pop / 1e5) if unit == "adm" else (lambda v: None)
    nxt = float(f.predicted.iloc[0]) if len(f) else None
    return {
        "target": target, "label": TARGET_LABELS[target], "unit": unit,
        "latest_week": hist.week_end.iloc[-1].strftime("%Y-%m-%d"), "latest": latest,
        "forecast": records(f[["h", "target_week", "predicted", "lo80", "hi80", "model"]]) if len(f) else [],
        "trend": trend, "change_pct": change,
        "statewide_latest": to_count(latest), "statewide_next": to_count(nxt),
        "spark": records(hist.tail(SPARK_WEEKS).rename(columns={target: "value"})),
    }


@app.get("/api/states/{abbr}/summary")
def state_summary(abbr: str):
    """Everything the state dashboard shows at a glance, in one call."""
    s = _state(abbr)
    sw = table("state_week", INTERIM)
    fc = table("m1_forecasts")
    acs = table("state_acs", INTERIM)
    acs = acs[acs.acs_vintage == acs.acs_vintage.max()] if not acs.empty else acs
    popmap = acs.set_index("state")["population"] if not acs.empty else pd.Series(dtype=float)
    pop = float(popmap[s.abbr]) if s.abbr in popmap.index else None
    labels = {c.key: c.label for c in CONDITIONS}
    resp = []
    for key, adm, er in RESPIRATORY:
        a, e = _series_summary(s.abbr, adm, sw, fc, pop), _series_summary(s.abbr, er, sw, fc, pop)
        if a or e:
            resp.append({"condition": key, "label": labels[key], "admissions": a, "er": e})
    prev = table("state_prevalence", INTERIM)
    chronic = []
    for cond in (c for c in CONDITIONS if c.places_measure):
        p = prev[prev.measure == cond.places_measure]
        if p.empty:
            continue
        mine = p[p.state == s.abbr]
        if mine.empty:
            continue
        year = int(mine.data_year.max())  # latest year this state has (PLACES skips some states some years)
        same = p[p.data_year == year].assign(w=lambda d: d.state.map(popmap))
        w = same.w.fillna(same.w.median())
        chronic.append({"condition": cond.key, "label": cond.label, "data_year": year,
                        "prevalence": float(mine[mine.data_year == year].prevalence.iloc[0]),
                        "us_avg": float(np.average(same.prevalence, weights=w)),
                        "rank": int(same.prevalence.rank(ascending=False)[same.state == s.abbr].iloc[0]),
                        "states": len(same)})
    return {"state": s.abbr, "name": s.name, "population": pop,
            "data_through": sw.week_end.max().strftime("%Y-%m-%d") if not sw.empty else None,
            "respiratory": resp, "chronic": chronic}


@app.get("/api/states/{abbr}/prevalence")
def state_prevalence(abbr: str):
    s = _state(abbr)
    pr = table("m2_predictions")
    prev = table("state_prevalence", INTERIM)
    out = []
    for cond in (c for c in CONDITIONS if c.places_measure):
        p = prev[prev.measure == cond.places_measure]
        if p.empty:
            continue
        latest = p[p.data_year == p.data_year.max()]
        row = latest[latest.state == s.abbr]
        if row.empty:
            continue
        rank = int(latest.prevalence.rank(ascending=False)[row.index[0]])
        best = info("m2").get("conditions", {}).get(cond.key, {}).get("best_model")
        pred = pr[(pr.condition == cond.key) & (pr.state == s.abbr) & (pr.model == best) & (pr.data_year == latest.data_year.max())] if not pr.empty else pr
        out.append({"condition": cond.key, "label": cond.label, "data_year": int(latest.data_year.max()),
                    "prevalence": float(row.prevalence.iloc[0]), "national_rank": rank, "states": len(latest),
                    "predicted": float(pred.predicted.iloc[0]) if len(pred) else None, "model": best,
                    "history": records(p[p.state == s.abbr][["data_year", "prevalence"]])})
    return {"state": s.abbr, "conditions": out}


@app.get("/api/states/{abbr}/hospitals")
def state_hospitals(abbr: str, condition: str | None = None):
    s = _state(abbr)
    hosp = table("hospitals", INTERIM)
    hosp = hosp[hosp.state == s.abbr]
    proj = table("m3_projections")
    proj = proj[proj.state == s.abbr] if not proj.empty else proj
    if condition:
        proj = proj[proj.condition == condition]
    agg = proj.groupby("ccn", as_index=False).agg(last_year=("last_year", "sum"), projected=("predicted", "sum")) if not proj.empty else pd.DataFrame(columns=["ccn", "last_year", "projected"])
    out = hosp.merge(agg, on="ccn", how="left").sort_values("last_year", ascending=False, na_position="last")
    return {"state": s.abbr, "condition": condition,
            "hospitals": records(out[["ccn", "name", "city", "hospital_type", "beds", "overall_rating", "last_year", "projected"]])}


@app.get("/api/hospitals/{ccn}")
def hospital(ccn: str):
    hosp = table("hospitals", INTERIM)
    row = hosp[hosp.ccn == ccn.zfill(6)]
    if row.empty:
        raise HTTPException(404, f"Unknown hospital {ccn}")
    vol = table("hospital_volume", INTERIM)
    proj = table("m3_projections")
    hist = vol[vol.ccn == ccn.zfill(6)]
    p = proj[proj.ccn == ccn.zfill(6)] if not proj.empty else proj
    labels = {c.key: c.label for c in CONDITIONS}
    conds = []
    for cond in sorted(set(hist.condition) | set(p.condition if not p.empty else [])):
        conds.append({"condition": cond, "label": labels.get(cond, cond),
                      "history": records(hist[hist.condition == cond][["year", "discharges"]].sort_values("year")),
                      "projection": records(p[p.condition == cond][["year", "predicted", "model"]]) if not p.empty else []})
    return {"hospital": records(row)[0], "conditions": conds, "model": info("m3")}


@app.get("/api/models")
def models():
    m1 = table("m1_backtest_metrics")
    m1s = (m1.groupby(["condition", "target", "h", "model"])
           .apply(lambda g: pd.Series({"mae": np.average(g["mae"], weights=g["n"]), "n": g["n"].sum(), "seasons": g["season"].nunique()}), include_groups=False)
           .reset_index()) if not m1.empty else m1
    if not m1s.empty:
        base = m1s[m1s.model == "persistence"].set_index(["target", "h"])["mae"]
        m1s["skill_vs_persistence"] = 1 - m1s.mae / m1s.set_index(["target", "h"]).index.map(base)
        m1s["target_label"] = m1s.target.map(TARGET_LABELS)
    return {"m1": {"info": info("m1"), "metrics": records(m1s)},
            "m2": {"info": info("m2"), "metrics": records(table("m2_metrics")),
                   "term_correlations": records(table("m2_term_correlations"))},
            "m3": {"info": info("m3"), "metrics": records(table("m3_metrics"))}}


@app.get("/api/trends/national")
def national(term: str):
    tw = table("trends_weekly", INTERIM)
    if tw.empty:
        return {"term": term, "series": []}
    t = tw[(tw.kind == "national") & (tw.term == term)][["week_end", "value"]]
    return {"term": term, "series": records(t)}


from .dma import router as dma_router  # noqa: E402
from .locate import router as locate_router  # noqa: E402

app.include_router(dma_router)
app.include_router(locate_router)

# Serve the built React app, if present (npm run build -> frontend/dist).
DIST = ROOT / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        target = DIST / path
        return FileResponse(target if path and target.is_file() else DIST / "index.html")
