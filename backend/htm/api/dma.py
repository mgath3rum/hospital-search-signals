"""DMA endpoints: the search-driven outlook for one media market, its hospitals, and the surge map."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

from ..config import INTERIM, PROCESSED
from ..topics import GROUPS, TOPIC_BY_KEY, TOPICS

router = APIRouter(prefix="/api")
SPARK_WEEKS = 16


def _h():
    from .main import records, table  # imported lazily: main includes this router
    return table, records


def _dma_row(code: int) -> dict:
    table, records = _h()
    d = table("dma", INTERIM)
    row = d[d.dma == code]
    if row.empty:
        raise HTTPException(404, f"Unknown DMA {code}")
    return records(row)[0]


def _clean(x):
    """NaN/inf -> None, recursively (JSON can't carry them)."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def _super_info() -> dict:
    p = PROCESSED / "super_info.json"
    return _clean(json.loads(p.read_text())) if p.exists() else {}


@router.get("/dmas")
def dmas():
    table, records = _h()
    d = table("dma", INTERIM).sort_values("name")
    return {"dmas": records(d[["dma", "name", "rank", "population", "main_state", "states"]])}


@router.get("/dmas/{code}/outlook")
def outlook(code: int):
    table, records = _h()
    dma = _dma_row(code)
    o = table("dma_outlook")
    if o.empty:
        raise HTTPException(503, "Run `python -m htm train-dma` first.")
    o = o[o.dma == code].copy()
    recent = table("search_recent")
    rec = recent[recent.dma == code].sort_values("week_end")
    last = rec.week_end.max()
    spark = (rec[rec.week_end > last - pd.Timedelta(weeks=SPARK_WEEKS)].groupby("topic")["v"].apply(lambda s: [round(float(x), 3) for x in s]))
    o["spark"] = o.topic.map(spark)
    o["queries"] = o.topic.map(lambda k: list(TOPIC_BY_KEY[k].queries))
    o["v_rank"] = o.V.rank(ascending=False, method="first")
    # total load: occupancy forecast of the DMA's state(s), weighted by population in the DMA
    ds = table("dma_state", INTERIM)
    st = ds[ds.dma == code]
    lf = table("load_forecast")
    lf = lf[lf.state.isin(st.state)].rename(columns={"state": "geo"}) if not lf.empty else lf
    load = None
    if len(lf):
        w = lf.geo.map(st.set_index("state")["pop"])
        by_h = []
        for h, g in lf.groupby("h"):
            ww = w[g.index]
            by_h.append({"h": int(h), "target_week": g.target_week.iloc[0].strftime("%Y-%m-%d"),
                         "predicted": float(np.average(g.predicted, weights=ww)),
                         "lo80": float(np.average(g.lo80, weights=ww)), "hi80": float(np.average(g.hi80, weights=ww))})
        g1 = lf[lf.h == 1]
        hosp = table("hospitals", INTERIM).merge(table("hospital_dma", INTERIM)[["ccn", "dma"]], on="ccn")
        beds = float(hosp[hosp.dma == code].beds.sum())
        info = _super_info().get("load", {})
        load = {"now": float(np.average(g1.last_value, weights=w[g1.index])), "origin_week": g1.origin_week.iloc[0].strftime("%Y-%m-%d"),
                "forecast": by_h, "beds": beds, "states": list(st.sort_values("pop", ascending=False).state),
                "model": info.get("chosen", {}).get("1"), "skill": info.get("skill", {})}
    drivers = o.dropna(subset=["excess_adm_h1"])
    drivers = drivers[drivers.excess_adm_h1 > 0].sort_values("excess_adm_h1", ascending=False).head(6)
    src = (INTERIM / "search_source.json")
    return {"dma": dma, "latest_search_week": last.strftime("%Y-%m-%d") if pd.notna(last) else None,
            "search_source": json.loads(src.read_text()) if src.exists() else None,
            "groups": GROUPS, "load": load,
            "drivers": records(drivers[["topic", "label", "tier", "excess_adm_h1", "Z"]]),
            "topics": records(o.drop(columns=["latest_search_week"], errors="ignore"))}


@router.get("/dmas/{code}/topics/{key}")
def topic_detail(code: int, key: str):
    table, records = _h()
    dma = _dma_row(code)
    t = TOPIC_BY_KEY.get(key)
    if not t:
        raise HTTPException(404, f"Unknown topic {key}")
    rec = table("search_recent")
    search = rec[(rec.dma == code) & (rec.topic == key)].sort_values("week_end")[["week_end", "v", "Z"]]
    o = table("dma_outlook")
    row = records(o[(o.dma == code) & (o.topic == key)])
    row = row[0] if row else {}
    # the outcome series this topic is trained on, at the level it exists
    series, geo, level, outcome = None, None, None, pd.DataFrame()
    if t.nhsn:
        series, level, geo = f"adm|{key}", "state", dma["main_state"]
        sw = table("state_week", INTERIM)
        outcome = sw[sw.state == geo][["week_end", t.nhsn]].rename(columns={t.nhsn: "actual"})
    elif t.nssp:
        series, level, geo = f"er|{key}", "dma", str(code)
        dw = table("dma_week", INTERIM)
        outcome = dw[dw.dma == code][["week_end", t.nssp]].rename(columns={t.nssp: "actual"})
    elif t.nndss:
        series, level, geo = f"cases|{key}", "state", dma["main_state"]
        nn = table("nndss_week", INTERIM)
        outcome = nn[(nn.topic == key) & (nn.state == geo)][["week_end", "cases"]].rename(columns={"cases": "actual"})
    since = search.week_end.min() if len(search) else None
    if since is not None and len(outcome):
        outcome = outcome[outcome.week_end >= since].dropna()
    fc = bt = pd.DataFrame()
    info = _super_info().get("series", {}).get(series or "", {})
    if series:
        f = table("series_forecast")
        fc = f[(f.series == series) & (f.geo == geo)][["h", "target_week", "predicted", "lo80", "hi80", "model", "last_value", "origin_week"]]
        b = table("series_backtest")
        chosen = info.get("chosen", {}).get("1")
        bt = b[(b.series == series) & (b.geo == geo) & (b.model == (chosen or "ar_search"))][["target_week", "predicted"]]
    return {"dma": dma, "topic": {"key": key, "label": t.label, "group": GROUPS[t.group], "queries": list(t.queries)},
            "outlook": row, "search": records(search), "outcome": records(outcome), "outcome_level": level,
            "outcome_geo": geo, "outcome_label": info.get("label"), "forecast": records(fc), "backtest": records(bt),
            "chosen": info.get("chosen"), "skill": info.get("skill")}


def _hospital_shares(code: int) -> pd.DataFrame:
    table, _ = _h()
    ht = table("hospital_topic", INTERIM)
    ht = ht[ht.dma == code]
    tot = ht.groupby("topic").yearly_adm.transform("sum")
    ht = ht.assign(share=ht.yearly_adm / tot)
    overall = ht.groupby("ccn").yearly_adm.sum()
    return ht, overall / overall.sum() if overall.sum() else overall


@router.get("/dmas/{code}/hospitals")
def dma_hospitals(code: int):
    table, records = _h()
    _dma_row(code)
    hosp = table("hospitals", INTERIM).merge(table("hospital_dma", INTERIM)[["ccn", "dma"]], on="ccn")
    hosp = hosp[hosp.dma == code]
    _, overall = _hospital_shares(code)
    hosp = hosp.assign(share=hosp.ccn.map(overall)).sort_values(["share", "beds"], ascending=False, na_position="last")
    return {"hospitals": records(hosp[["ccn", "name", "city", "state", "hospital_type", "beds", "overall_rating", "share"]])}


@router.get("/dmas/{code}/hospitals/{ccn}")
def hospital_outlook(code: int, ccn: str):
    """Share of the DMA's expected extra admissions this hospital would see, by topic."""
    table, records = _h()
    ht, overall = _hospital_shares(code)
    ccn = ccn.zfill(6)
    hosp = table("hospitals", INTERIM)
    row = hosp[hosp.ccn == ccn]
    if row.empty:
        raise HTTPException(404, f"Unknown hospital {ccn}")
    o = table("dma_outlook")
    o = o[(o.dma == code)].dropna(subset=["excess_adm_h1"])
    mine = ht[ht.ccn == ccn].set_index("topic")["share"]
    base = overall.get(ccn, 0.0)
    rows = []
    for r in o.itertuples():
        share = float(mine.get(r.topic, base))
        rows.append({"topic": r.topic, "label": r.label, "tier": int(r.tier), "Z": r.Z, "share": share,
                     **{f"excess_h{h}": float(getattr(r, f"excess_adm_h{h}")) * share if pd.notna(getattr(r, f"excess_adm_h{h}")) else None for h in (1, 2, 3, 4)}})
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values("excess_h1", ascending=False)
    return {"hospital": records(row)[0], "overall_share": base, "topics": records(out)}


@router.get("/surge-map")
def surge_map(topic: str = "flu"):
    table, records = _h()
    if topic not in TOPIC_BY_KEY:
        raise HTTPException(404, f"Unknown topic {topic}")
    rec = table("search_recent")
    last = rec.week_end.max()
    r = rec[(rec.topic == topic) & (rec.week_end == last)].merge(table("dma", INTERIM)[["dma", "name"]], on="dma")
    return {"topic": topic, "label": TOPIC_BY_KEY[topic].label, "week": last.strftime("%Y-%m-%d"),
            "values": records(r[["dma", "name", "Z", "V"]])}


@router.get("/topics")
def topics():
    return {"groups": GROUPS, "topics": [{"key": t.key, "label": t.label, "group": t.group, "queries": list(t.queries),
                                          "tier": 1 if (t.nssp or t.nhsn) else 2 if t.nndss else 4} for t in TOPICS]}


@router.get("/super/models")
def super_models():
    table, records = _h()
    m = table("super_metrics")
    agg = pd.DataFrame()
    if not m.empty:
        agg = (m.groupby(["series", "topic", "kind", "h", "model"])
               .apply(lambda g: pd.Series({"mae": np.average(g.mae, weights=g.n), "n": g.n.sum()}), include_groups=False).reset_index())
        base = agg[agg.model == "persistence"].set_index(["series", "h"]).mae
        agg["skill"] = 1 - agg.mae / agg.set_index(["series", "h"]).index.map(base)
    return {"info": _super_info(), "metrics": records(agg)}
