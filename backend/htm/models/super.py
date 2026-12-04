"""The piecewise "super model" (docs/MODEL_PLAN.md): searches + recent outcomes + season -> hospital burden by DMA.

Tier 1  weekly hospital/ER data       direct forecast, pooled gradient boosting, per horizon
          - DMA:   NSSP % of ER visits (flu, COVID-19, RSV, all three combined)
          - state: NHSN admissions per 100k (flu, COVID-19, RSV), split to DMAs by their ER share
          - state: all-cause bed occupancy (total load), with every topic's surge as inputs
Tier 2  weekly reported cases (NNDSS, state)   count model (Poisson boosting), split to DMAs by population x search
Tier 4  no outcome data              search effect borrowed from tiers 1-2 in the same group

Every forecaster is compared on held-out seasons with its search-free version and with "same as now"; the
one with the lowest error is used for that outcome and horizon (the fallback rule).
"""
from __future__ import annotations

import datetime as dt
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ..config import INTERIM, PROCESSED
from ..topics import GROUPS, HOSP_SHARE, TOPIC_BY_KEY, TOPICS, tier

HORIZONS = (1, 2, 3, 4)
TEST_SEASONS = (2024, 2025)  # Aug 2024-Jul 2025, Aug 2025-now; search surges exist from spring 2023
SEARCH_LAGS = (0, 1, 2)
MIN_TRAIN = 200


def season_of(d: pd.Series) -> pd.Series:
    return d.dt.year.where(d.dt.month >= 8, d.dt.year - 1)


def _hgb(loss: str = "squared_error") -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(loss=loss, max_iter=200, learning_rate=0.06, max_leaf_nodes=15,
                                         min_samples_leaf=20, l2_regularization=1.0, random_state=0)


# ------------------------------------------------------------------ transforms
def _fwd(y: pd.Series, kind: str) -> pd.Series:
    if kind == "pct":  # % of visits or % of beds -> logit
        p = (y / 100).clip(1e-4, 1 - 1e-4)
        return np.log(p / (1 - p))
    if kind == "rate":
        return np.log1p(y.clip(lower=0))
    return np.log1p(y.clip(lower=0))  # counts (features only)


def _inv(u, kind: str):
    if kind == "pct":
        return 100 / (1 + np.exp(-u))
    return np.expm1(u).clip(min=0)


# ------------------------------------------------------------------ search features joined to an outcome panel
def _search_wide(level: str, topics: list[str]) -> pd.DataFrame:
    f = pd.read_parquet(INTERIM / f"search_features_{level}.parquet", columns=["week_end", level, "topic", "Z", "Zloc"])
    f = f[f.topic.isin(topics)]
    w = f.pivot_table(index=[level, "week_end"], columns="topic", values=["Z", "Zloc"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    return w.reset_index()


def _add_search(panel: pd.DataFrame, geo: str, level: str, topics: list[str], ahead: int) -> tuple[pd.DataFrame, list[str]]:
    sw = _search_wide(level, topics).rename(columns={level: geo})
    base = [c for c in sw.columns if c not in (geo, "week_end")]
    sw = sw.sort_values([geo, "week_end"])
    new = {}
    g = sw.groupby(geo)
    for c in base:
        for lag in SEARCH_LAGS:
            new[f"{c}_l{lag}"] = g[c].shift(lag)
        for a in range(1, ahead + 1):  # search is published days after the week; outcomes 1+ weeks later
            new[f"{c}_a{a}"] = g[c].shift(-a)
    sw = pd.concat([sw[[geo, "week_end"]], pd.DataFrame(new)], axis=1)
    return panel.merge(sw, on=[geo, "week_end"], how="left"), list(new)


# ------------------------------------------------------------------ Tier 1 / Tier 2 direct forecaster
def direct_forecast(panel: pd.DataFrame, geo: str, kind: str, search_cols: list[str], extra: list[str] | None = None,
                    label: str = "") -> dict:
    """panel: geo, week_end, y, search columns. kind: 'pct' | 'rate' | 'count'.
    Returns metrics, h=1 backtest predictions, forecasts (from each geo's latest week), chosen model per horizon."""
    df = panel.sort_values([geo, "week_end"]).copy()
    g = df.groupby(geo)
    count = kind == "count"
    df["u0"] = _fwd(df.y, kind)
    df["u1"], df["u2"], df["u3"] = g.u0.shift(1), g.u0.shift(2), g.u0.shift(3)
    df["d1"] = df.u0 - df.u1
    df["m4"] = g.u0.transform(lambda s: s.rolling(4, min_periods=2).mean())
    woy = df.week_end.dt.isocalendar().week.astype(float)
    df["sin"], df["cos"] = np.sin(2 * np.pi * woy / 52.18), np.cos(2 * np.pi * woy / 52.18)
    base = ["u0", "u1", "u2", "u3", "d1", "m4", "sin", "cos", *(extra or [])]
    for h in HORIZONS:
        df[f"y_h{h}"] = g.y.shift(-h)
        df[f"u_h{h}"] = g.u0.shift(-h)
    df["season"] = season_of(df.week_end)
    df["cap"] = g.y.transform("max") * 2 + 5  # counts: never forecast more than twice the place's worst week (+5)
    has_search = df[search_cols].notna().any(axis=1) if search_cols else pd.Series(False, index=df.index)
    variants = {"ar": base, "ar_search": base + search_cols} if search_cols else {"ar": base}

    def fit_predict(train, test, cols, h):
        tr = train.dropna(subset=["u0", f"y_h{h}"])
        if count:
            m = _hgb("poisson").fit(tr[cols], tr[f"y_h{h}"])
            return np.minimum(m.predict(test[cols]), test.cap.to_numpy())
        m = _hgb().fit(tr[cols], tr[f"u_h{h}"] - tr.u0)
        return _inv(test.u0.to_numpy() + m.predict(test[cols]), kind)

    def persistence(test):
        return np.expm1(test.m4.to_numpy()).clip(min=0) if count else test.y.to_numpy()

    metrics, preds, resid = [], [], {}
    for h in HORIZONS:
        for s in TEST_SEASONS:
            start = pd.Timestamp(f"{s}-08-01")
            train = df[df.week_end + pd.Timedelta(weeks=h) < start]
            test = df[(df.season == s) & has_search].dropna(subset=["u0", f"y_h{h}"])
            if test.empty or train.dropna(subset=["u0", f"y_h{h}"]).shape[0] < MIN_TRAIN:
                continue
            if search_cols and train[has_search.reindex(train.index)].dropna(subset=["u0", f"y_h{h}"]).shape[0] < MIN_TRAIN:
                continue
            y = test[f"y_h{h}"].to_numpy()
            out = {"persistence": persistence(test)}
            for name, cols in variants.items():
                out[name] = fit_predict(train, test, cols, h)
            for name, yhat in out.items():
                metrics.append({"h": h, "season": s, "model": name, "n": len(test), "mae": float(np.mean(np.abs(y - yhat)))})
                resid.setdefault((name, h), []).append(y - yhat)
                if h == 1:
                    preds.append(pd.DataFrame({geo: test[geo].to_numpy(), "target_week": (test.week_end + pd.Timedelta(weeks=1)).to_numpy(),
                                               "model": name, "predicted": yhat, "actual": y}))
    m = pd.DataFrame(metrics)
    chosen, skill = {}, {}
    if not m.empty:
        agg = m.groupby(["h", "model"]).apply(lambda x: np.average(x.mae, weights=x.n), include_groups=False).rename("mae").reset_index()
        for h, gg in agg.groupby("h"):
            best = gg.loc[gg.mae.idxmin(), "model"]
            chosen[int(h)] = best
            p = gg.set_index("model").mae
            skill[int(h)] = {k: float(1 - p[k] / p["persistence"]) for k in p.index}
    # final fit on everything, forecast from each geo's latest observed week
    latest = df.dropna(subset=["u0"]).sort_values("week_end").groupby(geo).tail(1)
    fc = []
    for h in HORIZONS:
        best = chosen.get(h, "persistence")
        if best == "persistence":
            yhat = persistence(latest)
        else:
            yhat = fit_predict(df, latest, variants[best], h)
        r = np.concatenate(resid.get((best, h), [np.zeros(1)]))
        lo, hi = (np.nanquantile(r, [0.1, 0.9]) if len(r) > 20 else (0.0, 0.0))
        fc.append(pd.DataFrame({geo: latest[geo].to_numpy(), "h": h, "model": best,
                                "origin_week": latest.week_end.to_numpy(),
                                "target_week": (latest.week_end + pd.Timedelta(weeks=h)).to_numpy(),
                                "last_value": latest.y.to_numpy(), "predicted": yhat,
                                "lo80": np.clip(yhat + lo, 0, None), "hi80": np.clip(yhat + hi, 0, None)}))
    return {"label": label, "metrics": m, "backtest": pd.concat(preds, ignore_index=True) if preds else pd.DataFrame(),
            "forecast": pd.concat(fc, ignore_index=True), "chosen": chosen, "skill": skill}


def seasonal_normal(panel: pd.DataFrame, geo: str, weeks, geos) -> np.ndarray:
    """Average of the same week (+-1) in the previous two years: what's normal for that time of year."""
    tgt = pd.DataFrame({geo: np.asarray(geos), "wk": pd.to_datetime(np.asarray(weeks))})
    ref = panel[[geo, "week_end", "y"]].drop_duplicates([geo, "week_end"])
    cols = []
    for o in (52, 104):
        for d in (-1, 0, 1):
            k = tgt.assign(week_end=tgt.wk - pd.Timedelta(weeks=o + d)).merge(ref, on=[geo, "week_end"], how="left")
            cols.append(k.y.to_numpy(dtype=float))
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.vstack(cols), axis=0)


# ------------------------------------------------------------------ Tier 4 borrowed effects
def elasticities(t1: dict, t2: dict) -> tuple[pd.DataFrame, dict[int, float]]:
    """Search effect per topic: slope of next week's outcome anomaly (vs same weeks in prior years) on this week's
    surge Z, pooled over places. Then group averages for topics without data, and how long surges last."""
    rows = []
    for key, panel, geo in [*t1.values(), *t2.values()]:
        p = panel.sort_values([geo, "week_end"]).copy()
        p["y_next"] = p.groupby(geo).y.shift(-1)
        p["normal"] = seasonal_normal(p, geo, p.week_end + pd.Timedelta(weeks=1), p[geo])
        zc = f"Z_{key}_l0"
        d = p.dropna(subset=["y_next", "normal", zc])
        if len(d) < 100:
            continue
        delta = max(float(d.y.quantile(0.25)), 0.05)
        a = np.log(d.y_next + delta) - np.log(d.normal + delta)
        z = d[zc].clip(-5, 8)
        slope = float(np.cov(z, a)[0, 1] / np.var(z)) if np.var(z) > 0 else np.nan
        rows.append({"topic": key, "group": TOPIC_BY_KEY[key].group, "elasticity": float(np.clip(slope, 0, 0.6)), "n": len(d)})
    el = pd.DataFrame(rows)
    f = pd.read_parquet(INTERIM / "search_features_dma.parquet", columns=["dma", "topic", "week_end", "Z"]).dropna()
    w = f.pivot_table(index="week_end", columns=["dma", "topic"], values="Z")
    phi = {h: float(np.nanmean([w.iloc[:, i].autocorr(h) for i in range(0, w.shape[1], 7)])) for h in HORIZONS}
    return el, phi


# ------------------------------------------------------------------ run everything
def run(log=print) -> dict:
    dma = pd.read_parquet(INTERIM / "dma.parquet")
    ds = pd.read_parquet(INTERIM / "dma_state.parquet")
    feats = pd.read_parquet(INTERIM / "search_features_dma.parquet")
    latest_week = feats.week_end.max()
    now = feats[feats.week_end == latest_week].set_index(["dma", "topic"])
    topics = [t.key for t in TOPICS]
    results, t1_panels, t2_panels = {}, {}, {}

    # ---- Tier 1, DMA: NSSP % of ER visits
    dw = pd.read_parquet(INTERIM / "dma_week.parquet")
    for t in TOPICS:
        if not t.nssp:
            continue
        panel = dw[["dma", "week_end", t.nssp]].rename(columns={t.nssp: "y"}).dropna()
        panel, scols = _add_search(panel, "dma", "dma", [t.key, "care_seeking"], ahead=0)
        r = direct_forecast(panel, "dma", "pct", scols, label=f"{t.label}: % of ER visits")
        results[f"er|{t.key}"] = r
        t1_panels[f"er|{t.key}"] = (t.key, panel, "dma")
        log(f"  T1 ER {t.key}: chosen {r['chosen']}")
    # ---- Tier 1, state: NHSN admissions per 100k
    sw = pd.read_parquet(INTERIM / "state_week.parquet")
    for t in TOPICS:
        if not t.nhsn:
            continue
        panel = sw[["state", "week_end", t.nhsn]].rename(columns={t.nhsn: "y"}).dropna()
        panel, scols = _add_search(panel, "state", "state", [t.key], ahead=1)
        r = direct_forecast(panel, "state", "rate", scols, label=f"{t.label}: hospital admissions per 100k")
        results[f"adm|{t.key}"] = r
        t1_panels[f"adm|{t.key}"] = (t.key, panel, "state")
        log(f"  T1 admissions {t.key}: chosen {r['chosen']}")
    # ---- Tier 2, state: NNDSS cases
    nn = pd.read_parquet(INTERIM / "nndss_week.parquet")
    acs = pd.read_parquet(INTERIM / "state_acs.parquet")
    lpop = np.log(acs[acs.acs_vintage == acs.acs_vintage.max()].set_index("state")["population"])
    for t in TOPICS:
        if tier(t) != 2:
            continue
        panel = nn[nn.topic == t.key][["state", "week_end", "cases"]].rename(columns={"cases": "y"}).dropna()
        if panel.y.sum() < 50:
            continue
        panel["lpop"] = panel.state.map(lpop)
        panel, scols = _add_search(panel, "state", "state", [t.key], ahead=1)
        r = direct_forecast(panel, "state", "count", scols, extra=["lpop"], label=f"{t.label}: reported cases")
        results[f"cases|{t.key}"] = r
        t2_panels[f"cases|{t.key}"] = (t.key, panel, "state")
        log(f"  T2 cases {t.key}: chosen {r['chosen']}")
    # ---- total load
    load = pd.read_parquet(INTERIM / "state_load.parquet")[["state", "week_end", "occ_pct"]].rename(columns={"occ_pct": "y"}).dropna()
    lpanel, lcols = _add_search(load, "state", "state", topics, ahead=1)
    zc = [c for c in lcols if c.startswith("Z_") and (c.endswith("_l0") or c.endswith("_a1"))]
    tl = direct_forecast(lpanel, "state", "pct", zc, label="All-cause inpatient beds occupied (%)")
    log(f"  total load: chosen {tl['chosen']}")
    # ---- Tier 4
    el, phi = elasticities(t1_panels, t2_panels)
    by_group = el.groupby("group").apply(lambda g: pd.Series({"mean": np.average(g.elasticity, weights=g.n), "sd": g.elasticity.std(ddof=0)}), include_groups=False)
    overall = {"mean": float(np.average(el.elasticity, weights=el.n)), "sd": float(el.elasticity.std(ddof=0))}

    # ---- assemble the outlook: one row per DMA x topic
    outlook = assemble(dma, ds, now, latest_week, results, tl, el, by_group, overall, phi)
    PROCESSED.mkdir(exist_ok=True)
    outlook.to_parquet(PROCESSED / "dma_outlook.parquet", index=False)
    tl["forecast"].to_parquet(PROCESSED / "load_forecast.parquet", index=False)
    recent = feats[feats.week_end > latest_week - pd.Timedelta(weeks=104)][["dma", "topic", "week_end", "v", "Z", "V"]]
    recent.to_parquet(PROCESSED / "search_recent.parquet", index=False)
    fcs, bts, mets = [], [], []
    for key, r in results.items():
        kind, topic = key.split("|")
        geo = "dma" if kind == "er" else "state"
        fcs.append(r["forecast"].rename(columns={geo: "geo"}).assign(series=key, geo_level=geo, geo=lambda d: d.geo.astype(str)))
        if not r["backtest"].empty:
            bts.append(r["backtest"].rename(columns={geo: "geo"}).assign(series=key, geo=lambda d: d.geo.astype(str)))
        if not r["metrics"].empty:
            mets.append(r["metrics"].assign(series=key, topic=topic, kind=kind))
    pd.concat(fcs, ignore_index=True).to_parquet(PROCESSED / "series_forecast.parquet", index=False)
    pd.concat(bts, ignore_index=True).to_parquet(PROCESSED / "series_backtest.parquet", index=False)
    met = pd.concat(mets + [tl["metrics"].assign(series="load|all", topic="all", kind="load")], ignore_index=True)
    met.to_parquet(PROCESSED / "super_metrics.parquet", index=False)
    info = {
        "run_at": dt.datetime.now().isoformat(timespec="seconds"), "latest_search_week": str(latest_week.date()),
        "series": {k: {"label": r["label"], "chosen": r["chosen"], "skill": r["skill"]} for k, r in results.items()},
        "load": {"label": tl["label"], "chosen": tl["chosen"], "skill": tl["skill"]},
        "elasticities": el.to_dict(orient="records"),
        "group_elasticity": {g: {"mean": float(v["mean"]), "sd": float(v["sd"])} for g, v in by_group.iterrows()},
        "overall_elasticity": overall, "surge_persistence": phi,
        "search_source": json.loads((INTERIM / "search_source.json").read_text()) if (INTERIM / "search_source.json").exists() else None,
    }
    (PROCESSED / "super_info.json").write_text(json.dumps(info, indent=2, default=str))
    return info


def _wavg(values, weights) -> float:
    v, w = np.asarray(values, float), np.asarray(weights, float)
    m = np.isfinite(v) & np.isfinite(w)
    return float(np.average(v[m], weights=w[m])) if m.any() and w[m].sum() > 0 else float("nan")


def assemble(dma, ds, now, latest_week, results, tl, el, by_group, overall, phi) -> pd.DataFrame:
    base = pd.read_parquet(INTERIM / "dma_baseline.parquet").set_index(["dma", "topic"])["yearly_adm"].to_dict()
    sw = pd.read_parquet(INTERIM / "state_week.parquet")
    dw = pd.read_parquet(INTERIM / "dma_week.parquet")
    nn = pd.read_parquet(INTERIM / "nndss_week.parquet")
    pop = dma.set_index("dma")["population"]
    el_by_topic = el.set_index("topic").elasticity.to_dict()
    # state-level forecasts with "normal for this week", computed once
    prep = {}
    for key, r in results.items():
        kind, topic = key.split("|")
        t = TOPIC_BY_KEY[topic]
        fc = r["forecast"].copy()
        if kind == "adm":
            panel = sw[["state", "week_end", t.nhsn]].rename(columns={t.nhsn: "y"}).dropna()
        elif kind == "cases":
            panel = nn[nn.topic == topic][["state", "week_end", "cases"]].rename(columns={"cases": "y"}).dropna()
        else:
            panel = None
        if panel is not None:
            fc["normal"] = seasonal_normal(panel, "state", fc.target_week, fc.state)
        prep[key] = fc
    # recent ER share per DMA and per state (last 4 weeks), for the local adjustment of state admissions
    er_cols = [t.nssp for t in TOPICS if t.nssp]
    dma_er = {c: dw.dropna(subset=[c]).sort_values("week_end").groupby("dma").tail(4).groupby("dma")[c].mean() for c in er_cols}
    st_er = {c: sw.dropna(subset=[c]).sort_values("week_end").groupby("state").tail(4).groupby("state")[c].mean() for c in er_cols}
    rows = []
    for d in dma.itertuples():
        states = ds[ds.dma == d.dma].set_index("state")
        for t in TOPICS:
            key = (d.dma, t.key)
            z = now.loc[key] if key in now.index else None
            row = {"dma": d.dma, "topic": t.key, "label": t.label, "group": t.group, "group_label": GROUPS[t.group],
                   "tier": tier(t), "Z": None if z is None else float(z.Z), "Zloc": None if z is None else float(z.Zloc),
                   "V": None if z is None else float(z.V), "measure": None, "unit": None, "now": None, "normal_h1": None,
                   "validated": False, "model": None}
            for h in HORIZONS:
                row[f"pred_h{h}"] = row[f"lo_h{h}"] = row[f"hi_h{h}"] = row[f"excess_adm_h{h}"] = None
            yearly = base.get(key)
            weekly_base = yearly / 52 if yearly else None
            if t.nhsn and f"adm|{t.key}" in prep:
                f = prep[f"adm|{t.key}"]
                f = f[f.state.isin(states.index)]
                ratio = 1.0
                if t.nssp:
                    dv = dma_er[t.nssp].get(d.dma, np.nan)
                    sv = _wavg(st_er[t.nssp].reindex(states.index), states["pop"])
                    if dv == dv and sv == sv and sv > 0:
                        ratio = float(np.clip(dv / sv, 0.5, 2.0))
                if len(f):
                    scale = pop[d.dma] / 1e5 * ratio
                    chosen = results[f"adm|{t.key}"]["chosen"]
                    row.update(measure="Hospital admissions per week", unit="admissions", tier=1, model=chosen.get(1),
                               validated=chosen.get(1) == "ar_search")
                    for h in HORIZONS:
                        fh = f[f.h == h]
                        w = states["pop"].reindex(fh.state).to_numpy()
                        pred, nrm = _wavg(fh.predicted, w) * scale, _wavg(fh.normal, w) * scale
                        row[f"pred_h{h}"] = pred
                        row[f"lo_h{h}"], row[f"hi_h{h}"] = _wavg(fh.lo80, w) * scale, _wavg(fh.hi80, w) * scale
                        row[f"excess_adm_h{h}"] = pred - nrm if nrm == nrm else None
                        if h == 1:
                            row["normal_h1"] = nrm if nrm == nrm else None
                            row["now"] = _wavg(fh.last_value, w) * scale
            elif t.nssp and f"er|{t.key}" in prep:
                f = prep[f"er|{t.key}"]
                f = f[f.dma == d.dma]
                if len(f):
                    chosen = results[f"er|{t.key}"]["chosen"]
                    row.update(measure="% of ER visits", unit="pct", tier=1, model=chosen.get(1),
                               now=float(f.last_value.iloc[0]), validated=chosen.get(1) == "ar_search")
                    for h in HORIZONS:
                        fh = f[f.h == h].iloc[0]
                        row[f"pred_h{h}"], row[f"lo_h{h}"], row[f"hi_h{h}"] = float(fh.predicted), float(fh.lo80), float(fh.hi80)
            elif tier(t) == 2 and f"cases|{t.key}" in prep:
                f = prep[f"cases|{t.key}"]
                f = f[f.state.isin(states.index)]
                if len(f):
                    # each state's cases shared to this DMA by population x how much more it is searching
                    zl = row["Zloc"] if row["Zloc"] is not None and row["Zloc"] == row["Zloc"] else 0.0
                    share = states["share_of_state"] * float(np.exp(0.15 * np.clip(zl, -3, 6)))
                    hs = [HOSP_SHARE.get(lab) for lab in t.nndss]
                    hshare = float(np.mean(hs)) if all(x is not None for x in hs) else None
                    chosen = results[f"cases|{t.key}"]["chosen"]
                    row.update(measure="Reported cases per week", unit="cases", tier=2, model=chosen.get(1),
                               validated=chosen.get(1) == "ar_search")
                    for h in HORIZONS:
                        fh = f[f.h == h]
                        sh = share.reindex(fh.state).fillna(0).to_numpy()
                        pred = float(np.nansum(fh.predicted.to_numpy() * sh))
                        nrm = float(np.nansum(fh.normal.to_numpy() * sh))
                        row[f"pred_h{h}"] = pred
                        row[f"lo_h{h}"], row[f"hi_h{h}"] = float(np.nansum(fh.lo80.to_numpy() * sh)), float(np.nansum(fh.hi80.to_numpy() * sh))
                        if hshare is not None:
                            row[f"excess_adm_h{h}"] = (pred - nrm) * hshare
                        if h == 1:
                            row["normal_h1"] = nrm
                            row["now"] = float(np.nansum(fh.last_value.to_numpy() * sh))
            if row["measure"] is None and weekly_base is not None and z is not None and z.Z == z.Z:
                # Tier 4 (or a tier 1-2 topic without a usable forecast here): borrowed search effect
                e = el_by_topic.get(t.key)
                src = "own" if e is not None else "group" if t.group in by_group.index else "overall"
                mu = e if e is not None else float(by_group.loc[t.group, "mean"]) if src == "group" else overall["mean"]
                sd = float(by_group.loc[t.group, "sd"]) if src != "overall" else overall["sd"]
                zz = float(np.clip(z.Z, -3, 8))
                row.update(measure="Hospital admissions per week (estimated)", unit="admissions", tier=4,
                           model=f"borrowed ({src})", now=weekly_base, normal_h1=weekly_base)
                for h in HORIZONS:
                    k = phi[h] * zz
                    row[f"pred_h{h}"] = weekly_base * float(np.exp(mu * k))
                    row[f"lo_h{h}"] = weekly_base * float(np.exp(max(mu - sd, 0) * k))
                    row[f"hi_h{h}"] = weekly_base * float(np.exp((mu + sd) * k))
                    row[f"excess_adm_h{h}"] = row[f"pred_h{h}"] - weekly_base
            if row["measure"] is None:
                row["measure"] = "Search surge only (no hospital data for this topic)"
            rows.append(row)
    out = pd.DataFrame(rows)
    out["latest_search_week"] = latest_week
    return out
