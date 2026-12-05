"""DMA (Nielsen media market) geography: the regions the app and the models work in.

Google Trends breaks the US down by DMA, so a "hospital region" is a DMA. Census and CDC data come by tract,
county and state, so everything is mapped to DMAs by population:

  each 2020 census tract's internal point is placed inside a DMA boundary (spatial join), and tract
  populations (CDC PLACES) are summed, giving county -> DMA and state -> DMA population weights.

Source of DMA boundaries: an unofficial community TopoJSON of Nielsen DMAs (raw/dma/, see _download_log.tsv).
It covers the 206 DMAs of the lower 48; Alaska and Hawaii's four DMAs are not included.

Outputs (interim/):
  dma.parquet          dma, name, rank, population, main_state, states
  county_dma.parquet   county_fips, dma, pop            (population of the county living in that DMA)
  dma_state.parquet    dma, state, pop, share_of_dma, share_of_state
  hospital_dma.parquet ccn, county_fips, dma
"""
from __future__ import annotations

import io
import json
import re
import zipfile

import numpy as np
import pandas as pd
import shapefile
from shapely import STRtree, points
from shapely.geometry import MultiPolygon, Polygon

from .config import INTERIM, RAW, STATE_BY_FIPS

DMA_DIR = RAW / "dma"
NO_DMA_SHAPES = {"02", "15"}  # Alaska, Hawaii: not in the boundary file
PLACES_TRACT = RAW / "cdc_places_tract" / "PLACES_tract_GIS_2025release_yjkw-uj5s.csv"
PLACES_TRACT_2020_CODES = RAW / "cdc_places_tract" / "PLACES_tract_GIS_2023release_hky2-3tpn.csv"


# ------------------------------------------------------------------ TopoJSON -> shapely
def _decode_arcs(topo: dict) -> list[np.ndarray]:
    sx, sy = topo["transform"]["scale"]
    tx, ty = topo["transform"]["translate"]
    out = []
    for arc in topo["arcs"]:
        a = np.cumsum(np.asarray(arc, dtype=float), axis=0)
        out.append(np.column_stack([a[:, 0] * sx + tx, a[:, 1] * sy + ty]))
    return out


def _ring(arcs: list[np.ndarray], idx: list[int]) -> np.ndarray:
    parts = []
    for i in idx:
        a = arcs[i] if i >= 0 else arcs[~i][::-1]
        parts.append(a if not parts else a[1:])
    return np.vstack(parts)


def dma_shapes() -> dict[int, MultiPolygon]:
    topo = json.loads((DMA_DIR / "nielsentopo.json").read_text())
    arcs = _decode_arcs(topo)
    shapes = {}
    for g in topo["objects"]["nielsen_dma"]["geometries"]:
        polys = g["arcs"] if g["type"] == "MultiPolygon" else [g["arcs"]]
        geoms = []
        for p in polys:
            rings = [_ring(arcs, r) for r in p]
            geoms.append(Polygon(rings[0], rings[1:]).buffer(0))
        shapes[int(g["id"])] = MultiPolygon([q for gg in geoms for q in (gg.geoms if hasattr(gg, "geoms") else [gg])])
    return shapes


# The community boundary file swaps the labels of these two markets (the shapes are right).
NAME_FIX = {538: "Rochester, NY", 611: "Rochester, MN-Mason City, IA-Austin, MN"}


def dma_names() -> pd.DataFrame:
    tv = json.loads((DMA_DIR / "tv.json").read_text())
    topo = json.loads((DMA_DIR / "nielsentopo.json").read_text())
    long_names = {int(g["id"]): g["properties"].get("dma1") for g in topo["objects"]["nielsen_dma"]["geometries"]}
    long_names.update(NAME_FIX)
    rows = []
    for code, r in tv.items():
        c = int(code)
        rows.append({"dma": c, "name": long_names.get(c) or r["Designated Market Area (DMA)"], "rank": int(r["Rank"])})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ tracts -> DMAs
def _tract_points() -> pd.DataFrame:
    frames = []
    for z in sorted((RAW / "tiger_2020_tract").glob("tl_2020_*_tract.zip")):
        fips = z.name.split("_")[2]
        if fips not in STATE_BY_FIPS or fips in NO_DMA_SHAPES:
            continue
        with zipfile.ZipFile(z) as zf:
            dbf = zf.read(f"tl_2020_{fips}_tract.dbf")
        r = shapefile.Reader(dbf=io.BytesIO(dbf))
        names = [f[0] for f in r.fields[1:]]
        recs = pd.DataFrame(r.records(), columns=names)
        frames.append(pd.DataFrame({"tract": recs.GEOID.astype(str),
                                    "lat": recs.INTPTLAT.astype(float), "lon": recs.INTPTLON.astype(float)}))
    return pd.concat(frames, ignore_index=True)


def build_tract_dma() -> pd.DataFrame:
    pts = _tract_points()
    shapes = dma_shapes()
    codes = list(shapes)
    tree = STRtree([shapes[c] for c in codes])
    geoms = points(pts.lon.to_numpy(), pts.lat.to_numpy())
    hit_pt, hit_poly = tree.query(geoms, predicate="within")
    dma = np.full(len(pts), -1)
    dma[hit_pt] = np.asarray(codes)[hit_poly]
    # Points just outside every boundary (coast, simplified edges): nearest DMA
    miss = np.where(dma < 0)[0]
    if len(miss):
        near = tree.nearest(geoms[miss])
        dma[miss] = np.asarray(codes)[near]
    pts["dma"] = dma
    pop = pd.read_csv(PLACES_TRACT, usecols=["TractFIPS", "TotalPopulation"], dtype={"TractFIPS": str})
    # Connecticut renumbered its tracts (counties -> planning regions) in 2022; the 2023 PLACES release still
    # uses the 2020 census codes, so it fills any tract the 2025 release can't match.
    old = pd.read_csv(PLACES_TRACT_2020_CODES, usecols=["TractFIPS", "TotalPopulation"], dtype={"TractFIPS": str})
    pop = pd.concat([pop, old[~old.TractFIPS.isin(pop.TractFIPS)]], ignore_index=True)
    pop["tract"] = pop.TractFIPS.str.zfill(11)
    pts = pts.merge(pop[["tract", "TotalPopulation"]].drop_duplicates("tract"), on="tract", how="left")
    pts["pop"] = pts.TotalPopulation.fillna(0).clip(lower=0)
    pts["county_fips"] = pts.tract.str[:5]
    pts["state"] = pts.tract.str[:2].map(lambda f: STATE_BY_FIPS[f].abbr)
    return pts[["tract", "county_fips", "state", "dma", "pop"]]


# ------------------------------------------------------------------ hospitals -> DMAs
def _norm_county(name: str) -> str:
    s = (name or "").lower()
    s = re.sub(r"\b(county|parish|borough|census area|city and borough|municipality)\b", "", s)
    s = s.replace("saint ", "st ").replace("st. ", "st ").replace("ste. ", "ste ")
    return re.sub(r"[^a-z]", "", s)


def build_hospital_dma(county_dma: pd.DataFrame) -> pd.DataFrame:
    hosp = pd.read_parquet(INTERIM / "hospitals.parquet")
    places = pd.read_csv(PLACES_TRACT, usecols=["StateAbbr", "CountyName", "CountyFIPS"], dtype={"CountyFIPS": str})
    places = places.drop_duplicates()
    places["key"] = places.StateAbbr + "|" + places.CountyName.map(_norm_county)
    lookup = dict(zip(places.key, places.CountyFIPS.str.zfill(5)))
    hosp["county_fips"] = (hosp.state + "|" + hosp.county.fillna("").map(_norm_county)).map(lookup)
    # A county split between DMAs goes to the DMA holding most of its people
    main = county_dma.sort_values("pop").groupby("county_fips").tail(1).set_index("county_fips")["dma"]
    hosp["dma"] = hosp.county_fips.map(main)
    # Unmatched county names: the DMA with most of that state's people (rare; logged by build())
    state_main = (county_dma.assign(state=county_dma.county_fips.str[:2].map(lambda f: STATE_BY_FIPS[f].abbr))
                  .groupby(["state", "dma"], as_index=False)["pop"].sum().sort_values("pop").groupby("state").tail(1)
                  .set_index("state")["dma"])
    hosp["dma_matched"] = hosp.dma.notna()
    hosp["dma"] = hosp.dma.fillna(hosp.state.map(state_main))
    return hosp[["ccn", "county_fips", "dma", "dma_matched"]].dropna(subset=["dma"]).astype({"dma": int})


def build(log=print) -> dict[str, int]:
    tracts = build_tract_dma()
    county_dma = tracts.groupby(["county_fips", "dma"], as_index=False)["pop"].sum()
    dma_state = tracts.groupby(["dma", "state"], as_index=False)["pop"].sum()
    dma_state["share_of_dma"] = dma_state["pop"] / dma_state.groupby("dma")["pop"].transform("sum")
    dma_state["share_of_state"] = dma_state["pop"] / dma_state.groupby("state")["pop"].transform("sum")
    names = dma_names()
    dpop = dma_state.groupby("dma", as_index=False)["pop"].sum().rename(columns={"pop": "population"})
    main = dma_state.sort_values("pop").groupby("dma").tail(1)[["dma", "state"]].rename(columns={"state": "main_state"})
    states = (dma_state[dma_state.share_of_dma >= 0.02].sort_values("pop", ascending=False)
              .groupby("dma")["state"].apply(lambda s: ",".join(s)).rename("states").reset_index())
    dma = names.merge(dpop, on="dma").merge(main, on="dma").merge(states, on="dma")
    INTERIM.mkdir(exist_ok=True)
    dma.to_parquet(INTERIM / "dma.parquet", index=False)
    county_dma.to_parquet(INTERIM / "county_dma.parquet", index=False)
    dma_state.to_parquet(INTERIM / "dma_state.parquet", index=False)
    hd = build_hospital_dma(county_dma)
    hd.to_parquet(INTERIM / "hospital_dma.parquet", index=False)
    log(f"  hospitals matched to a county: {hd.dma_matched.mean():.1%}")
    return {"dmas": len(dma), "counties": county_dma.county_fips.nunique(), "hospitals": len(hd),
            "population": int(dma.population.sum())}
