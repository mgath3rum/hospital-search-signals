"""Address -> media market (DMA).

1. The US Census Bureau geocoder (free, no key) turns the address into a point, which is placed inside a DMA boundary.
2. If that fails (no street number, no internet), the ZIP code or city/state is matched against the CMS hospital list,
   whose hospitals already have a DMA.
"""
from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd
import requests
from fastapi import APIRouter, HTTPException, Query
from shapely import Point

from ..config import INTERIM, STATE_BY_ABBR

router = APIRouter(prefix="/api")
CENSUS_URL = "https://geocoding.geo.census.gov/geocoder/locations/onelineaddress"
STATE_RE = re.compile(r"\b(" + "|".join(STATE_BY_ABBR) + r")\b")
ZIP_RE = re.compile(r"\b(\d{5})(?:-\d{4})?\b")


@lru_cache(maxsize=1)
def _shapes():
    from ..geo import dma_shapes
    return dma_shapes()


@lru_cache(maxsize=1)
def _hospitals() -> pd.DataFrame:
    h = pd.read_parquet(INTERIM / "hospitals.parquet")
    d = pd.read_parquet(INTERIM / "hospital_dma.parquet")[["ccn", "dma"]]
    return h.merge(d, on="ccn")


def dma_at(lon: float, lat: float) -> int | None:
    """DMA containing the point; the nearest one if it falls just outside every boundary (coast, simplified edges)."""
    p = Point(lon, lat)
    shapes = _shapes()
    for code, shape in shapes.items():
        if shape.contains(p):
            return code
    code, dist = min(((c, s.distance(p)) for c, s in shapes.items()), key=lambda x: x[1])
    return code if dist < 0.5 else None  # ~50 km: farther than that is outside the lower 48


def geocode(address: str) -> dict | None:
    try:
        r = requests.get(CENSUS_URL, params={"address": address, "benchmark": "Public_AR_Current", "format": "json"}, timeout=8)
        r.raise_for_status()
        matches = r.json()["result"]["addressMatches"]
    except (requests.RequestException, KeyError, ValueError):
        return None
    if not matches:
        return None
    m = matches[0]
    return {"lon": m["coordinates"]["x"], "lat": m["coordinates"]["y"], "matched": m["matchedAddress"]}


def _majority(rows: pd.DataFrame) -> int | None:
    return int(rows.dma.mode().iloc[0]) if len(rows) else None


def fallback(address: str) -> tuple[int | None, str | None]:
    """ZIP code, then city + state, against the hospital list."""
    h = _hospitals()
    up = address.upper()
    z = ZIP_RE.search(up)
    if z:
        code = _majority(h[h.zip.astype(str).str.zfill(5) == z.group(1)])
        if code:
            return code, f"ZIP {z.group(1)}"
    st = STATE_RE.findall(up)
    if st:
        state = st[-1]
        in_state = h[h.state == state]
        for city in sorted(in_state.city.dropna().unique(), key=len, reverse=True):
            if re.search(rf"\b{re.escape(city)}\b", up):
                return _majority(in_state[in_state.city == city]), f"{city.title()}, {state}"
    return None, None


@router.get("/locate")
def locate(address: str = Query(..., min_length=3, max_length=200)):
    from .dma import _dma_row
    g = geocode(address)
    code, how, point = None, None, None
    if g:
        code = dma_at(g["lon"], g["lat"])
        how, point = g["matched"], {"lon": g["lon"], "lat": g["lat"]}
    if code is None:
        code, how = fallback(address)
    if code is None:
        raise HTTPException(404, "Couldn't place that address. Try a full street address with city, state and ZIP.")
    return {"dma": _dma_row(code), "matched": how, "point": point, "method": "address" if point else "zip_or_city"}
