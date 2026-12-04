"""Google Trends API client and collector.

Google's official Trends API is in alpha (announced July 2025) and only open to approved testers.
What Google has said publicly:
  * data covers a rolling window of 1,800 days (about 5 years), up to 2 days ago
  * daily, weekly, monthly and yearly aggregation
  * region and sub-region (ISO 3166-2, e.g. US-NY) breakdowns, so US states work
  * values are scaled consistently across requests (not 0-100 per request), so series from
    different requests can be compared and no stitching is needed

Google has NOT published the endpoint paths, parameter names, auth method or response format;
they come with alpha access. Everything that depends on them is in API_SPEC below and in the
two `_parse_*` functions, so adapting to the real API means editing this file only. The defaults
are placeholders. Run `python -m htm trends google check` after you have access: it sends one
small request and prints what came back.

Nothing here runs unless you call it: `plan` sends no requests.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import requests

from ..config import RAW, STATE_BY_ABBR, STATES
from ..terms import all_terms, weekly_terms
from . import store

CACHE = RAW / "google_trends_api" / "responses"
WINDOW_DAYS = 1800  # Google's rolling window
LAG_DAYS = 2  # data runs "up to just 2 days ago"
MAP_YEARS = (2022, 2023, 2024, 2025, 2026)

# ---------------------------------------------------------------------------------------------
# Everything that depends on Google's unpublished reference docs. PLACEHOLDERS: replace them
# with the real names from your alpha onboarding docs. Each can also be set in .env.
# ---------------------------------------------------------------------------------------------
API_SPEC = {
    "base_url": os.getenv("GOOGLE_TRENDS_API_BASE", "https://trends.googleapis.com/v1alpha"),
    "timeline_path": os.getenv("GOOGLE_TRENDS_TIMELINE_PATH", "/timelines"),  # interest over time
    "regions_path": os.getenv("GOOGLE_TRENDS_REGIONS_PATH", "/regions"),  # interest by sub-region
    "terms_param": "terms",  # repeated query parameter, one per term
    "geo_param": "geo",  # ISO 3166-1/2 code: "US", "US-NY"
    "start_param": "startDate",  # YYYY-MM-DD
    "end_param": "endDate",
    "resolution_param": "resolution",
    "weekly": "WEEK",
    "subregion_param": "resolution",  # regions call: which level to break down by
    "subregion": "SUB_REGION",
    "max_terms": int(os.getenv("GOOGLE_TRENDS_MAX_TERMS", "5")),  # terms per request
}


def credentials() -> dict[str, str]:
    """API key and/or OAuth access token from .env. Google hasn't said which the alpha uses."""
    out = {}
    if os.getenv("GOOGLE_TRENDS_API_KEY"):
        out["key"] = os.environ["GOOGLE_TRENDS_API_KEY"]
    if os.getenv("GOOGLE_TRENDS_ACCESS_TOKEN"):
        out["token"] = os.environ["GOOGLE_TRENDS_ACCESS_TOKEN"]
    return out


class GoogleTrendsError(RuntimeError):
    pass


class GoogleTrendsClient:
    def __init__(self, key: str | None = None, token: str | None = None, session=None, spec: dict | None = None,
                 max_retries: int = 4):
        if not key and not token:
            raise GoogleTrendsError("Set GOOGLE_TRENDS_API_KEY (or GOOGLE_TRENDS_ACCESS_TOKEN) in .env.")
        self.spec = {**API_SPEC, **(spec or {})}
        self.key = key
        self.session = session or requests.Session()
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"
        self.max_retries = max_retries

    def _get(self, path: str, params: list[tuple[str, str]]) -> dict:
        url = self.spec["base_url"].rstrip("/") + path
        if self.key:
            params = [*params, ("key", self.key)]
        for attempt in range(self.max_retries + 1):
            r = self.session.request("GET", url, params=params, timeout=60)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                time.sleep(2 ** attempt * 2)
                continue
            if r.status_code in (401, 403):
                raise GoogleTrendsError(f"{r.status_code} from Google: check the API key / token and that your "
                                        f"project has alpha access. {_short(r)}")
            if r.status_code == 404:
                raise GoogleTrendsError(f"404 for {url}: the endpoint path is a placeholder. Set it from your alpha "
                                        f"docs (API_SPEC in htm/trends/google.py, or GOOGLE_TRENDS_* in .env).")
            if r.status_code >= 400:
                raise GoogleTrendsError(f"{r.status_code} from Google: {_short(r)}")
            return r.json()
        raise GoogleTrendsError("Gave up after repeated rate-limit or server errors.")

    def _common(self, terms: list[str], geo: str, start: str, end: str) -> list[tuple[str, str]]:
        s = self.spec
        if len(terms) > s["max_terms"]:
            raise ValueError(f"At most {s['max_terms']} terms per request")
        return [*((s["terms_param"], t) for t in terms), (s["geo_param"], geo), (s["start_param"], start),
                (s["end_param"], end)]

    def timeline(self, terms: list[str], geo: str, start: str, end: str) -> dict:
        """Weekly interest over time for each term in one geography."""
        s = self.spec
        return self._get(s["timeline_path"], [*self._common(terms, geo, start, end), (s["resolution_param"], s["weekly"])])

    def regions(self, terms: list[str], geo: str, start: str, end: str) -> dict:
        """Interest for each term in each sub-region (US states) of `geo`, over the period."""
        s = self.spec
        return self._get(s["regions_path"], [*self._common(terms, geo, start, end), (s["subregion_param"], s["subregion"])])


def _short(r) -> str:
    try:
        return json.dumps(r.json())[:300]
    except ValueError:
        return (r.text or "")[:300]


# ---------------------------------------------------------------------------------------------
# Response parsing. Google hasn't published the format; these accept the common shapes
# ({"lines"/"timelines"/"series": [{"term": ..., "points": [{"date": ..., "value": ...}]}]})
# and fail loudly otherwise. Adjust here once you've seen a real response (`trends google check`).
# ---------------------------------------------------------------------------------------------
_SERIES_KEYS = ("lines", "timelines", "series", "timelineData", "results")
_POINT_KEYS = ("points", "values", "data", "timeline")
_DATE_KEYS = ("date", "startDate", "start_date", "time", "period", "weekStart")
_TERM_KEYS = ("term", "query", "keyword", "searchTerm")
_REGION_KEYS = ("geo", "region", "regionCode", "geoCode", "geo_id", "code")


def _first(d: dict, keys: tuple[str, ...]):
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return None


def _to_week_end(value) -> pd.Timestamp:
    """Google Trends weeks run Sunday-Saturday. Return the Saturday that ends the week."""
    if isinstance(value, dict):  # {"year":..,"month":..,"day":..}
        value = f"{value['year']}-{value['month']:02d}-{value['day']:02d}"
    d = pd.Timestamp(value)
    d = (d.tz_localize(None) if d.tzinfo else d).normalize()
    return d + pd.Timedelta(days=(5 - d.day_of_week) % 7)


def _parse_timeline(body: dict) -> list[tuple[str, pd.Timestamp, float]]:
    series = _first(body, _SERIES_KEYS)
    if not isinstance(series, list):
        raise GoogleTrendsError(f"Unrecognised timeline response (top-level keys: {list(body)[:10]}). "
                                f"Update _parse_timeline in htm/trends/google.py.")
    rows = []
    for line in series:
        term = _first(line, _TERM_KEYS)
        for p in _first(line, _POINT_KEYS) or []:
            date, value = _first(p, _DATE_KEYS), p.get("value")
            if date is None or term is None:
                raise GoogleTrendsError(f"Unrecognised point {p!r} in series for {term!r}.")
            rows.append((term, _to_week_end(date), None if value is None else float(value)))
    return rows


def _parse_regions(body: dict) -> list[tuple[str, str, float]]:
    """-> (term, state abbreviation, value). Accepts per-region or per-term nesting."""
    regions = _first(body, ("regions", "subRegions", "regionData", "results"))
    if not isinstance(regions, list):
        raise GoogleTrendsError(f"Unrecognised regions response (top-level keys: {list(body)[:10]}). "
                                f"Update _parse_regions in htm/trends/google.py.")
    rows = []
    for r in regions:
        code = _first(r, _REGION_KEYS)
        if code is not None:  # {"geo": "US-NY", "values": [{"term":..., "value":...}]}
            abbr = str(code).removeprefix("US-")
            for v in _first(r, ("values", "terms", "data")) or []:
                if abbr in STATE_BY_ABBR:
                    rows.append((_first(v, _TERM_KEYS), abbr, float(v["value"])))
        else:  # {"term": ..., "regions": [{"geo": "US-NY", "value": ...}]}
            term = _first(r, _TERM_KEYS)
            for v in _first(r, ("regions", "values", "data")) or []:
                abbr = str(_first(v, _REGION_KEYS)).removeprefix("US-")
                if abbr in STATE_BY_ABBR:
                    rows.append((term, abbr, float(v["value"])))
    return rows


# ---------------------------------------------------------------------------------------------
# Collection plan and cached pulls
# ---------------------------------------------------------------------------------------------
def window(today: dt.date | None = None) -> tuple[str, str]:
    today = today or dt.date.today()
    end = today - dt.timedelta(days=LAG_DAYS)
    start = today - dt.timedelta(days=WINDOW_DAYS - 1)
    start += dt.timedelta(days=(6 - start.weekday()) % 7)  # first full Sunday-Saturday week
    return start.isoformat(), end.isoformat()


@dataclass(frozen=True)
class Request:
    kind: str  # ts | national | map
    method: str  # timeline | regions
    geo: str  # "US" or "US-NY"
    terms: tuple[str, ...]
    start: str
    end: str
    year: int | None = field(default=None)

    @property
    def key(self) -> str:
        raw = json.dumps([self.method, self.geo, self.terms, self.start, self.end])
        return hashlib.sha1(raw.encode()).hexdigest()[:20]


def _chunks(items: list[str], n: int):
    for i in range(0, len(items), n):
        yield tuple(items[i:i + n])


def plan(today: dt.date | None = None, kinds: tuple[str, ...] = ("ts", "national", "map")) -> list[Request]:
    start, end = window(today)
    n = API_SPEC["max_terms"]
    out: list[Request] = []
    if "ts" in kinds:
        for s in STATES:
            out += [Request("ts", "timeline", f"US-{s.abbr}", c, start, end) for c in _chunks(weekly_terms(), n)]
    if "national" in kinds:
        out += [Request("national", "timeline", "US", c, start, end) for c in _chunks(all_terms(), n)]
    if "map" in kinds:
        for year in MAP_YEARS:
            y0, y1 = max(f"{year}-01-01", start), min(f"{year}-12-31", end)
            if y0 <= y1:
                out += [Request("map", "regions", "US", c, y0, y1, year) for c in _chunks(all_terms(), n)]
    return out


def cached(req: Request) -> Path:
    return CACHE / f"{req.key}.json"


def todo(reqs: list[Request]) -> list[Request]:
    return [r for r in reqs if not cached(r).exists()]


def pull(client: GoogleTrendsClient, reqs: list[Request], pause: float = 1.0, log=print) -> dict[str, int]:
    """Send each request not already cached; save each response as-is. Safe to stop and re-run."""
    CACHE.mkdir(parents=True, exist_ok=True)
    counts = {"saved": 0, "cached": 0}
    for i, req in enumerate(reqs, 1):
        path = cached(req)
        if path.exists():
            counts["cached"] += 1
            continue
        fn = client.timeline if req.method == "timeline" else client.regions
        body = fn(list(req.terms), req.geo, req.start, req.end)
        path.write_text(json.dumps({"request": req.__dict__, "fetched_at": dt.datetime.now().isoformat(timespec="seconds"),
                                    "response": body}))
        counts["saved"] += 1
        if i % 25 == 0:
            log(f"  {i}/{len(reqs)} {counts}")
        time.sleep(pause)
    return counts


def parse(directory: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    weekly, mp = [], []
    for p in sorted((directory or CACHE).glob("*.json")):
        saved = json.loads(p.read_text())
        req, body = saved["request"], saved["response"]
        if req["method"] == "timeline":
            geo = "US" if req["geo"] == "US" else req["geo"].removeprefix("US-")
            weekly += [{"week_end": w, "kind": req["kind"], "geo": geo, "term": t, "value": v} for t, w, v in _parse_timeline(body)]
        else:
            mp += [{"term": t, "year": req["year"], "state": s, "value": v} for t, s, v in _parse_regions(body)]
    w = pd.DataFrame(weekly, columns=store.WEEKLY_COLS)
    if len(w):  # a week can appear in two requests' edges: keep one value
        w = w.groupby(["kind", "geo", "term", "week_end"], as_index=False)["value"].mean()
    return w, pd.DataFrame(mp, columns=store.MAP_COLS)


def build(directory: Path | None = None) -> dict[str, int]:
    w, mp = parse(directory)
    if w.empty and mp.empty:
        raise GoogleTrendsError(f"No saved Google Trends responses in {directory or CACHE}. Run `trends google pull` first.")
    return store.write(w, mp, "google")


def check(client: GoogleTrendsClient, term: str = "flu symptoms", geo: str = "US-NY") -> dict:
    """One small request (about 3 months, one term) to confirm credentials and the response format."""
    end = dt.date.today() - dt.timedelta(days=LAG_DAYS)
    start = end - dt.timedelta(days=90)
    body = client.timeline([term], geo, start.isoformat(), end.isoformat())
    out = {"top_level_keys": list(body)[:10], "sample": json.dumps(body)[:600]}
    try:
        rows = _parse_timeline(body)
        out["parsed_points"] = len(rows)
        out["first"] = [(t, str(w.date()), v) for t, w, v in rows[:3]]
    except GoogleTrendsError as e:
        out["parse_error"] = str(e)
    return out
