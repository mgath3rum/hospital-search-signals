"""Google Trends API client, collector and demo data. No network: a fake session answers requests."""
from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from htm.config import INTERIM
from htm.trends import google


class FakeResponse:
    def __init__(self, status: int, body: dict):
        self.status_code, self._body, self.text = status, body, ""

    def json(self):
        return self._body


class FakeSession:
    """Answers timeline and regions calls in the shape google._parse_* expects."""

    def __init__(self, status: int = 200):
        self.status, self.headers, self.calls = status, {}, []

    def request(self, method, url, params=None, **kw):
        self.calls.append((url, params))
        p: dict[str, list[str]] = {}
        for k, v in params:
            p.setdefault(k, []).append(v)
        if self.status != 200:
            return FakeResponse(self.status, {"error": {"message": "nope"}})
        terms = p["terms"]
        if url.endswith("/timelines"):
            sundays = pd.date_range(p["startDate"][0], p["endDate"][0], freq="W-SUN")
            return FakeResponse(200, {"lines": [{"term": t, "points": [{"date": d.strftime("%Y-%m-%d"), "value": float(i % 50)}
                                                                      for i, d in enumerate(sundays)]} for t in terms]})
        return FakeResponse(200, {"regions": [{"geo": g, "values": [{"term": t, "value": 10.0 + i} for t in terms]}
                                              for i, g in enumerate(["US-NY", "US-CA", "US-PR"])]})


def test_window_is_google_rolling_window():
    start, end = google.window(dt.date(2026, 12, 4))
    s, e = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    assert s.weekday() == 6, "starts on a Sunday (Google weeks run Sunday-Saturday)"
    assert (dt.date(2026, 12, 4) - s).days < google.WINDOW_DAYS
    assert e == dt.date(2026, 12, 2)


def test_plan_batches_terms_and_keys_are_unique():
    reqs = google.plan(dt.date(2026, 12, 4))
    assert all(len(r.terms) <= google.API_SPEC["max_terms"] for r in reqs)
    assert len({r.key for r in reqs}) == len(reqs)
    assert {r.kind for r in reqs} == {"ts", "national", "map"}
    assert all(r.geo.startswith("US-") for r in reqs if r.kind == "ts")


def test_client_requires_credentials():
    with pytest.raises(google.GoogleTrendsError):
        google.GoogleTrendsClient()


def test_client_sends_key_and_terms():
    sess = FakeSession()
    client = google.GoogleTrendsClient(key="test-key", session=sess)
    client.timeline(["flu", "fever"], "US-NY", "2025-01-05", "2025-03-01")
    url, params = sess.calls[0]
    assert url.endswith("/timelines")
    assert ("key", "test-key") in params and ("terms", "flu") in params and ("geo", "US-NY") in params


@pytest.mark.parametrize("status", [401, 403, 404])
def test_client_errors_explain_what_to_fix(status):
    client = google.GoogleTrendsClient(key="k", session=FakeSession(status), max_retries=0)
    with pytest.raises(google.GoogleTrendsError) as e:
        client.timeline(["flu"], "US", "2025-01-05", "2025-03-01")
    assert str(status) in str(e.value)


def test_pull_caches_and_parse_builds_tables(tmp_path, monkeypatch):
    monkeypatch.setattr(google, "CACHE", tmp_path)
    reqs = [google.Request("ts", "timeline", "US-NY", ("flu", "fever"), "2025-01-05", "2025-06-28"),
            google.Request("national", "timeline", "US", ("flu",), "2025-01-05", "2025-06-28"),
            google.Request("map", "regions", "US", ("flu", "fever"), "2025-01-01", "2025-12-31", 2025)]
    sess = FakeSession()
    client = google.GoogleTrendsClient(key="k", session=sess)
    assert google.pull(client, reqs, pause=0, log=lambda *_: None) == {"saved": 3, "cached": 0}
    assert google.pull(client, reqs, pause=0, log=lambda *_: None) == {"saved": 0, "cached": 3}
    assert len(sess.calls) == 3, "cached requests are never re-sent"
    weekly, mp = google.parse(tmp_path)
    assert set(weekly.geo) == {"NY", "US"} and set(weekly.term) == {"flu", "fever"}
    assert (weekly.week_end.dt.day_of_week == 5).all(), "weeks are labelled by their Saturday"
    assert set(mp.state) == {"NY", "CA"}, "non-state regions are dropped"


def test_unrecognised_response_fails_loudly():
    with pytest.raises(google.GoogleTrendsError):
        google._parse_timeline({"something": []})


@pytest.mark.skipif(not (INTERIM / "state_week.parquet").exists(), reason="needs built outcome tables")
def test_demo_data_has_expected_shape():
    from htm.trends import demo
    w = demo.weekly(dt.date(2026, 12, 4))
    m = demo.by_state(dt.date(2026, 12, 4))
    assert {"ts", "national"} == set(w.kind)
    assert w[w.kind == "ts"].geo.nunique() == 51
    assert w.value.between(0, 100).all()
    assert m.value.between(0, 100).all() and m.state.nunique() == 51
