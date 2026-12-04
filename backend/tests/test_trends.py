"""Trends collection and parsing, against synthetic DataForSEO responses (no network, no cost)."""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from htm.trends import collect, parse
from htm.trends.dataforseo import DataForSEOClient


def test_plan_windows_are_weekly_length():
    for _, d0, d1 in collect.windows(dt.date(2026, 12, 3)):
        days = (dt.date.fromisoformat(d1) - dt.date.fromisoformat(d0)).days
        assert 270 < days <= 5 * 365, "weekly data needs a 9-month to 5-year window"


def test_plan_keys_unique_and_bodies_valid():
    specs = collect.plan(dt.date(2026, 12, 3))
    keys = [s.key for s in specs]
    assert len(keys) == len(set(keys))
    body = specs[0].body()
    assert len(body["keywords"]) == 1 and len(body["tag"]) <= 255
    assert {"location_code", "date_from", "date_to", "item_types"} <= body.keys()


def _graph_task(task_id, tag, weeks, values):
    return {"id": task_id, "status_code": 20000, "data": {"tag": tag},
            "result": [{"items": [{"type": "google_trends_graph", "data": [
                {"date_from": (w - pd.Timedelta(days=6)).strftime("%Y-%m-%d"), "date_to": w.strftime("%Y-%m-%d"),
                 "values": [int(v)], "missing_data": False} for w, v in zip(weeks, values)]}]}]}


class FakeSession:
    """Stands in for requests.Session: answers DataForSEO endpoints from memory."""

    def __init__(self, finished: dict[str, dict]):
        self.finished = finished
        self.headers, self.auth, self.posted = {}, None, []

    def request(self, method, url, json=None, **kw):
        class R:
            status_code = 200
            def __init__(s, body): s._b = body
            def json(s): return s._b
            def raise_for_status(s): pass
        if url.endswith("/task_post"):
            self.posted.extend(json)
            return R({"status_code": 20000, "tasks": [
                {"id": f"id{i}", "status_code": 20100, "cost": 0.0027, "data": {"tag": t["tag"]}} for i, t in enumerate(json)]})
        if url.endswith("/tasks_ready"):
            return R({"status_code": 20000, "tasks": [{"result": [{"id": k} for k in self.finished]}]})
        task_id = url.rsplit("/", 1)[-1]
        task = self.finished.get(task_id, {"id": task_id, "status_code": 40602, "status_message": "Task In Queue"})
        return R({"status_code": 20000, "tasks": [task]})


def test_post_fetch_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "TRENDS_RAW", tmp_path)
    specs = collect.plan(dt.date(2026, 12, 3), kinds=("map",))[:3]
    weeks = pd.date_range("2024-01-06", periods=20, freq="7D")
    finished = {"id0": _graph_task("id0", specs[0].key, weeks, range(20))}
    session = FakeSession(finished)
    client = DataForSEOClient("u", "p", session=session)
    ledger = collect.Ledger(tmp_path / "ledger.sqlite")
    assert collect.post(client, specs, ledger, log=lambda *_: None) == 3
    assert collect.todo(specs, ledger) == []  # never re-posted
    counts = collect.fetch(client, ledger, log=lambda *_: None)
    assert counts == {"done": 1, "empty": 0, "pending": 2, "error": 0}
    assert (tmp_path / "responses" / "id0.json").exists()


def test_stitch_recovers_shape_across_windows(tmp_path):
    weeks = pd.date_range("2020-06-06", "2026-11-28", freq="7D")
    truth = 50 + 40 * np.sin(np.arange(len(weeks)) / 8) + np.arange(len(weeks)) * 0.05
    hist = weeks <= pd.Timestamp("2024-05-31")
    recent = weeks >= pd.Timestamp("2022-12-01")
    def scaled(mask):
        v = truth[mask]
        return np.round(v / v.max() * 100)
    d = tmp_path / "responses"
    d.mkdir()
    for tid, mask, d0, d1 in (("a", hist, "2020-06-01", "2024-05-31"), ("b", recent, "2022-12-01", "2026-11-28")):
        tag = f"ts|NY|flu symptoms|{d0}|{d1}"
        (d / f"{tid}.json").write_text(json.dumps(_graph_task(tid, tag, weeks[mask], scaled(mask))))
    ts, _ = parse.parse_responses(d)
    out = parse.stitch(ts)
    assert len(out) == len(weeks)
    assert out.value.max() == pytest.approx(100)
    corr = np.corrcoef(out.sort_values("week_end").value, truth)[0, 1]
    assert corr > 0.995
