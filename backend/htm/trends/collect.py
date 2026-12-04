"""Plan, post and fetch DataForSEO Google Trends tasks, with a ledger so nothing is paid for twice.

Three kinds of task, each with a single keyword (so low-volume terms keep their own 0-100 scale):
  ts       weekly time series for one state, one term, one window   (Model 1)
  national weekly time series for the whole US, one term, one window (app charts, rescaling)
  map      US snapshot broken down by state, one term, one calendar year (Models 2 and 3)

Weekly granularity needs a window between ~9 months and 5 years, so history is split into
two overlapping windows that are stitched together later.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from dataclasses import dataclass

from ..config import STATES, TRENDS_RAW, US_LOCATION_CODE
from ..terms import all_terms, weekly_terms
from .dataforseo import MAX_TASKS_PER_POST, OK, PENDING_CODES, PRICE_PER_TASK_USD, TASK_CREATED, DataForSEOClient, chunks

HIST_WINDOW = ("2020-06-01", "2024-05-31")
RECENT_START = "2022-12-01"
MAP_YEARS = (2021, 2022, 2023, 2024, 2025)


def last_saturday(today: dt.date | None = None) -> dt.date:
    today = today or dt.date.today()
    return today - dt.timedelta(days=(today.weekday() - 5) % 7 or 7)


def windows(today: dt.date | None = None) -> list[tuple[str, str, str]]:
    return [("hist", *HIST_WINDOW), ("recent", RECENT_START, last_saturday(today).isoformat())]


@dataclass(frozen=True)
class TaskSpec:
    key: str
    kind: str
    geo: str  # "US" or state abbreviation
    term: str
    date_from: str
    date_to: str
    item_type: str

    def body(self) -> dict:
        loc = US_LOCATION_CODE if self.geo == "US" else next(s.dfs_location_code for s in STATES if s.abbr == self.geo)
        return {
            "keywords": [self.term],
            "location_code": loc,
            "language_code": "en",
            "type": "web",
            "date_from": self.date_from,
            "date_to": self.date_to,
            "item_types": [self.item_type],
            "tag": self.key,
        }


def plan(today: dt.date | None = None, kinds: tuple[str, ...] = ("ts", "national", "map")) -> list[TaskSpec]:
    specs: list[TaskSpec] = []
    if "ts" in kinds:
        for wname, d0, d1 in windows(today):
            for s in STATES:
                for term in weekly_terms():
                    specs.append(TaskSpec(f"ts|{s.abbr}|{term}|{d0}|{d1}", "ts", s.abbr, term, d0, d1, "google_trends_graph"))
    if "national" in kinds:
        for wname, d0, d1 in windows(today):
            for term in all_terms():
                specs.append(TaskSpec(f"national|US|{term}|{d0}|{d1}", "national", "US", term, d0, d1, "google_trends_graph"))
    if "map" in kinds:
        this_year = (today or dt.date.today()).year
        for year in MAP_YEARS:
            d1 = f"{year}-12-31" if year < this_year else last_saturday(today).isoformat()
            for term in all_terms():
                specs.append(TaskSpec(f"map|US|{term}|{year}-01-01|{d1}", "map", "US", term, f"{year}-01-01", d1, "google_trends_map"))
    return specs


class Ledger:
    """SQLite ledger next to the raw responses: one row per task key."""

    def __init__(self, path=None):
        TRENDS_RAW.mkdir(parents=True, exist_ok=True)
        (TRENDS_RAW / "responses").mkdir(exist_ok=True)
        self.db = sqlite3.connect(path or TRENDS_RAW / "ledger.sqlite")
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS tasks(
                 key TEXT PRIMARY KEY, kind TEXT, task_id TEXT, status TEXT,
                 posted_at TEXT, fetched_at TEXT, cost REAL, message TEXT)"""
        )
        self.db.commit()

    def status(self) -> dict[str, str]:
        return dict(self.db.execute("SELECT key, status FROM tasks"))

    def summary(self) -> list[tuple]:
        return list(self.db.execute(
            "SELECT kind, status, COUNT(*), ROUND(COALESCE(SUM(cost),0),4) FROM tasks GROUP BY kind, status ORDER BY kind, status"))

    def record_posted(self, key: str, kind: str, task_id: str, cost: float) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO tasks(key, kind, task_id, status, posted_at, cost) VALUES(?,?,?,?,?,?)",
            (key, kind, task_id, "posted", dt.datetime.now().isoformat(timespec="seconds"), cost))

    def record_result(self, task_id: str, status: str, message: str = "") -> None:
        self.db.execute(
            "UPDATE tasks SET status=?, fetched_at=?, message=? WHERE task_id=?",
            (status, dt.datetime.now().isoformat(timespec="seconds"), message, task_id))

    def pending_ids(self) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT task_id FROM tasks WHERE status='posted'")]

    def commit(self) -> None:
        self.db.commit()


def todo(specs: list[TaskSpec], ledger: Ledger) -> list[TaskSpec]:
    done = ledger.status()
    return [s for s in specs if done.get(s.key) not in ("posted", "done", "empty")]


def estimate_cost(n_tasks: int) -> float:
    return round(n_tasks * PRICE_PER_TASK_USD, 2)


def post(client: DataForSEOClient, specs: list[TaskSpec], ledger: Ledger, log=print) -> int:
    by_key = {s.key: s for s in specs}
    posted = 0
    for batch in chunks(specs, MAX_TASKS_PER_POST):
        results = client.post_tasks([s.body() for s in batch])
        for r in results:
            tag = (r.get("data") or {}).get("tag")
            spec = by_key.get(tag)
            if spec is None:
                continue
            if r.get("status_code") == TASK_CREATED:
                ledger.record_posted(spec.key, spec.kind, r["id"], float(r.get("cost") or 0))
                posted += 1
            else:
                log(f"  rejected {spec.key}: {r.get('status_code')} {r.get('status_message')}")
        ledger.commit()
        log(f"  posted {posted}/{len(specs)}")
    return posted



def fetch(client: DataForSEOClient, ledger: Ledger, log=print) -> dict[str, int]:
    """Collect every finished task. Free of charge. Safe to re-run."""
    counts = {"done": 0, "empty": 0, "pending": 0, "error": 0}
    ready = {t["id"] for t in client.tasks_ready()}
    pending = ledger.pending_ids()
    # Ask for ready ones first, then everything else still pending (tasks_ready drops entries after 3 days).
    for task_id in sorted(pending, key=lambda i: i not in ready):
        task = client.task_get(task_id)
        code = task.get("status_code")
        if code in PENDING_CODES:
            counts["pending"] += 1
            continue
        if code != OK:
            ledger.record_result(task_id, "error", f"{code} {task.get('status_message')}")
            counts["error"] += 1
            continue
        (TRENDS_RAW / "responses" / f"{task_id}.json").write_text(json.dumps(task))
        items = ((task.get("result") or [{}])[0] or {}).get("items") or []
        status = "done" if items else "empty"
        ledger.record_result(task_id, status)
        counts[status] += 1
        if sum(counts.values()) % 50 == 0:
            ledger.commit()
            log(f"  {counts}")
    ledger.commit()
    return counts
