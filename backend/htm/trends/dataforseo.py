"""Thin client for DataForSEO's Google Trends 'explore' endpoints (standard queue).

Docs: https://docs.dataforseo.com/v3/keywords_data/google_trends/explore/task_post/
Auth is HTTP Basic with the API login/password from the DataForSEO dashboard.
"""
from __future__ import annotations

import time
from typing import Any, Iterable

import requests

BASE = "https://api.dataforseo.com/v3/keywords_data/google_trends/explore"
MAX_TASKS_PER_POST = 100
PRICE_PER_TASK_USD = 0.0027  # standard queue, checked 2026-12

OK = 20000
TASK_CREATED = 20100
PENDING_CODES = {40601, 40602}  # "Task Handed" / "Task in Queue"


class DataForSEOError(RuntimeError):
    pass


class DataForSEOClient:
    def __init__(self, login: str, password: str, session: requests.Session | None = None):
        self.session = session or requests.Session()
        self.session.auth = (login, password)
        self.session.headers["Content-Type"] = "application/json"

    def _request(self, method: str, url: str, **kw: Any) -> dict:
        for attempt in range(5):
            resp = self.session.request(method, url, timeout=60, **kw)
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt * 5)
                continue
            if resp.status_code == 401:
                raise DataForSEOError("DataForSEO rejected the credentials (HTTP 401). Check .env.")
            resp.raise_for_status()
            body = resp.json()
            if body.get("status_code") != OK:
                raise DataForSEOError(f"{body.get('status_code')}: {body.get('status_message')}")
            return body
        raise DataForSEOError(f"Gave up after retries: {method} {url}")

    def post_tasks(self, tasks: list[dict]) -> list[dict]:
        """Post up to 100 task bodies. Returns the per-task results (id, status_code, data.tag)."""
        if not 0 < len(tasks) <= MAX_TASKS_PER_POST:
            raise ValueError("post 1-100 tasks at a time")
        body = self._request("POST", f"{BASE}/task_post", json=tasks)
        return body.get("tasks", [])

    def tasks_ready(self) -> list[dict]:
        body = self._request("GET", f"{BASE}/tasks_ready")
        out: list[dict] = []
        for t in body.get("tasks", []):
            out.extend(t.get("result") or [])
        return out

    def task_get(self, task_id: str) -> dict:
        """Returns the single task object (status_code, data, result...)."""
        body = self._request("GET", f"{BASE}/task_get/{task_id}")
        tasks = body.get("tasks") or []
        if not tasks:
            raise DataForSEOError(f"No task in response for {task_id}")
        return tasks[0]


def chunks(items: list, n: int) -> Iterable[list]:
    for i in range(0, len(items), n):
        yield items[i : i + n]
