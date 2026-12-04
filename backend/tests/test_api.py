"""API smoke tests against the real interim/ and processed/ tables (skipped if not built yet)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from htm.api.main import app
from htm.config import PROCESSED

pytestmark = pytest.mark.skipif(not (PROCESSED / "m1_forecasts.parquet").exists(), reason="run `htm train` first")
client = TestClient(app)


def test_meta():
    r = client.get("/api/meta").json()
    assert len(r["states"]) == 51 and r["conditions"] and r["data_through"]


@pytest.mark.parametrize("params", [
    {"layer": "forecast", "target": "nhsn_flu_adm_per100k", "h": 1},
    {"layer": "prevalence", "condition": "diabetes"},
    {"layer": "prevalence_gap", "condition": "copd"},
    {"layer": "trends", "condition": "flu"},
])
def test_map_layers(params):
    r = client.get("/api/map", params=params)
    assert r.status_code == 200
    if params["layer"] != "trends":
        # PLACES drops states whose survey data missed CDC's bar (FL 2021; KY, PA 2023)
        assert len(r.json()["values"]) >= 48


def test_state_endpoints():
    w = client.get("/api/states/NY/weekly", params={"target": "nssp_pct_flu"}).json()
    assert w["history"] and w["forecast"] and w["metrics"]
    assert client.get("/api/states/NY/prevalence").json()["conditions"]
    hs = client.get("/api/states/NY/hospitals").json()["hospitals"]
    assert hs and client.get(f"/api/hospitals/{hs[0]['ccn']}").status_code == 200
    assert client.get("/api/states/ZZ/weekly").status_code == 404


def test_models():
    r = client.get("/api/models").json()
    assert r["m1"]["metrics"] and r["m2"]["metrics"] and r["m3"]["metrics"]


def test_state_summary():
    r = client.get("/api/states/NY/summary").json()
    assert r["name"] == "New York" and r["population"] > 1e6
    flu = next(x for x in r["respiratory"] if x["condition"] == "flu")
    a = flu["admissions"]
    assert a["spark"] and a["forecast"] and a["trend"] in {"rising", "falling", "steady"}
    assert a["statewide_latest"] > 0
    assert r["chronic"] and all(c["us_avg"] > 0 and 1 <= c["rank"] <= c["states"] for c in r["chronic"])
    assert client.get("/api/states/ZZ/summary").status_code == 404
