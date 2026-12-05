"""DMA pipeline smoke tests against the built tables (skipped until `build-dma`, `search-demo`, `train-dma` have run)."""
from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from htm.api.main import app
from htm.config import INTERIM, PROCESSED
from htm.models.super import seasonal_normal
from htm.topics import TOPICS, tier

client = TestClient(app)
built = pytest.mark.skipif(not (PROCESSED / "dma_outlook.parquet").exists(), reason="run `htm train-dma` first")


def test_topic_catalog_is_consistent():
    keys = [t.key for t in TOPICS]
    assert len(keys) == len(set(keys))
    assert all(tier(t) in (1, 2, 4) for t in TOPICS)
    assert all(t.queries for t in TOPICS)


def test_seasonal_normal_uses_prior_years_same_weeks():
    weeks = pd.date_range("2023-01-07", periods=160, freq="W-SAT")
    panel = pd.DataFrame({"g": "a", "week_end": weeks, "y": range(160)})
    target = weeks[-1]
    got = seasonal_normal(panel, "g", [target], ["a"])[0]
    want = panel.set_index("week_end").y.reindex([target - pd.Timedelta(weeks=o + d) for o in (52, 104) for d in (-1, 0, 1)]).mean()
    assert got == pytest.approx(want)


@built
def test_dma_geography():
    dma = pd.read_parquet(INTERIM / "dma.parquet")
    assert len(dma) == 206 and dma.population.sum() > 3e8
    shares = pd.read_parquet(INTERIM / "dma_state.parquet").groupby("state").share_of_state.sum()
    assert shares.between(0.999, 1.001).all()


@built
def test_outlook_endpoint():
    r = client.get("/api/dmas/506/outlook").json()
    assert r["dma"]["name"].startswith("Boston")
    assert len(r["topics"]) == len(TOPICS)
    assert r["load"] and len(r["load"]["forecast"]) == 4
    assert {t["tier"] for t in r["topics"]} <= {1, 2, 4}
    assert client.get("/api/dmas/1/outlook").status_code == 404


@built
@pytest.mark.parametrize("key", ["flu", "food_poisoning", "norovirus", "cold"])
def test_topic_detail_each_tier(key):
    r = client.get(f"/api/dmas/613/topics/{key}")
    assert r.status_code == 200 and r.json()["search"]


@built
def test_models_and_surge_map():
    assert client.get("/api/super/models").json()["info"]["series"]
    assert len(client.get("/api/surge-map", params={"topic": "flu"}).json()["values"]) == 206


@built
def test_locate_places_points_and_falls_back(monkeypatch):
    from htm.api import locate
    assert locate.dma_at(-71.0698, 42.3625) == 506      # Boston
    assert locate.dma_at(-92.4666, 44.0225) == 611      # Rochester, MN
    assert locate.dma_at(-150.0, 61.0) is None          # Alaska: no boundary
    monkeypatch.setattr(locate, "geocode", lambda a: None)  # no network in tests
    assert client.get("/api/locate", params={"address": "somewhere 36301"}).json()["dma"]["dma"] == 606
    r = client.get("/api/locate", params={"address": "Dothan, AL"}).json()
    assert r["dma"]["dma"] == 606 and r["method"] == "zip_or_city"
    assert client.get("/api/locate", params={"address": "nowhere at all"}).status_code == 404
    assert client.get("/api/dmas/611/outlook").json()["dma"]["name"].startswith("Rochester, MN")
