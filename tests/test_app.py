"""Tests for the Streamlit demo's recommendation logic (POI-RECOMMENDER/recommender.py, utils.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

APP = Path(__file__).resolve().parents[2] / "POI-RECOMMENDER"
pytestmark = pytest.mark.skipif(not (APP / "recommender.py").exists(), reason="demo app not found")
sys.path.insert(0, str(APP))


@pytest.fixture
def app_recommender():
    from recommender import Recommender
    df = pd.DataFrame({
        "user": [10, 10, 11, 12, 12, 12],
        "poi": [100.0, 101.0, 100.0, 102.0, 103.0, 101.0],
        "lat": [1.0] * 6, "lon": [2.0] * 6,
    })
    rng = np.random.default_rng(0)
    return Recommender(df, rng.normal(size=(3, 8)), rng.normal(size=(4, 8)))


def test_recommend_returns_top_k_unvisited(app_recommender):
    rec = app_recommender
    n_pois = rec.item_emb.shape[0]
    for uid in range(3):
        k = min(2, n_pois - len(set(rec.get_user_history(uid))))
        out = rec.recommend(uid, top_k=k)
        assert len(out) == k
        assert not np.isin(out, rec.get_user_history(uid)).any()


def test_recommendations_are_sorted_by_score(app_recommender):
    rec = app_recommender
    out = rec.recommend(0, top_k=2)
    scores = rec.user_emb[0] @ rec.item_emb.T
    assert scores[out[0]] >= scores[out[1]]


def test_ids_map_back_to_original_pois(app_recommender):
    rec = app_recommender
    assert set(rec.poi_mapping.values()) == {100.0, 101.0, 102.0, 103.0}


def test_place_lookup_fails_gracefully(monkeypatch):
    requests = pytest.importorskip("requests")
    import utils

    def boom(*a, **k):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(utils.requests, "get", boom)
    assert utils.get_place_name(18.5, 73.8) == "Unknown Location"
