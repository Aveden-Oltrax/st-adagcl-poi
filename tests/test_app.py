"""Tests for the Streamlit app's recommendation logic (st-adagcl-poi-app: recommender.py, utils.py).

The app is a separate repository, expected next to this one; set APP_DIR to use another location.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

APP = Path(os.environ.get("APP_DIR", Path(__file__).resolve().parents[2] / "st-adagcl-poi-app"))
pytestmark = pytest.mark.skipif(not (APP / "recommender.py").exists(), reason="app repository not found (set APP_DIR)")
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


def test_top_k_never_includes_visited_when_few_pois_remain(app_recommender):
    # user 2 (raw id 12) has visited 3 of the 4 POIs: only 1 may be returned, even for top_k=5
    rec = app_recommender
    out = rec.recommend(2, top_k=5)
    assert len(out) == 1
    assert not np.isin(out, rec.get_user_history(2)).any()


def test_time_slot_shifts_the_query():
    from recommender import Recommender, time_slot
    df = pd.DataFrame({"user": [0], "poi": [5], "user_id": [0], "poi_id": [0]})
    user = np.zeros((1, 2))
    items = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    slots = np.zeros((48, 2))
    slots[time_slot(9, False)] = [1.0, 0.0]
    slots[time_slot(21, True)] = [0.0, 1.0]
    rec = Recommender(df, user, items, slots)
    assert time_slot(23, True) == 47
    assert rec.recommend(0, top_k=1, slot=time_slot(9, False))[0] == 1
    assert rec.recommend(0, top_k=1, slot=time_slot(21, True))[0] == 2


def test_explicit_model_ids_are_kept():
    from recommender import Recommender
    df = pd.DataFrame({"user": [7, 7], "poi": [900, 901], "user_id": [3, 3], "poi_id": [10, 2]})
    rec = Recommender(df, np.zeros((4, 2)), np.zeros((11, 2)))
    assert set(rec.get_user_history(3)) == {10, 2}
    assert rec.poi_mapping == {10: 900, 2: 901}


MODEL = APP / "model"


@pytest.mark.skipif(not (MODEL / "history.parquet").exists(), reason="run export_app.py first")
def test_exported_model_ranks_like_the_training_pipeline():
    from recommender import Recommender, time_slot
    data = Path(__file__).resolve().parents[1] / "data" / "gowalla"
    hist = pd.read_parquet(MODEL / "history.parquet")
    user, item, slot = (np.load(MODEL / f"{n}_emb.npy") for n in ("user", "item", "slot"))
    rec = Recommender(hist, user, item, slot)
    seen = pd.concat([pd.read_parquet(data / "train.parquet"), pd.read_parquet(data / "val.parquet")])
    for uid in (0, 1234, user.shape[0] - 1):
        s = time_slot(12, False)
        scores = (user[uid] + slot[s]) @ item.T
        scores[seen.loc[seen.uid == uid, "iid"].to_numpy()] = -np.inf
        expected = np.argsort(-scores, kind="stable")[:5]
        assert np.array_equal(np.sort(rec.recommend(uid, top_k=5, slot=s)), np.sort(expected))
