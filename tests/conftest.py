"""Shared fixtures: a tiny synthetic check-in dataset written in the same format prepare.py produces."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import data  # noqa: E402

BASE_CFG = {
    "dim": 16, "layers": 2, "lr": 0.01, "l2": 1e-4, "tau": 0.2, "lambda_cl": 0.1,
    "edge_drop": 0.1, "eps": 0.1, "beta": 1e-3, "mask_temp": 0.5, "scorer_rank": 4,
    "denoise_every": 4, "time": False, "denoise": True, "max_epochs": 5, "eval_every": 1,
    "patience": 2, "batch": 64,
}


def make_checkins(n_users=30, n_pois=40, per_user=15, seed=0):
    """Synthetic first-visit check-ins: each user visits `per_user` distinct POIs in time order."""
    rng = np.random.default_rng(seed)
    rows = []
    t0 = pd.Timestamp("2024-01-01 08:00")
    for u in range(n_users):
        pois = rng.choice(n_pois, size=per_user, replace=False)
        for k, p in enumerate(pois):
            t = t0 + pd.Timedelta(hours=int(rng.integers(1, 30)) + 24 * k)
            rows.append((u, int(p), t))
    df = pd.DataFrame(rows, columns=["uid", "iid", "time"])
    df["hour"] = df["time"].dt.hour.astype(np.int8)
    df["weekend"] = (df["time"].dt.day_of_week >= 5).astype(np.int8)
    return df


@pytest.fixture
def tiny_dataset(tmp_path, monkeypatch):
    """A data.Dataset backed by synthetic parquet files under a temporary data directory."""
    df = make_checkins()
    df = df.sort_values(["uid", "time"])
    rank = df.groupby("uid").cumcount()
    n = df.groupby("uid")["iid"].transform("size")
    n_train = np.floor(n * 0.8).astype(int)
    n_val = np.floor(n * 0.9).astype(int) - n_train
    part = np.where(rank < n_train, "train", np.where(rank < n_train + n_val, "val", "test"))
    d = tmp_path / "tiny"
    d.mkdir()
    for p in ["train", "val", "test"]:
        df[part == p][["uid", "iid", "time", "hour", "weekend"]].to_parquet(d / f"{p}.parquet", index=False)
    stats = {"users": int(df["uid"].nunique()), "pois": int(df["iid"].max() + 1)}
    (d / "stats.json").write_text(json.dumps(stats))
    monkeypatch.setattr(data, "DATA", tmp_path)
    torch.manual_seed(0)
    return data.Dataset("tiny", torch.device("cpu"))


@pytest.fixture
def cfg():
    return dict(BASE_CFG)
