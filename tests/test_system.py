"""System and regression tests on the real Gowalla / Foursquare-NYC data and the stored experiment results.

These need the prepared data under data/ and the result files under results/; they are skipped otherwise.
The full re-training regression test needs a GPU and is marked `slow`.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATASETS = ["gowalla", "nyc"]

# Acc@20 / NDCG@20 reported in the dissertation (mean over seeds 0-2)
REPORTED = {
    "gowalla": {"st_adagcl": (0.1078, 0.0467), "lightgcn": (0.0983, 0.0429), "sgl": (0.1038, 0.0449),
                "simgcl": (0.1009, 0.0434), "mf": (0.0821, 0.0358), "mostpop": (0.0278, 0.0111)},
    "nyc": {"st_adagcl": (0.1353, 0.0586), "lightgcn": (0.1138, 0.0507), "sgl": (0.0985, 0.0413),
            "simgcl": (0.0807, 0.0340), "mf": (0.0914, 0.0389), "mostpop": (0.1050, 0.0478)},
}


def load(ds, tag, seed):
    return json.loads((RESULTS / ds / f"{tag}_seed{seed}.json").read_text())


def mean_metric(ds, tag, metric):
    return float(np.mean([load(ds, tag, s)["test_event"][metric] for s in range(3)]))


needs_data = pytest.mark.skipif(not (ROOT / "data" / "nyc" / "train.parquet").exists(), reason="data not prepared")
needs_results = pytest.mark.skipif(not (RESULTS / "nyc").exists(), reason="no results")


# ---------------------------------------------------------------- system: real data
@needs_data
@pytest.mark.parametrize("name", DATASETS)
def test_prepared_data_matches_statistics(name):
    import data
    ds = data.Dataset(name, torch.device("cpu"))
    stats = ds.stats
    assert stats["leaked_heldout_interactions"] == 0
    assert len(ds.train) == stats["train"] and len(ds.val) == stats["val"] and len(ds.test) == stats["test"]
    assert ds.train["uid"].max() < ds.n_users and ds.train["iid"].max() < ds.n_items
    # first-visit deduplication: no (user, POI) pair appears twice across the splits
    import pandas as pd
    allp = pd.concat([ds.train, ds.val, ds.test])
    assert not allp.duplicated(["uid", "iid"]).any()


@needs_data
@needs_results
@pytest.mark.parametrize("name", DATASETS)
def test_saved_model_serves_fast_and_masks_history(name):
    import data
    emb = RESULTS / name / "st_adagcl_seed0_emb"
    if not (emb / "user_emb.npy").exists():
        pytest.skip("trained embeddings are not in git; train.py --save-emb writes them")
    ue, ie, se = (np.load(emb / f) for f in ["user_emb.npy", "item_emb.npy", "slot_emb.npy"])
    ds = data.Dataset(name, torch.device("cpu"))
    seen = ds.mask_test
    lat = []
    for u in range(min(200, ds.n_users)):
        t0 = time.perf_counter()
        scores = (ue[u] + se[17]) @ ie.T
        scores[seen.indices[seen.indptr[u]:seen.indptr[u + 1]]] = -np.inf
        top = np.argpartition(-scores, 20)[:20]
        lat.append(time.perf_counter() - t0)
        assert not np.isin(top, seen.indices[seen.indptr[u]:seen.indptr[u + 1]]).any()
    assert np.median(lat) * 1000 < 50  # well under the 2-3 s response-time requirement


# ---------------------------------------------------------------- regression: stored results
@needs_results
@pytest.mark.parametrize("name", DATASETS)
@pytest.mark.parametrize("tag", ["st_adagcl", "lightgcn", "sgl", "simgcl", "mf", "mostpop"])
def test_reported_numbers_match_result_files(name, tag):
    acc, ndcg = REPORTED[name][tag]
    assert mean_metric(name, tag, "Acc@20") == pytest.approx(acc, abs=6e-4)
    assert mean_metric(name, tag, "NDCG@20") == pytest.approx(ndcg, abs=6e-4)


@needs_results
@pytest.mark.parametrize("name", DATASETS)
def test_proposed_model_is_best_on_every_metric(name):
    for metric in ["Acc@10", "Acc@20", "NDCG@10", "NDCG@20"]:
        ours = mean_metric(name, "st_adagcl", metric)
        for base in ["lightgcn", "sgl", "simgcl", "mf", "mostpop"]:
            assert ours > mean_metric(name, base, metric), (name, metric, base)


@needs_results
@pytest.mark.parametrize("name", DATASETS)
def test_seed_variance_is_small(name):
    accs = [load(name, "st_adagcl", s)["test_event"]["Acc@20"] for s in range(3)]
    assert np.std(accs) < 0.005


@pytest.mark.slow
@needs_data
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_retraining_reproduces_stored_result(tmp_path):
    """Re-run ST-AdaGCL on NYC with seed 0 and compare with the stored result file."""
    stored = load("nyc", "st_adagcl", 0)["test_event"]["Acc@20"]
    tag = "regression_check"
    subprocess.run([sys.executable, str(ROOT / "train.py"), "--model", "st_adagcl", "--dataset", "nyc",
                    "--seed", "0", "--tag", tag, "--set", "lambda_cl=0.05"], check=True, cwd=ROOT,
                   capture_output=True)
    out = RESULTS / "nyc" / f"{tag}_seed0.json"
    try:
        rerun = json.loads(out.read_text())["test_event"]["Acc@20"]
    finally:
        out.unlink(missing_ok=True)
    assert rerun == pytest.approx(stored, abs=0.01)
