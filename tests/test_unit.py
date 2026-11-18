"""Unit tests: preprocessing, graph construction, losses, view generators and evaluation."""
import numpy as np
import pandas as pd
import pytest
import torch

import data
import prepare
from evaluate import event_level, sparsity_groups
from models import MODELS
from models.base import bpr_loss, info_nce, propagate
from models.st_adagcl import STAdaGCL


# ---------------------------------------------------------------- preprocessing (prepare.py)
def test_k_core_keeps_only_dense_users_and_pois():
    rng = np.random.default_rng(1)
    pairs = pd.DataFrame({"user": rng.integers(0, 60, 2000), "poi": rng.integers(0, 80, 2000)})
    pairs = pairs.drop_duplicates()
    core = prepare.k_core(pairs, 10)
    assert len(core) > 0
    assert core.groupby("user").size().min() >= 10
    assert core.groupby("poi").size().min() >= 10


def test_chronological_split_ratios_and_order():
    rows = [(u, p, pd.Timestamp("2024-01-01") + pd.Timedelta(days=p)) for u in range(5) for p in range(20)]
    pairs = pd.DataFrame(rows, columns=["user", "poi", "time"])
    out = prepare.split(pairs)
    for _, g in out.groupby("user"):
        counts = g["part"].value_counts()
        assert counts["train"] == 16 and counts["val"] == 2 and counts["test"] == 2
        # every held-out check-in is later than every training check-in of that user
        assert g.loc[g["part"] != "train", "time"].min() > g.loc[g["part"] == "train", "time"].max()


def test_time_slot_mapping_covers_48_slots():
    df = pd.DataFrame({"hour": np.repeat(np.arange(24), 2), "weekend": np.tile([0, 1], 24)})
    slots = data.slot_of(df)
    assert slots.min() == 0 and slots.max() == data.N_SLOTS - 1
    assert len(np.unique(slots)) == 48
    assert data.slot_of(pd.DataFrame({"hour": [13], "weekend": [1]}))[0] == 27


# ---------------------------------------------------------------- graph construction (data.py)
def test_normalised_adjacency_matches_dense_formula(tiny_dataset):
    ds = tiny_dataset
    g = ds.norm_adj()
    n = ds.n_users + ds.n_items
    dense = torch.sparse_csr_tensor(g.crow, g.col, g.vals, (n, n)).to_dense()
    a = torch.zeros(n, n)
    a[ds.edge_u, ds.edge_i + ds.n_users] = 1
    a[ds.edge_i + ds.n_users, ds.edge_u] = 1
    deg = a.sum(1).clamp(min=1e-8)
    expected = a / deg.sqrt()[:, None] / deg.sqrt()[None, :]
    assert torch.allclose(dense, dense.t(), atol=1e-6)
    assert torch.allclose(dense, expected, atol=1e-6)


def test_sparse_matmul_gradients_match_dense(tiny_dataset):
    ds = tiny_dataset
    w = torch.rand(len(ds.edge_u), requires_grad=True)
    h = torch.randn(ds.n_users + ds.n_items, 4, requires_grad=True)
    out = ds.norm_adj(edge_weight=w) @ h
    out.pow(2).sum().backward()
    g_w, g_h = w.grad.clone(), h.grad.clone()
    w.grad, h.grad = None, None
    g = ds.norm_adj(edge_weight=w)
    n = ds.n_users + ds.n_items
    dense = torch.zeros(n, n).index_put((g.row, g.col), g.vals)
    (dense @ h).pow(2).sum().backward()
    assert torch.allclose(g_h, h.grad, atol=1e-5)
    assert torch.allclose(g_w, w.grad, atol=1e-5)


def test_bpr_batches_cover_train_once_with_valid_negatives(tiny_dataset):
    ds = tiny_dataset
    rng = np.random.default_rng(0)
    seen, neg_hits = 0, 0
    for u, p, n, s in ds.bpr_batches(37, rng):
        seen += len(u)
        keys = (u * ds.n_items + n).numpy()
        neg_hits += np.isin(keys, ds.train_keys).sum()
        assert s.min() >= 0 and s.max() < data.N_SLOTS
    assert seen == len(ds.train_u)
    assert neg_hits / seen < 0.05


# ---------------------------------------------------------------- encoder and losses (models/base.py)
def test_lightgcn_propagation_is_layer_mean(tiny_dataset):
    ds = tiny_dataset
    adj = ds.norm_adj()
    ego = torch.randn(ds.n_users + ds.n_items, 8)
    h1 = adj @ ego
    h2 = adj @ h1
    assert torch.allclose(propagate(adj, ego, 2), (ego + h1 + h2) / 3, atol=1e-6)
    assert torch.allclose(propagate(adj, ego, 2, include_ego=False), (h1 + h2) / 2, atol=1e-6)


def test_bpr_loss_prefers_positive_items():
    u = torch.ones(4, 3)
    good = bpr_loss(u, torch.ones(4, 3), -torch.ones(4, 3))
    bad = bpr_loss(u, -torch.ones(4, 3), torch.ones(4, 3))
    assert good < bad


def test_info_nce_rewards_aligned_views():
    torch.manual_seed(0)
    a = torch.randn(32, 16)
    aligned = info_nce(a, a + 0.01 * torch.randn_like(a), tau=0.2)
    shuffled = info_nce(a, a[torch.randperm(32)], tau=0.2)
    assert aligned < shuffled


# ---------------------------------------------------------------- ST-AdaGCL components
def test_generative_view_gate_range_and_budget(tiny_dataset, cfg):
    model = STAdaGCL(tiny_dataset, cfg)
    (u_view, i_view), budget = model.generative_view()
    assert u_view.shape == (tiny_dataset.n_users, cfg["dim"])
    assert i_view.shape == (tiny_dataset.n_items, cfg["dim"])
    g = 2 * torch.sigmoid(model.gate(model.ego()))
    assert (g > 0).all() and (g < 2).all()
    assert budget >= 0


def test_edge_mask_is_probability_and_starts_mostly_kept(tiny_dataset, cfg):
    model = STAdaGCL(tiny_dataset, cfg)
    with torch.no_grad():
        model.node_bias.weight.zero_()
        model.proj_u.weight.zero_()
    mask, keep = model.edge_mask()
    assert mask.shape == keep.shape == (len(tiny_dataset.edge_u),)
    assert ((mask > 0) & (mask < 1)).all()
    assert keep.mean().item() == pytest.approx(0.88, abs=0.01)


def test_time_slot_embedding_starts_at_zero(tiny_dataset, cfg):
    cfg["time"] = True
    model = STAdaGCL(tiny_dataset, cfg)
    ue, ie = model.final_embeddings()
    users = torch.arange(5)
    with_time = model.score(users, torch.full((5,), 17), ue, ie)
    without = model.score(users, None, ue, ie)
    assert torch.allclose(with_time, without)


@pytest.mark.parametrize("name", list(MODELS))
def test_every_model_returns_finite_loss(tiny_dataset, cfg, name):
    model = MODELS[name](tiny_dataset, cfg)
    if not getattr(model, "trainable", True):
        pytest.skip("MostPop has no trainable loss")
    model.on_epoch_start(np.random.default_rng(0))
    batch = next(tiny_dataset.bpr_batches(64, np.random.default_rng(0)))
    loss, parts = model.loss(batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert "bpr" in parts


# ---------------------------------------------------------------- evaluation (evaluate.py)
class OracleModel:
    """Scores the true test POI of every query highest, to check the metric implementation."""

    def __init__(self, ds, part):
        self.ds = ds
        df = ds.test if part == "test" else ds.val
        self.target = dict(zip(range(len(df)), df["iid"].to_numpy()))
        self.calls = 0

    def final_embeddings(self):
        return None, None

    def score(self, users, slots, user_emb, item_emb):
        df = self.ds.test
        n = len(users)
        scores = torch.zeros(n, self.ds.n_items)
        items = df["iid"].to_numpy()[self.calls:self.calls + n]
        scores[torch.arange(n), torch.as_tensor(items)] = 1.0
        self.calls += n
        return scores


def test_event_level_metrics_are_perfect_for_oracle(tiny_dataset):
    out = event_level(OracleModel(tiny_dataset, "test"), tiny_dataset, "test")
    assert out["Acc@10"] == pytest.approx(1.0)
    assert out["NDCG@20"] == pytest.approx(1.0)


def test_masking_never_recommends_seen_pois(tiny_dataset, cfg):
    from evaluate import _mask_rows
    users = np.arange(tiny_dataset.n_users)
    scores = torch.ones(len(users), tiny_dataset.n_items)
    scores = _mask_rows(scores, users, tiny_dataset.mask_test)
    seen = tiny_dataset.mask_test.toarray().astype(bool)
    assert torch.isinf(scores[torch.as_tensor(seen)]).all()
    assert torch.isfinite(scores[torch.as_tensor(~seen)]).all()


def test_sparsity_groups_are_balanced(tiny_dataset):
    groups, (q1, q2) = sparsity_groups(tiny_dataset)
    assert set(groups) <= {"sparse", "medium", "dense"}
    assert q1 <= q2
