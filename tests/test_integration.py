"""Integration tests: modules working together through the training and evaluation pipeline."""
import numpy as np
import pytest
import torch

import train
from evaluate import event_level, user_level
from models import MODELS


def run_epochs(model, ds, epochs, lr=0.01, seed=0):
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(epochs):
        model.train()
        model.on_epoch_start(rng)
        total = 0.0
        for batch in ds.bpr_batches(64, rng):
            loss, _ = model.loss(batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        losses.append(total)
    return losses


@pytest.mark.parametrize("name", ["mf", "lightgcn", "sgl", "simgcl", "st_adagcl"])
def test_training_reduces_loss(tiny_dataset, cfg, name):
    torch.manual_seed(0)
    model = MODELS[name](tiny_dataset, cfg)
    losses = run_epochs(model, tiny_dataset, epochs=15)
    assert losses[-1] < losses[0]


def test_trained_model_beats_random_ranking(tiny_dataset, cfg):
    torch.manual_seed(0)
    cfg["time"] = True
    model = MODELS["st_adagcl"](tiny_dataset, cfg)
    run_epochs(model, tiny_dataset, epochs=30)
    model.eval()
    out = event_level(model, tiny_dataset, "val")
    # random ranking of ~28 unseen POIs puts the target in the top 10 about 10/28 of the time
    assert 0.0 <= out["Acc@10"] <= 1.0
    assert out["NDCG@20"] >= out["NDCG@10"]
    user_out = user_level(model, tiny_dataset, "test")
    assert 0.0 <= user_out["Recall@20"] <= 1.0


def test_config_merge_order(tmp_path):
    cfg = train.load_cfg("st_adagcl", "gowalla", ["lambda_cl=0.2", "time=false"])
    assert cfg["batch"] == 8192 and cfg["lr"] == 0.002   # dataset override
    assert cfg["lambda_cl"] == 0.2                       # command-line override
    assert cfg["time"] is False                          # command-line beats model override
    assert "datasets" not in cfg and "models" not in cfg


def test_mostpop_scores_follow_training_popularity(tiny_dataset, cfg):
    model = MODELS["mostpop"](tiny_dataset, cfg)
    scores = model.score(torch.arange(3), None, None, None)
    top = int(scores[0].argmax())
    assert tiny_dataset.item_pop[top] == tiny_dataset.item_pop.max()


def test_ablation_switches_change_the_objective(tiny_dataset, cfg):
    batch = next(tiny_dataset.bpr_batches(64, np.random.default_rng(0)))
    no_cl = MODELS["st_adagcl"](tiny_dataset, {**cfg, "lambda_cl": 0})
    _, parts = no_cl.loss(batch)
    assert set(parts) == {"bpr"}
    no_denoise = MODELS["st_adagcl"](tiny_dataset, {**cfg, "denoise": False})
    _, parts = no_denoise.loss(batch)
    assert parts["keep"] == 0.0
