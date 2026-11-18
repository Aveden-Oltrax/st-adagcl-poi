"""Train and evaluate one model on one dataset with one seed.

Usage: python train.py --model st_adagcl --dataset gowalla --seed 0 [--set lambda_cl=0.2 time=false] [--tag name]
Writes results/<dataset>/<tag or model>_seed<k>.json (and embeddings with --save-emb).
"""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from data import Dataset
from evaluate import event_level, sparsity_groups, user_level
from models import MODELS

ROOT = Path(__file__).parent


def load_cfg(model, dataset, overrides):
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    per_ds, per_model = cfg.pop("datasets"), cfg.pop("models")
    cfg.update(per_ds.get(dataset, {}))
    cfg.update(per_model.get(model, {}))
    for kv in overrides:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--tag")
    ap.add_argument("--save-emb", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = load_cfg(args.model, args.dataset, args.set)
    ds = Dataset(args.dataset, device)
    model = MODELS[args.model](ds, cfg).to(device)
    tag = args.tag or args.model
    print(f"[{tag}/{args.dataset}/seed{args.seed}] {cfg}", flush=True)

    history, epoch_times = [], []
    best, best_state, bad, epoch = -1.0, None, 0, 0
    if getattr(model, "trainable", True):
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        for epoch in range(1, cfg["max_epochs"] + 1):
            model.train()
            t0 = time.time()
            model.on_epoch_start(rng)
            sums = {}
            for batch in ds.bpr_batches(cfg["batch"], rng):
                loss, parts = model.loss(batch)
                opt.zero_grad()
                loss.backward()
                opt.step()
                for k, v in parts.items():
                    sums[k] = sums.get(k, 0.0) + v
            torch.cuda.synchronize() if device.type == "cuda" else None
            epoch_times.append(time.time() - t0)
            if epoch % cfg["eval_every"] == 0:
                model.eval()
                val = event_level(model, ds, "val")
                history.append({"epoch": epoch, **{k: round(v, 4) for k, v in sums.items()}, **val})
                print(f"epoch {epoch:3d} {epoch_times[-1]:.1f}s loss {sums} val NDCG@20 {val['NDCG@20']:.4f}"
                      f" Acc@20 {val['Acc@20']:.4f}", flush=True)
                if val["NDCG@20"] > best:
                    best, bad = val["NDCG@20"], 0
                    best_state = copy.deepcopy(model.state_dict())
                else:
                    bad += 1
                    if bad >= cfg["patience"]:
                        break
        model.load_state_dict(best_state)

    model.eval()
    groups, cuts = sparsity_groups(ds)
    test_event = event_level(model, ds, "test", groups=groups)
    test_user = user_level(model, ds, "test")

    # inference latency for a single top-20 request, as the demo would issue it
    user_emb, item_emb = model.final_embeddings()
    u = torch.tensor([0], device=device)
    s = torch.tensor([0], device=device)
    lat = []
    for _ in range(50):
        t0 = time.perf_counter()
        model.score(u, s, user_emb, item_emb).topk(20)
        torch.cuda.synchronize() if device.type == "cuda" else None
        lat.append(time.perf_counter() - t0)

    result = {
        "model": args.model, "tag": tag, "dataset": args.dataset, "seed": args.seed, "config": cfg,
        "best_val_NDCG@20": best, "epochs_run": epoch,
        "sec_per_epoch": float(np.mean(epoch_times)) if epoch_times else 0.0,
        "latency_ms": float(np.median(lat) * 1000),
        "test_event": test_event, "test_user": test_user,
        "sparsity_cuts": cuts, "history": history,
    }
    out = ROOT / "results" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{tag}_seed{args.seed}.json").write_text(json.dumps(result, indent=2))
    print("TEST event", {k: round(v, 4) for k, v in test_event.items() if k != "groups"})
    print("TEST user ", {k: round(v, 4) for k, v in test_user.items()})

    if args.save_emb:
        emb = out / f"{tag}_seed{args.seed}_emb"
        emb.mkdir(exist_ok=True)
        np.save(emb / "user_emb.npy", user_emb.cpu().numpy())
        np.save(emb / "item_emb.npy", item_emb.cpu().numpy())
        if getattr(model, "use_time", False):
            np.save(emb / "slot_emb.npy", model.slot.weight.detach().cpu().numpy())


if __name__ == "__main__":
    main()
