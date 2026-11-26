"""Export a trained ST-AdaGCL model and its data for the Streamlit application.

Usage: python export_app.py [--dataset gowalla] [--tag st_adagcl] [--seed 0] [--out ../st-adagcl-poi-app/model]
Needs the embeddings written by `train.py --save-emb` and the splits written by prepare.py.
Writes user_emb.npy, item_emb.npy, slot_emb.npy, pois.parquet (iid, poi, lat, lon) and
history.parquet (train + validation check-ins, most recent first) into the output folder.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="gowalla")
    ap.add_argument("--tag", default="st_adagcl")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT.parent / "st-adagcl-poi-app" / "model"))
    args = ap.parse_args()

    emb = ROOT / "results" / args.dataset / f"{args.tag}_seed{args.seed}_emb"
    data = ROOT / "data" / args.dataset
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for name in ("user_emb.npy", "item_emb.npy", "slot_emb.npy"):
        shutil.copy(emb / name, out / name)

    pois = pd.read_parquet(data / "pois.parquet").sort_values("iid").reset_index(drop=True)
    pois.to_parquet(out / "pois.parquet", index=False)

    # history = what the model has seen for each user (train + validation); test check-ins stay unseen
    hist = pd.concat([pd.read_parquet(data / "train.parquet"), pd.read_parquet(data / "val.parquet")])
    hist = hist.sort_values(["uid", "time"], ascending=[True, False])
    hist = hist.rename(columns={"uid": "user_id", "iid": "poi_id"})
    hist = hist.merge(pois.rename(columns={"iid": "poi_id"}), on="poi_id")
    hist["user"] = hist["user_id"]
    hist[["user", "poi", "user_id", "poi_id", "lat", "lon"]].to_parquet(out / "history.parquet", index=False)

    user = np.load(out / "user_emb.npy")
    item = np.load(out / "item_emb.npy")
    assert len(pois) == item.shape[0] and hist["user_id"].max() < user.shape[0]
    meta = {"dataset": args.dataset, "model": args.tag, "seed": args.seed,
            "users": int(user.shape[0]), "pois": int(item.shape[0]), "dim": int(user.shape[1]),
            "history_checkins": int(len(hist))}
    (out / "model.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
