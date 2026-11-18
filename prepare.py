"""Preprocess raw check-in files into chronological train/val/test splits.

Usage: python prepare.py [--core 10]

For each dataset:
  1. parse raw check-ins (user, poi, utc time, lat, lon) and derive a local time
  2. deduplicate to the first visit of every (user, POI) pair
  3. iteratively filter to the k-core (users and POIs with >= k distinct partners)
  4. remap ids to 0..n-1
  5. split each user's interactions chronologically: 80% train / 10% val / 10% test
Writes data/<name>/{train,val,test}.parquet, pois.parquet and stats.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent / "data"
RAW = ROOT / "raw"


def load_gowalla():
    df = pd.read_csv(RAW / "loc-gowalla_totalCheckins.txt.gz", sep="\t", header=None,
                     names=["user", "time", "lat", "lon", "poi"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    # Gowalla has no timezone; approximate local time from longitude (15 degrees per hour).
    offset_h = np.round(df["lon"] / 15.0).clip(-12, 14)
    df["local"] = df["time"].dt.tz_localize(None) + pd.to_timedelta(offset_h, unit="h")
    return df


def load_nyc():
    df = pd.read_csv(RAW / "FS_NYC.csv")
    df = df.rename(columns={"userId": "user", "venueId": "poi", "latitude": "lat", "longitude": "lon"})
    df["time"] = pd.to_datetime(df["utcTimestamp"], format="%a %b %d %H:%M:%S +0000 %Y", utc=True)
    df["local"] = df["time"].dt.tz_localize(None) + pd.to_timedelta(df["timezoneOffset"], unit="m")
    return df[["user", "time", "lat", "lon", "poi", "local"]]


def k_core(pairs, k):
    while True:
        u_cnt = pairs.groupby("user")["poi"].transform("size")
        p_cnt = pairs.groupby("poi")["user"].transform("size")
        keep = (u_cnt >= k) & (p_cnt >= k)
        if keep.all():
            return pairs
        pairs = pairs[keep]


def split(pairs):
    pairs = pairs.sort_values(["user", "time"], kind="mergesort")
    rank = pairs.groupby("user").cumcount()
    n = pairs.groupby("user")["poi"].transform("size")
    n_train = np.floor(n * 0.8).astype(int)
    n_val = np.floor(n * 0.9).astype(int) - n_train
    part = np.where(rank < n_train, "train", np.where(rank < n_train + n_val, "val", "test"))
    return pairs.assign(part=part)


def prepare(name, df, k):
    df = df.sort_values("time", kind="mergesort")
    first = df.drop_duplicates(["user", "poi"], keep="first")
    pairs = k_core(first[["user", "poi", "time", "local"]], k)

    pairs = pairs.assign(
        uid=pairs["user"].astype("category").cat.codes.astype(np.int32),
        iid=pairs["poi"].astype("category").cat.codes.astype(np.int32),
        hour=pairs["local"].dt.hour.astype(np.int8),
        weekend=(pairs["local"].dt.day_of_week >= 5).astype(np.int8),
    )
    pairs = split(pairs)

    out = ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    cols = ["uid", "iid", "time", "hour", "weekend"]
    for part in ["train", "val", "test"]:
        pairs.loc[pairs["part"] == part, cols].to_parquet(out / f"{part}.parquet", index=False)

    # POI coordinates (median over raw check-ins) and original ids, for the demo and figures
    poi_map = pairs.drop_duplicates("iid")[["iid", "poi"]]
    coords = df[df["poi"].isin(poi_map["poi"])].groupby("poi")[["lat", "lon"]].median()
    poi_map.merge(coords, left_on="poi", right_index=True).sort_values("iid") \
        .astype({"poi": str}).to_parquet(out / "pois.parquet", index=False)

    n_users, n_items = int(pairs["uid"].nunique()), int(pairs["iid"].nunique())
    # Leakage check: every val/test interaction is later than all of that user's train interactions
    last_train = pairs[pairs["part"] == "train"].groupby("uid")["time"].max()
    held = pairs[pairs["part"] != "train"]
    leak = int((held["time"].values < last_train.reindex(held["uid"]).values).sum())

    stats = {
        "dataset": name, "core": k,
        "raw_checkins": int(len(df)), "users": n_users, "pois": n_items,
        "interactions": int(len(pairs)),
        "train": int((pairs["part"] == "train").sum()),
        "val": int((pairs["part"] == "val").sum()),
        "test": int((pairs["part"] == "test").sum()),
        "density": len(pairs) / (n_users * n_items),
        "time_span": [str(pairs["time"].min()), str(pairs["time"].max())],
        "leaked_heldout_interactions": leak,
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=int, default=10)
    ap.add_argument("--datasets", nargs="+", default=["gowalla", "nyc"])
    args = ap.parse_args()
    loaders = {"gowalla": load_gowalla, "nyc": load_nyc}
    for name in args.datasets:
        prepare(name, loaders[name](), args.core)


if __name__ == "__main__":
    main()
