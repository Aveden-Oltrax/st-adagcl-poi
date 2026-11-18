"""Full-ranking evaluation over all POIs.

Two protocols:
  * event-level (next-POI style): every held-out check-in (u, i, t) is a query; all POIs are ranked
    with context t, the user's already-seen POIs are masked, and we report Acc@K (hit rate) and NDCG@K.
  * user-level (collaborative-filtering style, as in LightGCN): all held-out POIs of a user form the
    relevant set; we report Recall@K and NDCG@K. Time-aware models use their time-agnostic score here.
"""
import numpy as np
import torch

from data import slot_of

KS = (10, 20)


def _mask_rows(scores, users, mask_csr):
    """Set already-seen items to -inf for each row (users is a cpu numpy array)."""
    indptr, indices = mask_csr.indptr, mask_csr.indices
    starts, ends = indptr[users], indptr[users + 1]
    lens = ends - starts
    if lens.sum() == 0:
        return scores
    rows = np.repeat(np.arange(len(users)), lens)
    cols = np.concatenate([indices[s:e] for s, e in zip(starts, ends)])
    scores[torch.as_tensor(rows, device=scores.device), torch.as_tensor(cols, device=scores.device)] = -float("inf")
    return scores


@torch.no_grad()
def event_level(model, ds, part="test", batch=2048, groups=None):
    df = ds.test if part == "test" else ds.val
    mask = ds.mask_test if part == "test" else ds.mask_val
    users = df["uid"].to_numpy().astype(np.int64)
    items = df["iid"].to_numpy().astype(np.int64)
    slots = slot_of(df)
    user_emb, item_emb = model.final_embeddings()
    kmax = max(KS)
    ranks = np.empty(len(users), dtype=np.int64)  # rank of the target (0-based), or kmax if outside top-kmax
    for s in range(0, len(users), batch):
        u = users[s:s + batch]
        tu = torch.as_tensor(u, device=ds.device)
        ts = torch.as_tensor(slots[s:s + batch], device=ds.device)
        scores = model.score(tu, ts, user_emb, item_emb)
        scores = _mask_rows(scores, u, mask)
        top = scores.topk(kmax, dim=1).indices.cpu().numpy()
        hit = top == items[s:s + batch, None]
        r = np.where(hit.any(1), hit.argmax(1), kmax)
        ranks[s:s + batch] = r
    out = {}
    for k in KS:
        inside = ranks < k
        out[f"Acc@{k}"] = float(inside.mean())
        out[f"NDCG@{k}"] = float(np.where(inside, 1.0 / np.log2(ranks + 2), 0.0).mean())
    out["MRR@20"] = float(np.where(ranks < kmax, 1.0 / (ranks + 1), 0.0).mean())
    if groups is not None:  # per-sparsity-group Acc@20 / NDCG@20
        g = groups[users]
        out["groups"] = {}
        for name in np.unique(g):
            sel = g == name
            out["groups"][str(name)] = {
                "events": int(sel.sum()),
                "Acc@20": float((ranks[sel] < 20).mean()),
                "NDCG@20": float(np.where(ranks[sel] < 20, 1.0 / np.log2(ranks[sel] + 2), 0.0).mean()),
            }
    return out


@torch.no_grad()
def user_level(model, ds, part="test", batch=2048):
    df = ds.test if part == "test" else ds.val
    mask = ds.mask_test if part == "test" else ds.mask_val
    truth = df.groupby("uid")["iid"].apply(np.array)
    users = truth.index.to_numpy().astype(np.int64)
    user_emb, item_emb = model.final_embeddings()
    kmax = max(KS)
    disc = 1.0 / np.log2(np.arange(2, kmax + 2))
    rec = {k: [] for k in KS}
    ndcg = {k: [] for k in KS}
    for s in range(0, len(users), batch):
        u = users[s:s + batch]
        tu = torch.as_tensor(u, device=ds.device)
        scores = model.score(tu, None, user_emb, item_emb)
        scores = _mask_rows(scores, u, mask)
        top = scores.topk(kmax, dim=1).indices.cpu().numpy()
        for row, uu in zip(top, u):
            rel = np.isin(row, truth[uu])
            n_rel = len(truth[uu])
            for k in KS:
                rec[k].append(rel[:k].sum() / n_rel)
                idcg = disc[:min(n_rel, k)].sum()
                ndcg[k].append((rel[:k] * disc[:k]).sum() / idcg)
    out = {}
    for k in KS:
        out[f"Recall@{k}"] = float(np.mean(rec[k]))
        out[f"NDCG@{k}"] = float(np.mean(ndcg[k]))
    return out


def sparsity_groups(ds):
    """Split users into three equal-size groups by number of training interactions."""
    counts = ds.user_train_count
    q1, q2 = np.quantile(counts, [1 / 3, 2 / 3])
    return np.where(counts <= q1, "sparse", np.where(counts <= q2, "medium", "dense")), (float(q1), float(q2))
