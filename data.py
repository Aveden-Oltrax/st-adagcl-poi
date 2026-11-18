"""Dataset loading, graph construction and BPR sampling."""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

DATA = Path(__file__).parent / "data"
N_SLOTS = 48  # hour of day x weekday/weekend
warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")


def slot_of(df):
    return (df["hour"].to_numpy().astype(np.int64) * 2 + df["weekend"].to_numpy()).astype(np.int64)


class Dataset:
    def __init__(self, name, device):
        d = DATA / name
        self.name = name
        self.device = device
        self.stats = json.loads((d / "stats.json").read_text())
        self.n_users, self.n_items = self.stats["users"], self.stats["pois"]
        self.train = pd.read_parquet(d / "train.parquet")
        self.val = pd.read_parquet(d / "val.parquet")
        self.test = pd.read_parquet(d / "test.parquet")

        self.train_u = self.train["uid"].to_numpy().astype(np.int64)
        self.train_i = self.train["iid"].to_numpy().astype(np.int64)
        self.train_s = slot_of(self.train)
        self.train_keys = np.sort(self.train_u * self.n_items + self.train_i)

        self.item_pop = np.bincount(self.train_i, minlength=self.n_items)
        self.user_train_count = np.bincount(self.train_u, minlength=self.n_users)

        # Per-user items to mask when ranking: train items for validation, train+val for test
        self.mask_val = self._csr(self.train)
        self.mask_test = self._csr(pd.concat([self.train, self.val]))

        # Interaction edge list (user, item) on the device, used by graph encoders
        self.edge_u = torch.as_tensor(self.train_u, device=device)
        self.edge_i = torch.as_tensor(self.train_i, device=device)

    def _csr(self, df):
        m = sp.csr_matrix((np.ones(len(df), dtype=np.float32), (df["uid"], df["iid"])),
                          shape=(self.n_users, self.n_items))
        m.data[:] = 1.0
        return m

    def _structure(self, u, i):
        """CSR layout of the symmetric bipartite graph for interactions (u, i)."""
        n = self.n_users + self.n_items
        rows = torch.cat([u, i + self.n_users])
        cols = torch.cat([i + self.n_users, u])
        order = torch.argsort(rows * n + cols)
        crow = torch.zeros(n + 1, dtype=torch.int64, device=self.device)
        crow[1:] = torch.bincount(rows, minlength=n).cumsum(0)
        return rows, cols, order, crow

    def norm_adj(self, edge_weight=None, keep=None):
        """Symmetric-normalised bipartite adjacency D^-1/2 A D^-1/2 as a Graph.

        edge_weight: optional per-interaction weights (differentiable); keep: optional bool mask.
        """
        u, i = self.edge_u, self.edge_i
        w = torch.ones(len(u), device=self.device) if edge_weight is None else edge_weight
        if keep is not None:
            u, i, w = u[keep], i[keep], w[keep]
            rows, cols, order, crow = self._structure(u, i)
        else:
            if not hasattr(self, "_full"):
                self._full = self._structure(u, i)
            rows, cols, order, crow = self._full
        n = self.n_users + self.n_items
        vals = torch.cat([w, w])
        deg = torch.zeros(n, device=self.device).index_add(0, rows, vals)
        dinv = deg.clamp(min=1e-8).pow(-0.5)
        vals = dinv[rows] * vals * dinv[cols]
        return Graph(crow, cols[order], rows[order], vals[order], n)

    def bpr_batches(self, batch_size, rng):
        """Yield (users, pos_items, neg_items, slots) over one shuffled pass of the train set."""
        n = len(self.train_u)
        perm = rng.permutation(n)
        neg = rng.integers(0, self.n_items, n)
        # resample negatives that collide with a training interaction (a few passes suffice at these densities)
        for _ in range(3):
            bad = np.isin(self.train_u * self.n_items + neg, self.train_keys)
            if not bad.any():
                break
            neg[bad] = rng.integers(0, self.n_items, bad.sum())
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            yield tuple(torch.as_tensor(a[idx], device=self.device)
                        for a in (self.train_u, self.train_i, neg, self.train_s))


class Graph:
    """Symmetric sparse matrix in CSR layout; `graph @ h` is differentiable w.r.t. h and the values."""

    def __init__(self, crow, col, row, vals, n):
        self.crow, self.col, self.row, self.vals, self.n = crow, col, row, vals, n

    def __matmul__(self, h):
        return _SymSpMM.apply(self.vals, h, self)


class _SymSpMM(torch.autograd.Function):
    # torch's generic sparse backward transposes the matrix on every call; the graph is symmetric,
    # so A^T g = A g, which is ~4x faster on Gowalla.
    @staticmethod
    def forward(ctx, vals, h, g):
        ctx.g = g
        ctx.save_for_backward(vals, h)
        return torch.sparse_csr_tensor(g.crow, g.col, vals, (g.n, g.n)) @ h

    @staticmethod
    def backward(ctx, grad):
        vals, h = ctx.saved_tensors
        g = ctx.g
        grad_h = torch.sparse_csr_tensor(g.crow, g.col, vals, (g.n, g.n)) @ grad
        grad_vals = None
        if ctx.needs_input_grad[0]:
            # d out[r] / d vals[r, c] = h[c]; this per-edge gather is the dominant cost (~130 ms/layer on Gowalla)
            grad_vals = (grad[g.row] * h[g.col]).sum(1)
        return grad_vals, grad_h, None
