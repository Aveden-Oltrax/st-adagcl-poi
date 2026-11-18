import torch
import torch.nn as nn
import torch.nn.functional as F

from data import N_SLOTS


def propagate(adj, ego, n_layers, include_ego=True, perturb=None):
    """LightGCN propagation: mean of layer outputs. perturb(layer_out, k) may add noise per layer."""
    outs = [ego] if include_ego else []
    h = ego
    for k in range(n_layers):
        h = adj @ h
        if perturb is not None:
            h = perturb(h, k)
        outs.append(h)
    return torch.stack(outs).mean(0)


def bpr_loss(u, p, n):
    return -F.logsigmoid((u * p).sum(1) - (u * n).sum(1)).mean()


def info_nce(a, b, tau):
    a, b = F.normalize(a, dim=1), F.normalize(b, dim=1)
    logits = a @ b.t() / tau
    return F.cross_entropy(logits, torch.arange(len(a), device=a.device))


class Recommender(nn.Module):
    """Shared pieces: ego embeddings, optional time-slot embedding, scoring, BPR + L2 loss."""

    uses_graph = True

    def __init__(self, ds, cfg):
        super().__init__()
        self.ds, self.cfg = ds, cfg
        d = cfg["dim"]
        self.user = nn.Embedding(ds.n_users, d)
        self.item = nn.Embedding(ds.n_items, d)
        nn.init.normal_(self.user.weight, std=0.1)
        nn.init.normal_(self.item.weight, std=0.1)
        self.use_time = cfg.get("time", False)
        if self.use_time:
            self.slot = nn.Embedding(N_SLOTS, d)
            nn.init.zeros_(self.slot.weight)
        if self.uses_graph:
            self.adj = ds.norm_adj()

    def ego(self):
        return torch.cat([self.user.weight, self.item.weight])

    def encode(self, adj=None, **kw):
        if not self.uses_graph:
            return self.user.weight, self.item.weight
        h = propagate(self.adj if adj is None else adj, self.ego(), self.cfg["layers"], **kw)
        return h[:self.ds.n_users], h[self.ds.n_users:]

    @torch.no_grad()
    def final_embeddings(self):
        return self.encode()

    def query(self, users, slots, user_emb):
        q = user_emb[users]
        if self.use_time and slots is not None:
            q = q + self.slot(slots)
        return q

    def score(self, users, slots, user_emb, item_emb):
        return self.query(users, slots, user_emb) @ item_emb.t()

    def main_loss(self, batch, user_emb, item_emb):
        u, p, n, s = batch
        q = self.query(u, s, user_emb)
        loss = bpr_loss(q, item_emb[p], item_emb[n])
        reg = (self.user(u).pow(2).sum() + self.item(p).pow(2).sum() + self.item(n).pow(2).sum()) / (2 * len(u))
        if self.use_time:
            reg = reg + self.slot(s).pow(2).sum() / (2 * len(u))
        return loss + self.cfg["l2"] * reg

    def loss(self, batch):
        user_emb, item_emb = self.encode()
        main = self.main_loss(batch, user_emb, item_emb)
        return main, {"bpr": main.item()}

    def on_epoch_start(self, rng):
        pass

    def cl_loss(self, batch, view_a, view_b):
        """InfoNCE on the batch's unique users and items between two (user_emb, item_emb) views."""
        u, p = batch[0].unique(), batch[1].unique()
        tau = self.cfg["tau"]
        return info_nce(view_a[0][u], view_b[0][u], tau) + info_nce(view_a[1][p], view_b[1][p], tau)
