"""Baselines: MostPop, MF-BPR, LightGCN, SGL (edge dropout views) and SimGCL (noise views)."""
import torch
import torch.nn.functional as F

from .base import Recommender


class MostPop(Recommender):
    uses_graph = False
    trainable = False

    def __init__(self, ds, cfg):
        super().__init__(ds, cfg)
        self.pop = torch.as_tensor(ds.item_pop, dtype=torch.float32, device=ds.device)

    def score(self, users, slots, user_emb, item_emb):
        return self.pop.expand(len(users), -1).clone()


class MF(Recommender):
    uses_graph = False


class LightGCN(Recommender):
    pass


class SGL(Recommender):
    """SGL-ED: two edge-dropout views re-sampled every epoch, InfoNCE between them."""

    def on_epoch_start(self, rng):
        n = len(self.ds.train_u)
        drop = self.cfg["edge_drop"]
        self.view_adjs = [
            self.ds.norm_adj(keep=torch.as_tensor(rng.random(n) >= drop, device=self.ds.device))
            for _ in range(2)
        ]

    def loss(self, batch):
        user_emb, item_emb = self.encode()
        main = self.main_loss(batch, user_emb, item_emb)
        cl = self.cl_loss(batch, self.encode(self.view_adjs[0]), self.encode(self.view_adjs[1]))
        return main + self.cfg["lambda_cl"] * cl, {"bpr": main.item(), "cl": cl.item()}


def simgcl_noise(eps):
    def perturb(h, k):
        noise = F.normalize(torch.rand_like(h), dim=1)
        return h + torch.sign(h) * noise * eps
    return perturb


class SimGCL(Recommender):
    """SimGCL: uniform noise added to every layer output; InfoNCE between two noisy views."""

    def loss(self, batch):
        user_emb, item_emb = self.encode()
        main = self.main_loss(batch, user_emb, item_emb)
        p = simgcl_noise(self.cfg["eps"])
        a = self.encode(include_ego=False, perturb=p)
        b = self.encode(include_ego=False, perturb=p)
        cl = self.cl_loss(batch, a, b)
        return main + self.cfg["lambda_cl"] * cl, {"bpr": main.item(), "cl": cl.item()}
