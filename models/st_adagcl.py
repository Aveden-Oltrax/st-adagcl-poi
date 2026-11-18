"""ST-AdaGCL-lite: adaptive dual-view graph contrastive learning with a time-slot embedding.

Main task: LightGCN on the original graph, BPR with a time-aware user query (user + slot embedding).
Contrastive task: InfoNCE between two adaptively generated views
  * generative view  - node-adaptive perturbation: each layer output gets SimGCL-style noise scaled by a
                       learned per-node gate g(h) in (0, 2), kept at a mean budget of 1 by a penalty
  * denoising view   - a learnable low-rank edge scorer gives every interaction a keep probability; a
                       relaxed Bernoulli mask re-weights the adjacency, with a penalty that encourages
                       pruning; the scorer is updated every `denoise_every` steps (alternating schedule)
Loss = BPR + lambda_cl * InfoNCE + gate_budget + beta * mean(keep_prob) + L2.
Ablation switches (cfg): lambda_cl=0 (no CL), denoise=False (view B = original graph), time=False.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import Recommender


class STAdaGCL(Recommender):
    def __init__(self, ds, cfg):
        super().__init__(ds, cfg)
        d = cfg["dim"]
        self.gate = nn.Linear(d, 1)
        self.denoise = cfg.get("denoise", True)
        if self.denoise:
            # edge logit = s_u + s_i + <P e_u, Q e_i>: node biases plus a rank-r interaction term,
            # computed per node and only gathered per edge (cheap on ~1M edges)
            r = cfg["scorer_rank"]
            self.node_bias = nn.Linear(d, 1)
            self.proj_u = nn.Linear(d, r, bias=False)
            self.proj_i = nn.Linear(d, r, bias=False)
            nn.init.constant_(self.node_bias.bias, 1.0)  # s_u + s_i = 2 at start: keep ~88% of edges

    def generative_view(self):
        gates = []

        def perturb(h, k):
            g = 2 * torch.sigmoid(self.gate(h))
            gates.append(g)
            noise = F.normalize(torch.rand_like(h), dim=1)
            return h + torch.sign(h) * noise * self.cfg["eps"] * g

        view = self.encode(include_ego=False, perturb=perturb)
        budget = (torch.cat(gates).mean() - 1).pow(2)
        return view, budget

    def denoised_view(self):
        if not self.denoise:
            return self.encode(), torch.zeros((), device=self.ds.device)
        # The edge scorer is updated on every `denoise_every`-th step only; in between the mask is still
        # re-sampled but treated as a constant, which skips the expensive per-edge gradient.
        self.steps = getattr(self, "steps", 0) + 1
        if self.steps % self.cfg["denoise_every"] != 0:
            with torch.no_grad():
                adj = self.ds.norm_adj(edge_weight=self.edge_mask()[0])
            return self.encode(adj), torch.zeros((), device=self.ds.device)
        mask, keep_prob = self.edge_mask()
        adj = self.ds.norm_adj(edge_weight=mask)
        return self.encode(adj), keep_prob.mean()

    def edge_mask(self):
        users, items = self.user.weight, self.item.weight
        bu, bi = self.node_bias(users).squeeze(1), self.node_bias(items).squeeze(1)
        pu, qi = self.proj_u(users), self.proj_i(items)
        eu, ei = self.ds.edge_u, self.ds.edge_i
        logit = bu[eu] + bi[ei] + (pu[eu] * qi[ei]).sum(1)
        keep_prob = torch.sigmoid(logit)
        # relaxed Bernoulli (concrete) sample so the mask stays differentiable
        temp = self.cfg["mask_temp"]
        u = torch.rand_like(logit).clamp(1e-6, 1 - 1e-6)
        mask = torch.sigmoid((logit + torch.log(u) - torch.log(1 - u)) / temp)
        return mask, keep_prob

    def loss(self, batch):
        user_emb, item_emb = self.encode()
        main = self.main_loss(batch, user_emb, item_emb)
        parts = {"bpr": main.item()}
        if self.cfg["lambda_cl"] == 0:
            return main, parts
        view_a, budget = self.generative_view()
        view_b, keep = self.denoised_view()
        cl = self.cl_loss(batch, view_a, view_b)
        total = main + self.cfg["lambda_cl"] * cl + budget + self.cfg["beta"] * keep
        parts.update(cl=cl.item(), keep=keep.item(), budget=budget.item())
        return total, parts
