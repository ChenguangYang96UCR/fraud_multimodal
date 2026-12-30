"""Full-graph temporal account adaptation with gated GraphLoRA residuals."""

import torch
import torch.nn.functional as F
from torch import nn

from .eth_model import objectives
from .upstream import GNN, GNNLoRA


def degree_hist(g):
    deg = torch.bincount(g.edges[1], minlength=len(g.x)).clamp_max(10)
    return torch.bincount(deg, minlength=11).float() / len(deg)


@torch.no_grad()
def drift(model, old, new):
    if old is None:
        return new.x.new_zeros(3)
    # The same pre-update model probes both graphs at unit adapter strength.
    n = len(old.x)
    z = torch.cat([old.x, new.x])
    k = torch.exp(-torch.cdist(z, z).square() / 8)
    mmd = (
        (k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean()).clamp_min(0).sqrt()
    )
    tv = 0.5 * (degree_hist(old) - degree_hist(new)).abs().sum()

    def rate(g):
        return model(g, 1.0)[0].sigmoid().mean()

    return torch.stack([mmd, tv, (rate(old) - rate(new)).abs()])


class TemporalGAT(GNNLoRA):
    def __init__(self, rank):
        super().__init__(64, 64, nn.ELU(), GNN(64, 64, nn.ELU(), "GAT"), "GAT", r=rank)
        for layer in self.conv:
            # Homogeneous PyG 2.6 GAT reads lin instead of lin_src.
            if getattr(layer, "lin", None) is not None:
                layer.lin = layer.lin_src

    def forward(self, x, edges, gamma):
        for i, (base, adapter) in enumerate(zip(self.gnn.conv, self.conv)):
            a, b = base(x, edges), adapter(x, edges)
            x = a + gamma * b
            if i + 1 < len(self.conv):
                x = self.activation(x)
        return x, a, b


class TemporalFinGraphLoRA(nn.Module):
    def __init__(self, text_dim, rank, proto_scale=1.0):
        super().__init__()
        self.project = nn.Linear(4, 64)
        self.net = TemporalGAT(rank)
        self.graph = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64))
        self.text = nn.Sequential(nn.Linear(text_dim, 64), nn.LayerNorm(64))
        self.fuse = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.LayerNorm(64))
        self.head = nn.Linear(64, 1)
        self.gate_weight = nn.Parameter(torch.ones(3))
        self.gate_bias = nn.Parameter(torch.tensor(-0.5))
        self.register_buffer("memory", torch.zeros(2, 64))
        self.register_buffer("seen", torch.zeros(2, dtype=torch.bool))
        self.proto_scale = proto_scale

    def strength(self, d, disabled=False):
        if disabled:
            return d.new_ones(())
        # Positive slopes make the response monotone for fixed parameters.
        return torch.sigmoid(self.gate_bias + F.softplus(self.gate_weight) @ d)

    def forward(self, g, gamma):
        mapped = self.project(g.x)
        h, a, b = self.net(mapped, g.edges, gamma)
        graph = self.graph(h)
        text = self.text(g.text)
        z = self.fuse(torch.cat([graph, text], 1))
        sims = F.normalize(z) @ self.memory.T
        logits = self.head(z).flatten()
        if self.seen.all():
            logits = logits + self.proto_scale * (sims[:, 1] - sims[:, 0])
        return logits, z, (mapped, a, b, graph, text, sims)

    def deltas(self):
        return [c.lin_src_b.weight @ c.lin_src_a.weight for c in self.net.conv]

    @torch.no_grad()
    def remember(self, z, y, beta):
        for cls in (0, 1):
            mask = y == cls
            if mask.any():
                p = F.normalize(z[mask].mean(0), dim=0)
                if self.seen[cls]:
                    p = beta * self.memory[cls] + (1 - beta) * p
                self.memory[cls] = F.normalize(p, dim=0)
                self.seen[cls] = True

    def losses(self, g, y, ref, anchors, d, args, classifier=None):
        logits, _z, (mapped, a, b, graph, text, sims) = self(
            g, self.strength(d, args.no_gate)
        )
        losses = objectives(mapped, ref, a, b, y, logits, g.edges)
        valid = y >= 0
        zero = logits.sum() * 0
        pos = ((y == 0).sum() / (y == 1).sum().clamp_min(1)).clamp(0.1, 50)
        losses["cls"] = (
            F.binary_cross_entropy_with_logits(
                logits[valid], y[valid].float(), pos_weight=pos
            )
            if valid.any()
            else zero
        )
        if classifier is not None:
            losses["cls"] = classifier(logits, y, args.loss)
        losses["proto"] = (
            F.cross_entropy(sims[valid] / 0.2, y[valid])
            if valid.any() and self.seen.all()
            else zero
        )
        losses["preserve"] = (
            torch.exp(-d.sum())
            * sum((w - old).square().sum() for w, old in zip(self.deltas(), anchors))
            if anchors
            else zero
        )
        # Identical descriptions share positives rather than becoming false negatives.
        if args.no_text:
            losses["align"] = zero
        else:
            score = F.normalize(graph) @ F.normalize(text).T / 0.1
            lookup = {s: i for i, s in enumerate(g.sentences)}
            ids = torch.tensor([lookup[s] for s in g.sentences], device=score.device)
            target = F.normalize((ids[:, None] == ids).float(), p=1)
            losses["align"] = 0.5 * (
                F.cross_entropy(score, target) + F.cross_entropy(score.T, target)
            )
        return losses
