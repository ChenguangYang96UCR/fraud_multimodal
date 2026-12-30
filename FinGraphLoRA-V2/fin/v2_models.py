"""Model interfaces for paired ETH transfer experiments."""

from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from torch_geometric.data import Data
from torch_geometric.utils import add_remaining_self_loops, to_dense_adj

from . import gl_reference as gl
from .node import Encoder, step
from .node_model import TemporalFinGraphLoRA, drift
from .upstream import GNN, GNNLoRA
from .upstream_grace import GRACE


def classification(logits, y, kind):
    valid = y >= 0
    y = y[valid]
    logits = logits[valid]
    if not len(y):
        return logits.sum() * 0
    if kind == "weighted_bce":
        weight = ((y == 0).sum() / (y == 1).sum().clamp_min(1)).clamp(0.1, 50)
        return F.binary_cross_entropy_with_logits(logits, y.float(), pos_weight=weight)
    losses = F.cross_entropy(
        torch.stack([torch.zeros_like(logits), logits], 1), y, reduction="none"
    )
    if kind == "focal":
        losses = losses * (1 - (-losses).exp()).square()
    return losses.mean()


def pretrain(encoder, g, a):
    grace = GRACE(encoder, 64, 128, 0.05, 0.1).to(a.device)
    opt = torch.optim.Adam(grace.parameters(), lr=a.lr)
    best = float("inf")
    for _ in range(a.pretrain):
        loss = grace.compute_loss(g.x, g.edges)
        step(opt, loss)
        if loss.item() < best:
            best = loss.item()
            state = deepcopy(encoder.state_dict())
    encoder.load_state_dict(state)


class GraphLoRA(nn.Module):
    """Official cross-graph GAT path with external splits and ETH tensors."""

    def __init__(self, source, a):
        super().__init__()
        base = GNN(4, 64, nn.ReLU(), "GAT")
        pretrain(base, source, a)
        base.requires_grad_(False)
        self.net = GNNLoRA(4, 64, nn.ReLU(), base, "GAT", r=a.rank)
        for layer in self.net.conv:
            if getattr(layer, "lin", None) is not None:
                layer.lin = layer.lin_src
        self.project = gl.Projector(4, 4)
        self.head = gl.LogReg(64, 2)
        self.loader = DataLoader(source.x, batch_size=128, shuffle=True)
        self.mmd = gl.SMMDLoss()
        self.to(a.device)

    def begin(self, g, y, a):
        self.edges = add_remaining_self_loops(g.edges, num_nodes=len(y))[0]
        self.adj = to_dense_adj(self.edges, max_num_nodes=len(y))[0]
        self.ppr = gl.get_ppr_weight(Data(edge_index=self.edges))
        eye = torch.eye(len(y), device=y.device)
        self.mask = eye + 0.2 * (1 - eye) * ((y[:, None] == y) & (y >= 0))

    def forward(self, g):
        x = self.project(g.x)
        h, u, v = self.net(x, self.edges)
        return self.head(h), x, u, v

    def scores(self, g, a):
        return self(g)[0].softmax(1)[:, 1]

    def loss(self, g, y, a):
        logits, x, u, v = self(g)
        smmd = gl.batched_smmd_loss(x, self.loader, self.mmd, self.ppr, 128)
        ct = (
            0.5
            * (
                gl.batched_gct_loss(u, v, 1000, self.mask)
                + gl.batched_gct_loss(v, u, 1000, self.mask)
            ).mean()
        )
        p = logits.softmax(1)
        wt = (self.adj.numel() - self.adj.sum()) / self.adj.sum()
        rec = F.binary_cross_entropy_with_logits(p @ p.T, self.adj, pos_weight=wt)
        return {
            "cls": F.cross_entropy(logits[y >= 0], y[y >= 0]), "smmd": smmd, "gct": ct, "rec": rec
        }


class V2(TemporalFinGraphLoRA):
    def __init__(self, source, a):
        super().__init__(source.text.size(1), a.rank)
        self.to(a.device)
        pretrain(Encoder(self), source, a)
        self.net.gnn.requires_grad_(False)
        self.previous = source
        self.reference = self.project(source.x).detach()
        self.anchors = []

    @torch.no_grad()
    def begin(self, g, y, a):
        self.d = drift(self, self.previous, g)
        self.anchors = (
            [w.detach().clone() for w in self.deltas()] if self.seen_target else []
        )
        # Bootstrap missing classes from target training nodes only.
        self.old_memory = self.memory.clone()
        self.old_seen = self.seen.clone()
        if not a.no_memory and not self.seen.all():
            z = self(g, self.strength(self.d, a.no_gate))[1]
            labels = y.clone()
            for c in (0, 1):
                if self.seen[c]:
                    labels[y == c] = -1
            self.remember(z, labels, a.beta)

    @property
    def seen_target(self):
        return hasattr(self, "old_seen")

    def scores(self, g, a):
        return self(g, self.strength(self.d, a.no_gate))[0].sigmoid()

    def loss(self, g, y, a):
        return self.losses(
            g, y, self.reference, self.anchors, self.d, a, classification
        )

    @torch.no_grad()
    def advance(self, g, y, a):
        _, z, parts = self(g, self.strength(self.d, a.no_gate))
        self.memory.copy_(self.old_memory)
        self.seen.copy_(self.old_seen)
        if not a.no_memory:
            self.remember(z, y, a.beta)
        self.previous = g
        self.reference = parts[0].detach()


class MLP(nn.Module):
    def __init__(self, source, a):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 1)).to(
            a.device
        )

    def begin(self, g, y, a):
        pass

    def scores(self, g, a):
        return self.head(g.x).flatten().sigmoid()

    def loss(self, g, y, a):
        return {"cls": classification(self.head(g.x).flatten(), y, a.loss)}
