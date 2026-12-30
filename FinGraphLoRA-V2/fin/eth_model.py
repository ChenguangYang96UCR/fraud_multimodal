"""GraphLoRA objectives on sampled temporal transaction graphs."""

import torch
import torch.nn.functional as F
from torch import nn

from .model import FinGraphLoRA, reconstruct, structure
from .upstream import GNN, GNNLoRA


def smmd(x, ref, adj):
    n = len(x)
    eye = torch.eye(n, device=x.device)
    a = adj + eye
    scale = a.sum(1).rsqrt()
    h = scale[:, None] * a * scale
    r = 0.05 * torch.linalg.inv(eye - 0.95 * h)
    r = torch.where(r > 0, r, r[r > 0].min())
    w = F.normalize(torch.log1p(1 / r.clamp_min(1e-20)), p=1) * n
    z = torch.cat([x, ref])
    dist = torch.cdist(z, z).square()
    bw = (dist.detach().sum() / (len(z) * (len(z) - 1))).clamp_min(1e-7)
    kernel = sum(torch.exp(-dist / (bw * k)) for k in (0.25, 0.5, 1, 2, 4))
    return (
        (kernel[:n, :n] * w).mean() + kernel[n:, n:].mean() - 2 * kernel[:n, n:].mean()
    )


def objectives(x, ref, a, b, y, logits, edges):
    n = len(y)
    adj = x.new_zeros(n, n)
    i, j = edges
    adj[i, j] = adj[j, i] = 1
    eye = torch.eye(n, device=x.device)
    mask = eye + 0.1 * (1 - eye) * ((y[:, None] == y) & (y >= 0))
    a, b = [F.normalize(z, eps=1e-4) for z in (a, b)]

    def gct(u, v):
        inter = (2 * u @ v.T).exp()
        intra = (2 * u @ u.T).exp()
        return (
            -((mask * inter).sum(1) / (inter.sum(1) + intra.sum(1) - intra.diag()))
            .log()
            .mean()
        )

    p = logits.sigmoid()
    probs = torch.stack([1 - p, p], 1)
    rec = (
        F.binary_cross_entropy_with_logits(
            probs @ probs.T,
            adj,
            pos_weight=(n * n - adj.sum()) / adj.sum().clamp_min(1),
        )
        if i.numel()
        else logits.sum() * 0
    )
    return {"smmd": smmd(x, ref, adj), "gct": (gct(a, b) + gct(b, a)) / 2, "rec": rec}


class EdgeModel(nn.Module):
    def __init__(self, d, rank, text):
        super().__init__()
        self.project = nn.Linear(d, d)
        nn.init.eye_(self.project.weight)
        nn.init.zeros_(self.project.bias)
        base = GNN(d, 64, nn.Identity(), "GAT")
        self.net = GNNLoRA(d, 64, nn.Identity(), base, "GAT", r=rank)
        for layer in self.net.conv:
            # PyG 2.6 uses lin for homogeneous graphs, bypassing lin_src.
            if getattr(layer, "lin", None) is not None:
                layer.lin = layer.lin_src
        self.readout = nn.Linear(64, 256)
        self.fin = FinGraphLoRA(text.size(1), rank)
        del self.fin.graph
        self.register_buffer("text", text)
        self.register_buffer("bank", torch.zeros(len(text), 64))
        self.register_buffer("counts", torch.zeros(len(text)))

    def forward(self, x, edges, n, types):
        x = self.project(x)
        h, a, b = self.net(x, edges)
        h = self.readout(h[:n])
        z, mu, std = self.fin.encode(h)
        w = self.fin.t(self.text)
        # One behavior description per transaction. Vectorize top-3 retrieval.
        valid = self.counts > 0
        extra = z.new_zeros(n, 3)
        extra[:, 2] = 1
        if valid.any():
            approx, best = reconstruct(w, w[valid], self.bank[valid])
            proto = torch.where(valid[:, None], self.bank, approx)
            ok = (valid | (best >= 0.5))[types]
            score = F.cosine_similarity(mu, proto[types]) * ok
            extra = torch.stack([score, score, (~ok).float()], 1)
        logits = self.fin.head(torch.cat([z, mu, extra], 1)).flatten()
        return logits, mu, (x[:n], a[:n], b[:n], h, z, std, w)

    @torch.no_grad()
    def update(self, mu, types):
        sums = self.bank * self.counts[:, None]
        sums.index_add_(0, types, mu.detach())
        self.counts.index_add_(0, types, torch.ones_like(types, dtype=torch.float))
        self.bank.copy_(sums / self.counts[:, None].clamp_min(1))

    def losses(self, result, types, edges, ref, y, weight):
        logits, mu, (x, a, b, h, z, std, w) = result
        known = y >= 0
        loss = objectives(x, ref, a, b, y, logits, edges)
        loss["cls"] = (
            F.binary_cross_entropy_with_logits(
                logits[known], y[known].float(), pos_weight=weight
            )
            if known.any()
            else logits.sum() * 0
        )
        tags = types.tolist()
        loss["align"] = structure(
            h.detach(),
            z,
            self.text[types],
            w[types],
            torch.arange(len(tags), device=x.device),
            tags,
        )
        # Cross-fit prototypes: each query uses only the opposite support fold.
        parts = []
        for fold in (0, 1):
            q = torch.arange(len(y), device=x.device) % 2 == fold
            if not q.any() or q.all():
                continue
            m = F.one_hot(types[~q], len(w)).float().T
            use = m.sum(1) > 0
            p = F.normalize(m[use], p=1) @ mu[~q]
            targets = F.one_hot(types[q], len(w))[:, use].bool()
            parts.append(
                self.fin.mask_loss(z[q], mu[q], std[q], p, w[use], targets, True)
            )
        loss["mask"] = sum(parts) / len(parts) if parts else logits.sum() * 0
        return loss
