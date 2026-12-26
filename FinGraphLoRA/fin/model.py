import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import scatter

from .upstream import GATConv_lora


def mlp(a, b):
    return nn.Sequential(nn.Linear(a, 128), nn.GELU(), nn.Linear(128, b))


class TemporalLayer(nn.Module):
    """Use official GATConv_lora's initialized factors on temporal messages."""

    def __init__(self, rank):
        super().__init__()
        self.edge = nn.Linear(3, 128)
        self.base = nn.Linear(256, 128)
        self.adapter = GATConv_lora(256, 128, r=rank).lin_src

    def forward(self, x, g):
        src, dst = g.edge_index
        agg = scatter(
            x[src] + self.edge(g.edge_attr), dst, dim=0, dim_size=len(x), reduce="mean"
        )
        msg = torch.cat([x, agg], 1)
        return F.relu(self.base(msg) + self.adapter(msg))


class Graph(nn.Module):
    def __init__(self, rank):
        super().__init__()
        self.node = nn.Linear(7, 128)
        self.layers = nn.ModuleList(TemporalLayer(rank) for _ in range(2))
        self.read = mlp(387, 256)

    def forward(self, g):
        x = self.node(g.x)
        for layer in self.layers:
            x = layer(x, g)
        a, b = x[g.endpoints_index]
        return self.read(
            torch.cat([a + b, (a - b).abs(), global_mean_pool(x, g.batch), g.target], 1)
        )


def sim(x, y):
    return F.normalize(x) @ F.normalize(y).T


def transition(x):
    return (sim(x, x) / 0.1).fill_diagonal_(-torch.inf).softmax(1)


def kl(x, y):
    return (x * (x.clamp_min(1e-30).log() - y.clamp_min(1e-30).log())).sum(1).mean()


def diffusion(x, y, js=False):
    if len(x) < 3:
        return x.new_zeros(())
    p, q = transition(x), transition(y)

    def distance(a, b):
        if not js:
            return kl(a, b)
        m = (a + b) / 2
        return (kl(a, m) + kl(b, m)) / 2

    return 0.7 * distance(p, q) + 0.3 * distance(p @ p, q @ q)


def positive(logits, mask):
    good = mask.any(1)
    if not good.any():
        return logits.new_zeros(())
    return -(logits.log_softmax(1) * mask).sum(1)[good].div(mask.sum(1)[good]).mean()


def structure(h, z, t, w, idx, keys):
    loss = 0.1 * (diffusion(h, z) + diffusion(t, w))
    if len(idx):
        c = sim(z[idx], w) / 0.07
        mask = torch.tensor([[a == b for b in keys] for a in keys], device=z.device)
        loss = loss + 0.5 * (positive(c, mask) + positive(c.T, mask.T))
    return loss


def reconstruct(text, words, proto, m=3):
    s = sim(text, words)
    top, ids = s.topk(min(m, len(words)), dim=1)
    return ((top / 0.1).softmax(1).unsqueeze(-1) * proto[ids]).sum(1), top[:, 0]


class FinGraphLoRA(nn.Module):
    def __init__(self, text_dim, rank):
        super().__init__()
        self.graph = Graph(rank)
        self.g = mlp(256, 128)
        self.t = mlp(text_dim, 128)
        self.vae = mlp(128, 128)
        self.decoder = mlp(64, 128)
        self.mapping = mlp(64, 128)
        self.head = nn.Sequential(
            nn.Linear(195, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def encode(self, h):
        z = self.g(h)
        mu, raw = self.vae(z).chunk(2, dim=1)
        return z, mu, F.softplus(raw) + 1e-5

    def mask_loss(self, z, mu, std, p, w, targets, rel):
        sample = mu + torch.randn_like(mu) * std
        ir = (z - self.decoder(sample)).square().sum(1).mean()
        ir = (
            ir + 0.0005 * (mu.square() + std.square() - 1 - 2 * std.log()).sum(1).mean()
        )
        cl = positive(sim(mu, p) / 0.1, targets)
        cm = (self.mapping(p) - w).square().sum(1).mean()
        return ir + cl + cm + (diffusion(p, w, True) if rel else 0)

    def classify(self, z, mu, descriptions, keys, w, p, threshold, mode):
        # Flatten all available descriptions into a single retrieval batch.
        extra = z.new_zeros((len(z), 3))
        extra[:, 2] = 1
        if descriptions and len(p) and mode != "graph":
            owners, queries, ids = zip(*descriptions)
            query = torch.stack(queries)
            new, best = reconstruct(query, w, p, 1 if mode == "nearest" else 3)
            known = torch.tensor(
                [keys.index(k) if k in keys else -1 for k in ids], device=z.device
            )
            new = torch.where((known >= 0)[:, None], p[known.clamp_min(0)], new)
            owners = torch.tensor(owners, device=z.device)
            valid = ((known >= 0) | (best >= threshold)) & (new.norm(dim=1) > 1e-8)
            scores = F.cosine_similarity(mu[owners], new)
            for i in owners[valid].unique():
                top = scores[valid & (owners == i)].sort(descending=True).values[:3]
                extra[i] = torch.stack([top[0], top.mean(), top.new_zeros(())])
        return self.head(torch.cat([z, mu, extra], 1)).flatten(), extra
