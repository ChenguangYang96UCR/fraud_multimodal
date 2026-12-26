"""One CSV row per scored event. All times use the same integer clock."""

import csv
import random
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite, log1p

import torch
from torch_geometric.data import Data


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def demo(root, seed, n=240):
    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    concepts = [
        "multiple counterparties",
        "repeated payments",
        "small payments",
        "large payments",
        "rapid transactions",
        "rapid repeated small payments",
    ]
    with (root / "concepts.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "definition", "published_at"])
        for j, c in enumerate(concepts):
            writer.writerow([j, c, 0 if j < 5 else n * 10])
    with (root / "events.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["id", "window", "t", "at", "u", "v", "amount", "text", "text_at", "verified_at", "concepts", "fraud", "label_at"]
        )
        for i in range(3 * n):
            w = i // n
            t = 10 * i
            group = i // 6
            k = group % (5 if w == 0 else 6)
            if k in (4, 5):
                t = 10 * (i - i % 6) + i % 6
            u = f"a{group}"
            v = f"b{group}_{i % 6 if k == 0 else 0}"
            a = (
                rng.uniform(1, 9)
                if k in (2, 5)
                else rng.uniform(30, 100) * (20 if k == 3 else 1)
            )
            labels = [k] if k != 5 else [1, 2, 4, 5]
            # Deliberately noisy synthetic task, with no outcome in the text.
            y = int(rng.random() < [0.07, 0.14, 0.04, 0.3, 0.18, 0.52][k])
            text = "" if rng.random() < 0.12 else "observed " + concepts[k]
            if i % 6 == 0:
                text = ""
                labels = []
            writer.writerow(
                [
                    i,
                    "ABC"[w],
                    t,
                    t,
                    u,
                    v,
                    round(a, 2),
                    text,
                    t,
                    t + 20,
                    "|".join(map(str, labels)),
                    y,
                    t + rng.randrange(10, 220),
                ]
            )
    print("Synthetic B and C start times:", 10 * n, 20 * n)


@dataclass
class Event:
    id: str
    at: int
    graph: Data
    text: str
    verified: int
    tags: set
    y: int
    label_at: int


def snapshot(history, adj, u, v, t, idx):
    nodes = sorted({u, v} | adj[u] | adj[v])
    pos = {x: j for j, x in enumerate(nodes)}
    edges, attr, features = [], [], []
    for a in nodes:
        amounts, times, peers = [], [], set()
        for b, ts, val, event in history[a]:
            if ts > t or b not in pos:
                continue
            edges.append((pos[a], pos[b]))
            attr.append([log1p(val), log1p(t - ts), float(event == idx)])
            amounts.append(val)
            times.append(ts)
            peers.add(b)
        features.append(
            [
                log1p(len(peers)),
                log1p(len(amounts)),
                log1p(sum(amounts)),
                log1p(sum(amounts) / len(amounts)),
                log1p(max(amounts)),
                log1p(t - max(times)),
                float(a in (u, v)),
            ]
        )
    return Data(
        x=torch.tensor(features),
        edge_index=torch.tensor(edges).T.contiguous(),
        edge_attr=torch.tensor(attr),
        endpoints_index=torch.tensor([[pos[u]], [pos[v]]]),
        target=torch.tensor([next(x for x in attr if x[-1])]),
    )


def load(root):
    defs = {}
    for r in rows(root / "concepts.csv"):
        if r["id"] in defs or not r["definition"].strip():
            raise ValueError("Invalid or duplicate concept")
        defs[r["id"]] = (r["definition"], int(r["published_at"]))
    windows = {w: [] for w in "ABC"}
    seen = set()
    last = None
    for r in rows(root / "events.csv"):
        w, idx = r["window"], r["id"]
        u, v, t, at, val = r["u"], r["v"], int(r["t"]), int(r["at"]), float(r["amount"])
        if (
            idx in seen
            or t > at
            or not isfinite(val)
            or val < 0
            or (
                last
                and (at < last[1] or w < last[0] or (w != last[0] and at == last[1]))
            )
        ):
            raise ValueError(f"Invalid event or time order: {idx}")
        if not last or w != last[0]:
            hist = defaultdict(list)
        seen.add(idx)
        last = (w, at)
        hist[u].append((v, t, val, idx))
        if u != v:
            hist[v].append((u, t, val, idx))
        # A late event must not introduce a neighbor through a later timestamp.
        adj = {a: {b for b, ts, _, _ in hist[a] if ts <= t} for a in (u, v)}
        graph = snapshot(hist, adj, u, v, t, idx)
        text = r["text"].strip() if r["text_at"] and int(r["text_at"]) <= at else ""
        tags = set(filter(None, r["concepts"].split("|")))
        y = int(r["fraud"]) if r["fraud"] else -1
        if not tags <= defs.keys() or y not in (-1, 0, 1):
            raise ValueError(idx)
        windows[w].append(
            Event(
                idx,
                at,
                graph,
                text,
                int(r["verified_at"] or 10**18),
                tags,
                y,
                int(r["label_at"] or 10**18),
            )
        )
    if not all(windows.values()):
        raise ValueError("All A/B/C windows required")
    return defs, *windows.values()


def embeddings(strings, model, device):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    enc = AutoModel.from_pretrained(model).eval().to(device)
    strings = sorted(set(strings) - {""})
    out = {}
    with torch.no_grad():
        for i in range(0, len(strings), 64):
            s = strings[i : i + 64]
            x = tok(
                s, padding=True, truncation=True, max_length=256, return_tensors="pt"
            ).to(device)
            mask = x.attention_mask.unsqueeze(-1)
            h = (enc(**x).last_hidden_state * mask).sum(1) / mask.sum(1)
            out.update(zip(s, h.cpu()))
    return out
