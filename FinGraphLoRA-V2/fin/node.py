"""Temporal FinGraphLoRA for month-end Ethereum account classification."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .node_data import prepare
from .node_model import TemporalFinGraphLoRA, drift
from .train import metrics
from .upstream_grace import GRACE


class Encoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.project = m.project
        self.base = m.net.gnn

    def forward(self, x, e):
        return self.base(self.project(x), e)


def step(opt, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], 5, error_if_nonfinite=True)
    opt.step()


def pretrain(m, g, a, path):
    grace = GRACE(Encoder(m), 64, 128, 0.05, 0.1).to(a.device)
    opt = torch.optim.Adam(grace.parameters(), lr=a.lr)
    trace = []
    for _ in range(a.pretrain):
        loss = grace.compute_loss(g.x, g.edges)
        step(opt, loss)
        trace.append(loss.item())
    torch.save(grace.gnn.state_dict(), path / "grace.pt")
    m.net.gnn.requires_grad_(False)
    return trace


def supervision(g, a, source):
    y = g.y.clone()
    if source:
        if not ((y == 0).any() and (y == 1).any()):
            raise ValueError("Source requires both classes")
    elif a.shots is not None:
        for c in (0, 1):
            ids = torch.where(y == c)[0]
            y[ids[torch.randperm(len(ids), device=y.device)[a.shots :]]] = -1
    else:
        y[torch.rand(len(y), device=y.device) >= a.fraction] = -1
    return y


def adapt(m, g, y, d, ref, a):
    anchors = [w.detach().clone() for w in m.deltas()] if ref is not None else []
    before = [w.detach().clone() for w in m.deltas()]
    if ref is None:
        ref = m.project(g.x).detach()
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=a.lr)
    trace = []
    m.train()
    m.net.gnn.eval()
    for _ in range(a.epochs):
        losses = m.losses(g, y, ref, anchors, d, a)
        step(opt, sum(getattr(a, k, 1.0) * v for k, v in losses.items()))
        trace.append({k: v.item() for k, v in losses.items()})
    m.eval()
    with torch.no_grad():
        _, z, parts = m(g, m.strength(d, a.no_gate))
        if not a.no_memory:
            m.remember(z, y, a.beta)
        return parts[0].detach(), {
            "losses": trace,
            "selected": torch.where(y >= 0)[0].tolist(),
            "positives": int((y == 1).sum()),
            "delta_norms": [float((w - v).norm()) for w, v in zip(m.deltas(), before)],
        }


@torch.no_grad()
def evaluate(m, g, d, a, folder, trained):
    gamma = m.strength(d, a.no_gate)
    scores = m(g, gamma)[0].sigmoid().cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite account scores")
    y = g.y.cpu().numpy()
    keep = y >= 0
    result = metrics(y[keep], scores[keep], a.threshold, a.k)
    result.update(
        month=g.month,
        trained_through=trained,
        gate=gamma.item(),
        feature_mmd=d[0].item(),
        degree_tv=d[1].item(),
        prediction_shift=d[2].item(),
        prevalence=float(y[keep].mean()) if keep.any() else None,
    )
    with (folder / f"{g.month}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node_id", "score", "label"])
        w.writerows(zip(range(len(y)), scores, y))
    print(
        folder.name,
        g.month,
        "AP",
        result["AP"],
        "AUC",
        result["ROC_AUC"],
        "gate",
        result["gate"],
    )
    return result


def experiment(graphs, mean, std, a, frozen):
    torch.manual_seed(a.seed)
    folder = a.out / ("frozen" if frozen else "rolling")
    folder.mkdir(parents=True, exist_ok=True)
    m = TemporalFinGraphLoRA(graphs[0].text.size(1), a.rank).to(a.device)
    report = {"settings": vars(a), "frozen": frozen, "training": {}, "evaluation": []}
    previous = ref = None
    start = 0
    if frozen and a.mode == "both":
        # Reuse the exact source fit, including on nondeterministic GPU kernels.
        previous = graphs[0]
        directory = a.out / "rolling"
        log = json.loads((directory / "metrics.json").read_text())
        report["grace"] = log["grace"]
        report["training"][previous.month] = log["training"][previous.month]
        checkpoint = f"model_{previous.month}.pt"
        for file in ("grace.pt", checkpoint):
            shutil.copyfile(directory / file, folder / file)
        state = torch.load(
            folder / checkpoint, map_location=a.device, weights_only=True
        )
        m.load_state_dict(state["state"])
        ref = state["reference"]
        start = 1
    else:
        report["grace"] = pretrain(m, graphs[0], a, folder)
    for i, g in enumerate(graphs[start:], start):
        m.eval()
        d = drift(m, previous, g)
        if i:
            report["evaluation"].append(evaluate(m, g, d, a, folder, previous.month))
        if i == 0 or (not frozen and i < len(graphs) - 1):
            y = supervision(g, a, i == 0)
            ref, record = adapt(m, g, y, d, ref, a)
            report["training"][g.month] = record
            previous = g
            torch.save(
                {
                    "state": m.state_dict(),
                    "month": g.month,
                    "mean": mean,
                    "std": std,
                    "reference": ref,
                    "rank": a.rank,
                    "text_dim": g.text.size(1),
                },
                folder / f"model_{g.month}.pt",
            )
        (folder / "metrics.json").write_text(
            json.dumps(report, indent=2, default=str, allow_nan=False)
        )
    rows = report["evaluation"]
    report["macro"] = {}
    for key in (
        "AP",
        "ROC_AUC",
        "F1",
        "recall_at_fpr_01",
        "precision_at_k",
        "prevalence",
    ):
        values = [r[key] for r in rows if r[key] is not None]
        if values:
            report["macro"][key] = sum(values) / len(values)
    (folder / "metrics.json").write_text(
        json.dumps(report, indent=2, default=str, allow_nan=False)
    )
    if rows:
        with (folder / "monthly.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("../data/eth"))
    p.add_argument("--out", type=Path, default=Path("runs/node"))
    p.add_argument("--cache", type=Path)
    p.add_argument("--encoder", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--mode", choices=["rolling", "frozen", "both"], default="both")
    for k in ["start", "end"]:
        p.add_argument("--" + k)
    for k in [
        "trusted-pt",
        "generic",
        "directed",
        "prepare-only",
        "source-only",
        "no-memory",
        "no-text",
        "no-gate",
    ]:
        p.add_argument("--" + k, action="store_true")
    for k, v in [
        ("epochs", 25),
        ("pretrain", 30),
        ("seed", 42),
        ("rank", 8),
        ("k", 20),
    ]:
        p.add_argument("--" + k, type=int, default=v)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--shots", type=int)
    group.add_argument("--fraction", type=float, default=1.0)
    for k, v in [
        ("lr", 0.001),
        ("beta", 0.8),
        ("threshold", 0.5),
        ("smmd", 0.1),
        ("gct", 0.1),
        ("rec", 0.1),
        ("align", 0.1),
        ("proto", 0.1),
        ("preserve", 0.1),
    ]:
        p.add_argument("--" + k, type=float, default=v)
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    if (
        min(a.epochs, a.pretrain, a.rank, a.k) < 1
        or not 0 <= a.fraction <= 1
        or not 0 <= a.beta < 1
        or (a.shots is not None and a.shots < 0)
    ):
        raise ValueError("Invalid training settings")
    if a.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    graphs, mean, std = prepare(a)
    if a.prepare_only:
        return
    if len(graphs) < 2 and not a.source_only:
        raise ValueError(
            "Transfer needs at least two months. Use --source-only for a training smoke test."
        )
    if a.source_only:
        graphs = graphs[:1]
    results = {}
    for name in ("rolling", "frozen"):
        if a.mode in ("both", name):
            results[name] = experiment(graphs, mean, std, a, name == "frozen")
    if len(results) == 2 and len(graphs) > 1:
        with (a.out / "comparison.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "month",
                    "rolling_AP",
                    "frozen_AP",
                    "delta_AP",
                    "rolling_AUC",
                    "frozen_AUC",
                ]
            )
            for r, b in zip(results["rolling"], results["frozen"]):
                diff = r["AP"] - b["AP"] if r["AP"] is not None else None
                w.writerow(
                    [r["month"], r["AP"], b["AP"], diff, r["ROC_AUC"], b["ROC_AUC"]]
                )
    return results


if __name__ == "__main__":
    main()
