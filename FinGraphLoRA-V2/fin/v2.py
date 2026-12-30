"""Reproducible month-pair, continual and prequential evaluation on ETH accounts."""

import csv
import json
import random
from copy import copy, deepcopy
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score
from torch_geometric.data import Data
from torch_geometric.transforms import NormalizeFeatures

from . import node
from .node_data import prepare
from .train import metrics
from .v2_models import MLP, V2, GraphLoRA

MODELS = {"v2": V2, "graphlora": GraphLoRA, "mlp": MLP}
METRICS = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "F1",
    "precision",
    "recall",
    "fpr",
    "AP",
    "ROC_AUC",
    "precision_at_k",
    "recall_at_fpr_01",
    "prevalence",
    "majority_accuracy",
    "oracle_test_accuracy",
]


def table(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)


def split(n, seed):
    if n < 10:
        raise ValueError("The target must have at least ten nodes")
    ids = np.arange(n)
    np.random.RandomState(seed).shuffle(ids)
    return {
        name: part.tolist()
        for name, part in zip(
            ("train", "val", "test"), np.split(ids, [int(0.1 * n), int(0.2 * n)])
        )
    }


def report(y, s, k, threshold=0.5):
    y, s = np.asarray(y), np.asarray(s, dtype=np.float64)
    good = y >= 0
    y, s = y[good], s[good]
    if not len(y):
        raise ValueError("No labeled test nodes")
    pred = (s >= threshold).astype(int)
    r = metrics(y, s, threshold, k)
    r.update(
        accuracy=float((pred == y).mean()),
        balanced_accuracy=(1 - r["fpr"] + r["recall"]) / 2
        if r["ROC_AUC"] is not None
        else None,
        macro_f1=float(
            f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0)
        ),
        precision=float(precision_score(y, pred, zero_division=0)),
        prevalence=float(y.mean()),
        majority_accuracy=float(max(y.mean(), 1 - y.mean())),
    )
    return r


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fit(m, g, ids, a, folder):
    train, val, test = (ids[k] for k in ("train", "val", "test"))
    y = torch.full_like(g.y, -1)
    y[train] = g.y[train]
    m.begin(g, y, a)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=a.lr)
    trace = []
    candidates = []
    best = -1.0
    for epoch in range(1, a.epochs + 1):
        m.train()
        losses = m.loss(g, y, a)
        total = sum(getattr(a, k, 1.0) * v for k, v in losses.items())
        node.step(opt, total)
        m.eval()
        with torch.no_grad():
            prob = m.scores(g, a)
            if not torch.isfinite(prob).all():
                raise ValueError("Nonfinite prediction")
            # Argmax over [normal, fraud] resolves exact ties as normal.
            acc = float(((prob[val] > 0.5) == g.y[val]).float().mean())
            candidates.append(prob[test].cpu().numpy())
        trace.append(
            dict(
                epoch=epoch,
                val_accuracy=acc,
                total=total.item(),
                **{k: v.item() for k, v in losses.items()},
            )
        )
        if acc > best:
            best = acc
            chosen = epoch
            weights = deepcopy(m.state_dict())
        if a.patience and epoch - chosen >= a.patience:
            break
    m.load_state_dict(weights)
    # Test labels are consulted only after validation selection is final.
    actual = g.y[test].cpu().numpy()
    selected = candidates[chosen - 1]
    r = report(actual, selected, a.k, np.nextafter(0.5, 1.0))
    r.update(
        best_epoch=chosen,
        val_accuracy=best,
        epochs_run=len(trace),
        oracle_test_accuracy=float(
            ((np.stack(candidates) > 0.5) == actual).mean(1).max()
        ),
        train_n=len(train),
        val_n=len(val),
        train_positive=int((y == 1).sum()),
        val_positive=int(g.y[val].sum()),
    )
    if isinstance(m, V2):
        r.update(
            gate=m.strength(m.d, a.no_gate).item(),
            feature_mmd=m.d[0].item(),
            degree_tv=m.d[1].item(),
            prediction_shift=m.d[2].item(),
        )
    folder.mkdir(parents=True, exist_ok=True)
    table(folder / "history.csv", trace)
    table(
        folder / "predictions.csv",
        [
            {
                "node_id": i,
                "label": int(label),
                "score": float(score),
                "prediction": int(score > 0.5),
            }
            for i, label, score in zip(test, actual, selected)
        ],
    )
    torch.save(
        {"model": weights, "epoch": chosen, "month": g.month, "gate": r.get("gate")},
        folder / "selected.pt",
    )
    if isinstance(m, V2):
        m.advance(g, y, a)
    return r


def summary(rows, out):
    table(out / "results.csv", rows)
    grouped = {}
    for r in rows:
        for metric in METRICS:
            value = r.get(metric)
            if value is not None:
                for month in (r["month"], "ALL"):
                    k = r["protocol"], r["model"], month, metric
                    grouped.setdefault(k, {}).setdefault(r["seed"], []).append(value)
    totals = []
    for (protocol, model, month, metric), runs in grouped.items():
        means = [float(np.mean(v)) for v in runs.values()]
        totals.append(
            {
                "protocol": protocol,
                "model": model,
                "month": month,
                "metric": metric,
                "seeds": len(means),
                "observations": sum(map(len, runs.values())),
                "mean": float(np.mean(means)),
                "std": float(np.std(means, ddof=1)) if len(means) > 1 else None,
            }
        )
    table(out / "summary.csv", totals)
    paired = {}
    for r in rows:
        if r["protocol"] == "pair":
            paired.setdefault((r["seed"], r["month"]), {})[r["model"]] = r
    diffs = []
    for (seed, month), group in paired.items():
        if "v2" in group and "graphlora" in group:
            left, right = group["v2"], group["graphlora"]
            diffs.append(
                dict(
                    seed=seed,
                    month=month,
                    **{
                        f"delta_{k}": left[k] - right[k]
                        if left[k] is not None
                        else None
                        for k in (
                            "accuracy",
                            "balanced_accuracy",
                            "macro_f1",
                            "AP",
                            "ROC_AUC",
                        )
                    },
                )
            )
    table(out / "paired.csv", diffs)


def main(argv=None):
    p = node.parser()
    p.description = __doc__
    p.set_defaults(out=Path("runs/v2"), epochs=100)
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument(
        "--protocols",
        nargs="+",
        choices=["pair", "continual", "rolling"],
        default=["pair", "continual"],
    )
    p.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    p.add_argument("--loss", choices=["ce", "weighted_bce", "focal"], default="ce")
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--rolling-epochs", type=int, default=25)
    a = p.parse_args(argv)
    seeds = a.seeds or [a.seed]
    if any(len(v) != len(set(v)) for v in (seeds, a.models, a.protocols)):
        p.error("Duplicate seeds, models or protocols")
    if (
        min(a.pretrain, a.epochs, a.rank, a.k) < 1
        or a.patience < 0
        or not 0 <= a.beta < 1
        or not 0 <= a.fraction <= 1
        or (a.shots is not None and a.shots < 0)
        or a.source_only
    ):
        p.error("Check hyperparameters. Use fin.node for source-only training.")
    if a.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    a.out.mkdir(exist_ok=True, parents=True)
    if (
        "v2" not in a.models
        and "continual" not in a.protocols
        and "rolling" not in a.protocols
        and not a.prepare_only
    ):
        a.no_text = True
    graphs, mean, std = prepare(a)
    if a.prepare_only:
        return
    if len(graphs) < 2:
        p.error("At least two months required")
    supervised = any(k != "rolling" for k in a.protocols)
    if supervised and any((g.y < 0).any() for g in graphs[1:]):
        p.error("The MOE-GTL split requires fully labeled targets")
    (a.out / "settings.json").write_text(json.dumps(vars(a), default=str, indent=2))
    normalized = []
    for g in graphs:
        n = copy(g)
        n.x = NormalizeFeatures()(Data(x=g.raw.clone())).x.to(a.device)
        normalized.append(n)
    rows = []
    for seed in seeds:
        root = a.out / f"seed_{seed}"
        root.mkdir(parents=True, exist_ok=True)
        if supervised:
            splits = {g.month: split(len(g.y), seed) for g in normalized[1:]}
            (root / "splits.json").write_text(json.dumps(splits, indent=2))
            for protocol in ("pair", "continual"):
                if protocol not in a.protocols:
                    continue
                for name in a.models if protocol == "pair" else ["v2"]:
                    for i, g in enumerate(normalized[1:], 1):
                        src = normalized[i - 1]
                        if i == 1 or protocol == "pair":
                            seed_all(seed)
                            m = MODELS[name](src, a)
                        folder = root / protocol / name / g.month
                        result = fit(m, g, splits[g.month], a, folder)
                        rows.append(
                            dict(
                                seed=seed,
                                protocol=protocol,
                                model=name,
                                source=src.month,
                                month=g.month,
                                **result,
                            )
                        )
                        print(
                            seed,
                            protocol,
                            name,
                            g.month,
                            "accuracy",
                            round(result["accuracy"], 4),
                            "AP",
                            result["AP"],
                            flush=True,
                        )
        if "rolling" in a.protocols:
            opts = copy(a)
            opts.epochs = a.rolling_epochs
            opts.seed = seed
            opts.out = root / "rolling"
            for name in ("rolling", "frozen"):
                if opts.mode not in ("both", name):
                    continue
                for record in node.experiment(
                    graphs, mean, std, opts, name == "frozen"
                ):
                    data = np.genfromtxt(
                        opts.out / name / (record["month"] + ".csv"),
                        delimiter=",",
                        names=True,
                    )
                    r = report(
                        data["label"].astype(int), data["score"], a.k, a.threshold
                    )
                    rows.append(
                        dict(
                            seed=seed,
                            protocol="rolling",
                            model=name,
                            source=record["trained_through"],
                            month=record["month"],
                            **r,
                        )
                    )
        summary(rows, a.out)
    return rows


if __name__ == "__main__":
    main()
