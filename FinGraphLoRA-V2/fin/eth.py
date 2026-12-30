"""Walk-forward ETH edge classification with frozen-source and rolling protocols."""

import argparse
import calendar
import csv
import json
from pathlib import Path

import torch

from .data import embeddings
from .eth_data import Window, inspect, months, read
from .eth_model import EdgeModel
from .train import metrics
from .upstream_grace import GRACE

RULES = [
    "First observed outgoing and incoming activity for this pair of accounts.",
    "The sender previously sent funds.",
    "The recipient previously received funds.",
    "The sender previously received funds.",
    "The sender previously paid this recipient.",
    "The sender transfers funds to itself.",
]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("../data/eth"))
    p.add_argument("--out", type=Path, default=Path("runs/eth"))
    for key in [
        "inspect",
        "trusted-pt",
        "ordered",
        "relative-time",
        "unit-amount",
        "price",
        "freeze",
        "assume-month-end",
    ]:
        p.add_argument("--" + key, action="store_true")
    for key in ["source-month", "end-month", "label", "time", "available"]:
        p.add_argument("--" + key)
    p.add_argument("--shots", type=int, help="At most K mature target labels per class")
    p.add_argument("--amount", default="amount")
    p.add_argument("--amount-col", type=int)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--encoder",
        help="Optional sentence transformer for behavior rules. Default: one-hot.",
    )
    for key, value in [
        ("epochs", 3),
        ("pretrain", 3),
        ("batch", 128),
        ("rank", 8),
        ("seed", 42),
        ("k", 20),
    ]:
        p.add_argument("--" + key, type=int, default=value)
    for key, value in [
        ("lr", 0.001),
        ("threshold", 0.5),
        ("fraction", 1.0),
        ("smmd", 0.1),
        ("gct", 0.1),
        ("rec", 0.1),
        ("align", 0.1),
        ("mask", 0.1),
    ]:
        p.add_argument("--" + key, type=float, default=value)
    return p


def step(opt, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        opt.param_groups[0]["params"], 5, error_if_nonfinite=True
    )
    opt.step()


def fit(model, data, month, a, reference):
    source = reference is None
    year, mm = map(int, month.split("-"))
    cutoff = (
        calendar.timegm((year, mm, calendar.monthrange(year, mm)[1], 0, 0, 0)) + 86400
    )
    y = data.y.clone()
    if data.available is not None:
        y[~((data.available >= 0) & (data.available < cutoff))] = -1
    if not source:
        y[torch.rand(len(y)) >= a.fraction] = -1
        if a.shots is not None:
            if a.shots < 0:
                raise ValueError("Negative shot count")
            for label in (0, 1):
                ids = torch.where(y == label)[0]
                y[ids[torch.randperm(len(ids))[a.shots :]]] = -1
    elif not ((y == 1).any() and (y == 0).any()):
        raise ValueError(
            "Source requires both fraud and normal transactions with mature labels."
        )
    weight = ((y == 0).sum() / (y == 1).sum().clamp_min(1)).clamp(0.1, 100).to(a.device)
    if source:
        grace = GRACE(model.net.gnn, 64, 128, 0.2, 0.2).to(a.device)
        opt = torch.optim.Adam(grace.parameters(), lr=a.lr)
        for epoch in range(a.pretrain):
            total = 0.0
            for sl, x, e, t in data.batches():
                loss = grace.compute_loss(x, e)
                step(opt, loss)
                total += loss.item() * len(t)
            print(month, "GRACE", epoch + 1, total / len(y))
        torch.save(model.net.gnn.state_dict(), a.out / "grace_gat.pt")
        model.net.gnn.requires_grad_(False)
        reference = data.x
    model.train()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    before = [c.lin_src_b.weight.detach().clone() for c in model.net.conv]
    for epoch in range(a.epochs):
        sums = {}
        # Rebuild a causal training bank each epoch.
        model.bank.zero_()
        model.counts.zero_()
        for sl, x, e, t in data.batches():
            n = len(t)
            result = model(x, e, n, t)
            ref = reference[torch.randint(len(reference), (n,))].to(a.device)
            losses = model.losses(
                result, t, e[:, (e < n).all(0)], ref, y[sl].to(a.device), weight
            )
            loss = sum(getattr(a, k, 1.0) * v for k, v in losses.items())
            step(opt, loss)
            model.update(result[1], t)
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + v.item() * n
        print(month, epoch + 1, {k: round(v / len(y), 6) for k, v in sums.items()})
    model.eval()
    model.bank.zero_()
    model.counts.zero_()
    with torch.no_grad():
        for sl, x, e, t in data.batches():
            model.update(model(x, e, len(t), t)[1], t)
    delta = [
        float((c.lin_src_b.weight.detach() - b).norm())
        for c, b in zip(model.net.conv, before)
    ]
    return {
        "mature": int((y >= 0).sum()),
        "fraud": int((y == 1).sum()),
        "adapter_delta": delta,
    }


@torch.no_grad()
def evaluate(model, data, month, a):
    model.eval()
    scores = torch.cat(
        [model(x, e, len(t), t)[0].sigmoid().cpu() for _, x, e, t in data.batches()]
    )
    if not scores.isfinite().all():
        raise ValueError("Nonfinite predictions")
    known = data.y >= 0
    with (a.out / f"{month}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["edge_row", "score", "label"])
        writer.writerows(zip(data.order.tolist(), scores.tolist(), data.y.tolist()))
    return metrics(data.y[known].numpy(), scores[known].numpy(), a.threshold, a.k)


def main(argv=None):
    a = parser().parse_args(argv)
    files = months(a.data)
    for m in (a.source_month, a.end_month):
        if m and m not in dict(files):
            raise ValueError(f"Month {m} not found. Use YYYY-MM.")
    files = [
        (m, f)
        for m, f in files
        if (not a.source_month or m >= a.source_month)
        and (not a.end_month or m <= a.end_month)
    ]
    if a.inspect:
        for m, f in files:
            inspect(f, a.trusted_pt)
        return
    if len(files) < 2:
        raise ValueError("Select a source and at least one target month")
    if not a.available and not a.assume_month_end:
        raise ValueError(
            "Specify --available FIELD (Unix seconds) or explicitly --assume-month-end"
        )
    if (
        min(a.epochs, a.pretrain, a.rank, a.k) < 1
        or a.batch < 2
        or not 0 <= a.fraction <= 1
    ):
        raise ValueError("Invalid training parameters")
    torch.manual_seed(a.seed)
    if a.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    a.out.mkdir(parents=True, exist_ok=True)
    report = {"config": vars(a), "training": {}, "evaluation": {}}
    trained = None
    ref = None
    for i, (month, path) in enumerate(files):
        data = Window(read(path, a.trusted_pt), a, month)
        if i == 0:
            text = torch.eye(len(RULES))
            if a.encoder:
                table = embeddings(RULES, a.encoder, a.device)
                text = torch.stack([table[r] for r in RULES])
            model = EdgeModel(data.x.size(1), a.rank, text).to(a.device)
        else:
            if data.x.size(1) != ref.size(1):
                raise ValueError("Feature width changed between months")
            result = evaluate(model, data, month, a)
            report["evaluation"][month] = dict(trained_through=trained, **result)
            print("Test", month, result)
        if i == 0 or (not a.freeze and i < len(files) - 1):
            report["training"][month] = fit(model, data, month, a, ref)
            trained = month
            ref = data.x
            torch.save(
                {
                    "model": model.state_dict(),
                    "trained_through": trained,
                    "input_dim": ref.size(1),
                    "rank": a.rank,
                },
                a.out / "latest.pt",
            )
        (a.out / "metrics.json").write_text(json.dumps(report, indent=2, default=str))
    return report


if __name__ == "__main__":
    main()
