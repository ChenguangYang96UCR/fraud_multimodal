"""Convert a monthly transaction CSV to an edge-preserving ETH dictionary."""

import argparse
import csv
import datetime as dt
from pathlib import Path

import torch


def convert(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--out", type=Path, required=True)
    for name in ["sender", "recipient", "amount", "time", "label"]:
        p.add_argument("--" + name, required=True)
    p.add_argument("--available")
    p.add_argument(
        "--format", help="UTC strptime format. Default: integer Unix seconds."
    )
    a = p.parse_args(argv)

    def seconds(value):
        if not a.format:
            return int(value)
        when = dt.datetime.strptime(value, a.format)
        if when.tzinfo is None:
            when = when.replace(tzinfo=dt.UTC)
        return int(when.timestamp())

    ids = {}

    def account(value):
        value = value.strip().lower()
        if not value:
            raise ValueError(
                "Empty endpoint. Resolve contract creation rows explicitly."
            )
        return ids.setdefault(value, len(ids))

    src, dst, amount, time, label, available = [], [], [], [], [], []
    with a.csv.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            src.append(account(row[a.sender]))
            dst.append(account(row[a.recipient]))
            amount.append(float(row[a.amount]))
            time.append(seconds(row[a.time]))
            label.append(int(row[a.label].strip() or "-1"))
            if a.available:
                v = row[a.available].strip()
                available.append(seconds(v) if v and v != "-1" else -1)
    if not time or not set(label) <= {-1, 0, 1}:
        raise ValueError("Expected rows with binary or unknown fraud labels")
    data = {
        "edge_index": torch.tensor([src, dst]),
        "amount": torch.tensor(amount, dtype=torch.float64),
        "edge_time": torch.tensor(time),
        "edge_y": torch.tensor(label),
    }
    if a.available:
        data["label_at"] = torch.tensor(available)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("xb") as f:
        torch.save(data, f)
    print(a.out, len(time), "transactions")


if __name__ == "__main__":
    convert()
