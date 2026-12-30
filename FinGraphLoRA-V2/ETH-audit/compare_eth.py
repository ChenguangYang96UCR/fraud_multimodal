"""Compare raw ETH snapshots before PyG transforms or training."""

import argparse
import csv
import hashlib
from pathlib import Path
import torch
from torch_geometric.data.data import Data, DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import GlobalStorage


def load(path):
    with torch.serialization.safe_globals(
        [Data, DataEdgeAttr, DataTensorAttr, GlobalStorage]
    ):
        g = torch.load(path, map_location="cpu", weights_only=True)
    return g if isinstance(g, dict) else g.to_dict()


def stats(g):
    x, y, e = g["x"], g["y"].flatten(), g["edge_index"]
    assert x.size(0) == len(y) and e.size(0) == 2
    return dict(
        nodes=len(y),
        edges=e.size(1),
        normal=int((y == 0).sum()),
        fraud=int((y == 1).sum()),
        fraud_pct=round(100 * float((y == 1).double().mean()), 3),
        fields=" ".join(sorted(g)),
        mean=x.double().mean(0).tolist(),
    )


def edges(g, undirected=False):
    pairs = g["edge_index"].t()
    if undirected:
        pairs = pairs.sort(dim=1).values
    return sorted(map(tuple, pairs.tolist()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument(
        "--reference", type=Path, default=Path(__file__).resolve().parent / "reference"
    )
    p.add_argument("--out", type=Path, default=Path("eth_comparison.csv"))
    a = p.parse_args()
    rows = []
    for f in sorted(a.reference.glob("*.pt")):
        other = a.data / (f.stem + "_continual_graph.pt")
        if not other.exists():
            other = a.data / f.name
        if not other.exists():
            raise FileNotFoundError(other)
        row = {"month": f.stem}
        r, l = load(f), load(other)
        for name, g, path in [("official", r, f), ("local", l, other)]:
            s = stats(g)
            print(f.stem, name, s)
            row.update({name + "_" + k: v for k, v in s.items()})
            row[name + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        for k in ["x", "y", "edge_index", "price", "news_prompt"]:
            if k not in r or k not in l:
                same = "missing"
            elif torch.is_tensor(r[k]):
                same = r[k].dtype == l[k].dtype and torch.equal(r[k], l[k])
            else:
                same = r[k] == l[k]
            row[k + "_equal"] = same
        row["same_directed_edge_multiset"] = edges(r) == edges(l)
        row["same_undirected_edge_multiset"] = edges(r, True) == edges(l, True)
        row["same_indexed_graph"] = all(
            row[k] for k in ["x_equal", "y_equal", "same_directed_edge_multiset"]
        )
        print("Same indexed graph:", row["same_indexed_graph"])
        rows.append(row)
    if not rows:
        raise ValueError("No reference snapshots")
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
