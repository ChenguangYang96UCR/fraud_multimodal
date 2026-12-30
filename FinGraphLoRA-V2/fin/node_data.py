"""Monthly PyG account graphs and label-independent behavioral descriptions."""

import csv
import hashlib
import itertools
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch_geometric.data.data import Data, DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import GlobalStorage
from torch_geometric.utils import remove_self_loops, to_undirected

from .data import embeddings
from .eth_data import months, read


@dataclass
class Snapshot:
    month: str
    raw: torch.Tensor
    edges: torch.Tensor
    y: torch.Tensor
    sentences: list
    text: torch.Tensor | None = None
    x: torch.Tensor | None = None


def describe(row, generic=False):
    a, b, c, d = row
    if generic:
        return "Account measurements for this month. " + " ".join(
            f"Feature {i} is {v:.7g}." for i, v in enumerate(row, 1)
        )
    activity = (
        "both sent and received transfers"
        if c and d
        else "only sent transfers"
        if c
        else "only received transfers"
        if d
        else "had no recorded transfers"
    )
    balance = (
        "Incoming and outgoing amounts were equal."
        if a == b
        else (
            "Incoming value exceeded outgoing value."
            if b > a
            else "Outgoing value exceeded incoming value."
        )
    )
    return (
        f"This account {activity} this month. Outgoing transfers totaled {a:.7g} ETH across {int(c)} transactions. "
        f"Incoming transfers totaled {b:.7g} ETH across {int(d)} transactions. {balance}"
    )


def load_graph(month, path, a):
    with torch.serialization.safe_globals(
        [Data, DataEdgeAttr, DataTensorAttr, GlobalStorage]
    ):
        d = read(path, a.trusted_pt)
    x, e, y = [torch.as_tensor(d[k]) for k in ("x", "edge_index", "y")]
    if (
        x.ndim != 2
        or x.size(1) != 4
        or len(x) < 2
        or not x.isfinite().all()
        or (x < 0).any()
    ):
        raise ValueError(f"{month} requires finite nonnegative x [N,4]")
    if not a.generic and not torch.equal(x[:, 2:], x[:, 2:].round()):
        raise ValueError(
            "Expected integer transaction counts. Verify columns or use --generic."
        )
    if (
        y.shape not in [(len(x),), (len(x), 1)]
        or not ((y == -1) | (y == 0) | (y == 1)).all()
    ):
        raise ValueError("Expected one account label per row, 0, 1 or -1 for unknown")
    if (
        e.ndim != 2
        or e.size(0) != 2
        or e.dtype not in (torch.int64, torch.int32)
        or (e < 0).any()
        or (e >= len(x)).any()
    ):
        raise ValueError("Invalid edge_index")
    e = remove_self_loops(e.long())[0]
    if not a.directed:
        e = to_undirected(e, num_nodes=len(x))
    return Snapshot(
        month,
        x.float(),
        e,
        y.flatten().long(),
        [describe(r, a.generic) for r in x.tolist()],
    )


def prepare(a):
    files = months(a.data)
    selected = [
        (m, p)
        for m, p in files
        if (not a.start or m >= a.start) and (not a.end or m <= a.end)
    ]
    if (
        not selected
        or (a.start and a.start != selected[0][0])
        or (a.end and a.end != selected[-1][0])
    ):
        raise ValueError("Check requested month bounds (YYYY-MM)")
    graphs = [load_graph(m, p, a) for m, p in selected]
    indices = [int(g.month[:4]) * 12 + int(g.month[5:]) for g in graphs]
    if any(b != c + 1 for c, b in itertools.pairwise(indices)):
        raise ValueError("Missing month in selected range")
    folder = a.cache or a.out / "features"
    folder.mkdir(parents=True, exist_ok=True)
    pending = []
    for g in graphs:
        with (folder / f"{g.month}.csv").open("w", newline="", encoding="utf8") as f:
            w = csv.writer(f)
            w.writerow(["node_id", "description"])
            w.writerows(enumerate(g.sentences))
        if a.no_text:
            g.text = torch.zeros(len(g.raw), 384)
            continue
        key = hashlib.sha256(repr((a.encoder, g.sentences)).encode()).hexdigest()
        path = folder / f"{g.month}.pt"
        if path.exists():
            obj = torch.load(path, map_location="cpu", weights_only=True)
            if obj["key"] == key:
                g.text = obj["embeddings"]
        if g.text is None:
            pending.append((g, path, key))
    if pending:
        sentences = [s for g, _, _ in pending for s in g.sentences]
        if a.encoder == "hash":
            from sklearn.feature_extraction.text import HashingVectorizer

            unique = sorted(set(sentences))
            vectors = HashingVectorizer(
                n_features=384, analyzer="char", ngram_range=(3, 5)
            ).transform(unique)
            table = dict(zip(unique, torch.from_numpy(vectors.toarray()).float()))
        else:
            table = embeddings(sentences, a.encoder, a.device)
        for g, path, key in pending:
            g.text = F.normalize(torch.stack([table[s] for s in g.sentences]).float())
            torch.save({"embeddings": g.text, "key": key, "encoder": a.encoder}, path)
    source = graphs[0].raw.log1p()
    mean = source.mean(0)
    std = source.std(0, unbiased=False)
    std = torch.where(std < 1e-5, 1.0, std)
    for g in graphs:
        if g.text.ndim != 2 or len(g.text) != len(g.raw) or not g.text.isfinite().all():
            raise ValueError("Invalid text cache")
        g.x = ((g.raw.log1p() - mean) / std).to(a.device)
        g.text, g.edges, g.y = [t.to(a.device) for t in (g.text, g.edges, g.y)]
        if a.no_text:
            g.text = torch.zeros_like(g.text)
        print(
            g.month,
            len(g.y),
            "nodes",
            g.edges.size(1),
            "arcs",
            tuple(g.text.shape),
            "text",
        )
    return graphs, mean, std
