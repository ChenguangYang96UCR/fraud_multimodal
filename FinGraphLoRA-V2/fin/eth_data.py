"""Monthly ETH transaction input. No account labels are converted to edge labels."""

import calendar
import re

import numpy as np
import torch


def months(root):
    found = {}
    for path in root.glob("*.pt"):
        m = re.fullmatch(r"(\d{4})_([A-Za-z]{3}|\d{2})(?:_continual_graph)?", path.stem)
        if not m:
            continue
        token = m[2].lower()
        mm = (
            int(token)
            if token.isdigit()
            else [calendar.month_abbr[i].lower() for i in range(13)].index(token)
        )
        if not 1 <= mm <= 12:
            raise ValueError(path)
        key = f"{m[1]}-{mm:02d}"
        if key in found:
            raise ValueError(f"Duplicate month {key}")
        found[key] = path
    if not found:
        raise ValueError(
            f"No YYYY_mon[_continual_graph].pt files under {root.resolve()}"
        )
    return sorted(found.items())


def read(path, trust=False):
    try:
        obj = torch.load(path, map_location="cpu", weights_only=not trust)
    except Exception as exc:
        raise ValueError(
            f"Could not read {path}. For trusted PyG objects only, try --trusted-pt. {exc}"
        ) from exc
    if hasattr(obj, "to_dict"):
        obj = obj.to_dict()
    if not isinstance(obj, dict):
        raise TypeError("Expected PyG Data or a tensor dictionary")
    return obj


def inspect(path, trust):
    d = read(path, trust)
    print(
        path.name,
        {
            k: (list(v.shape), str(v.dtype))
            if hasattr(v, "shape")
            else type(v).__name__
            for k, v in d.items()
        },
    )
    for k in ("edge_y", "edge_label", "edge_labels", "y"):
        if k in d and isinstance(d[k], torch.Tensor):
            x = d[k].flatten()
            print(k, {j: int((x == j).sum()) for j in (-1, 0, 1)})


def as_tensor(d, key):
    if key not in d:
        raise ValueError(
            f"Missing {key}. Run --inspect and specify the correct edge fields."
        )
    return torch.as_tensor(d[key]).cpu()


def vector(d, key, n):
    x = as_tensor(d, key)
    if tuple(x.shape) not in [(n,), (n, 1)]:
        raise ValueError(
            f"{key} must contain one value per edge ({n}), got {tuple(x.shape)}"
        )
    return x.reshape(-1)


def build(d, a, month=None):
    edges = as_tensor(d, "edge_index")
    if (
        edges.ndim != 2
        or edges.shape[0] != 2
        or not edges.numel()
        or edges.is_floating_point()
        or edges.min() < 0
    ):
        raise ValueError("Expected integer edge_index [2,E]")
    n = edges.size(1)
    label = a.label or next(
        (k for k in ("edge_y", "edge_label", "edge_labels", "edge_fraud") if k in d),
        None,
    )
    if not label:
        raise ValueError(
            "No explicit edge labels. Never infer transaction fraud from node y. Use --label y only if verified edge-aligned or regenerate from transaction rows."
        )
    if (
        "edge_label_index" in d
        and label == "edge_label"
        and not torch.equal(edges, as_tensor(d, "edge_label_index"))
    ):
        raise ValueError(
            "edge_label_index differs from edge_index. Join by transaction ID before training."
        )
    y = vector(d, label, n)
    if not ((y == 0) | (y == 1) | (y == -1)).all():
        raise ValueError("Expected 0/1 fraud labels or -1 for unknown")
    time = a.time or next(
        (
            k
            for k in (
                "edge_time",
                "edge_timestamp",
                "timestamps",
                "timestamp",
                "t",
                "time",
            )
            if k in d
        ),
        None,
    )
    if time:
        t = vector(d, time, n)
        if not torch.isfinite(t).all():
            raise ValueError("Invalid time")
        order = t.argsort(stable=True)
        ts = t[order].double().numpy()
    elif a.ordered:
        order = torch.arange(n)
        ts = np.arange(n, dtype=float)
    else:
        raise ValueError(
            "Provide --time FIELD or --ordered only if edge order is chronological"
        )
    original_n = n
    if month and time and not a.relative_time:
        year, mm = map(int, month.split("-"))
        start = calendar.timegm((year, mm, 1, 0, 0, 0))
        stop = start + calendar.monthrange(year, mm)[1] * 86400
        keep = (ts >= start) & (ts < stop)
        if not keep.any():
            raise ValueError(
                f"No Unix-second timestamps within {month}. Convert timestamps or use --relative-time for disjoint files."
            )
        order = order[keep]
        ts = ts[keep]
    if a.amount_col is not None:
        amount = as_tensor(d, "edge_attr")
        if amount.ndim != 2 or amount.size(0) != n:
            raise ValueError("Expected edge_attr [E,D]")
        amount = amount[:, a.amount_col]
    elif a.unit_amount:
        amount = torch.ones(n)
    else:
        amount = vector(d, a.amount, n)
    amount = amount[order].double()
    n = len(order)
    if not torch.isfinite(amount).all() or amount.min() < 0:
        raise ValueError("Amount must be finite and nonnegative")
    # Each transaction is a node in a directed temporal line graph. The last
    # outgoing, incoming and same-pair events provide bounded historical context.
    u, v = edges[:, order].long().numpy()
    links = []
    features = [amount.log1p().numpy(), (u == v).astype(float)]

    def history(keys):
        ids = np.arange(n)
        perm = np.lexsort((ids, *keys))
        start = np.ones(n, dtype=bool)
        start[1:] = np.logical_or.reduce([k[perm[1:]] != k[perm[:-1]] for k in keys])
        prev = np.full(n, -1, dtype=np.int64)
        prev[perm[1:][~start[1:]]] = perm[:-1][~start[1:]]
        count = np.empty(n, dtype=np.int64)
        count[perm] = ids - np.maximum.accumulate(ids * start)
        valid = prev >= 0
        links.append(np.stack((prev[valid], ids[valid])))
        features.extend([np.log1p(count), np.log1p(np.where(valid, ts - ts[prev], 0))])

    history([u])
    history([v])
    history([u, v])
    # Connect the most recent receipt by the current sender, including flow chains.
    ids = np.arange(n)
    perm = np.lexsort((np.r_[2 * ids + 1, 2 * ids], np.r_[v, u]))
    receipts = np.maximum.accumulate(np.where(perm < n, np.arange(2 * n), -1))
    query = np.flatnonzero(perm >= n)
    prior = np.where(receipts[query] >= 0, perm[receipts[query]], 0)
    dest = perm[query] - n
    ok = (receipts[query] >= 0) & (v[prior] == u[dest])
    links.append(np.stack([prior[ok], dest[ok]]))
    features.extend(
        [
            ok[np.argsort(dest)],
            np.log1p(np.where(ok, ts[dest] - ts[prior], 0))[np.argsort(dest)],
        ]
    )
    src, dst = np.concatenate(links, axis=1)
    codes = np.unique(dst * n + src)
    adj = torch.from_numpy(np.stack([codes % n, codes // n]))
    x = torch.from_numpy(np.stack(features, axis=1)).float()
    if a.price:
        price = as_tensor(d, "price").float()
        if price.ndim != 2 or price.size(0) <= edges.max():
            raise ValueError("Expected causal per-account price [N,P]")
        x = torch.cat([x, price[u], price[v]], 1)
    if not x.isfinite().all():
        raise ValueError("Nonfinite ETH features")
    available = vector(d, a.available, original_n)[order] if a.available else None
    return x, adj, y[order].long(), order, available


class Window:
    def __init__(self, d, a, month=None):
        self.x, edges, self.y, self.order, self.available = build(d, a, month)
        self.batch = a.batch
        self.device = a.device
        self.types = torch.zeros(len(self.x), dtype=torch.long)
        for tag, col in enumerate([2, 4, 8, 6, 1], 1):
            self.types[self.x[:, col] > 0] = tag
        # Store at most four distinct predecessors per row.
        src, dst = edges.numpy()
        self.parents = np.full((len(self.x), 4), -1, dtype=np.int64)
        offset = np.searchsorted(dst, dst)
        self.parents[dst, np.arange(len(dst)) - offset] = src

    def batches(self):
        for start in range(0, len(self.x), self.batch):
            stop = min(start + self.batch, len(self.x))
            ids = np.arange(start, stop)
            first = self.parents[ids]
            one = np.unique(first[first >= 0])
            second = self.parents[one]
            both = np.union1d(one, second[second >= 0])
            history = both[both < start]
            rows = np.r_[ids, history]
            parents = self.parents[rows]
            dst, slot = np.where(parents >= 0)
            src = parents[dst, slot]
            # The outermost neighbors need no incoming messages for two layers.
            use = np.isin(src, rows)
            src, dst = src[use], dst[use]
            src = np.where(
                src >= start, src - start, len(ids) + np.searchsorted(history, src)
            )
            edges = torch.from_numpy(np.stack([src, dst])).to(self.device)
            yield (
                slice(start, stop),
                self.x[rows].to(self.device),
                edges,
                self.types[start:stop].to(self.device),
            )
