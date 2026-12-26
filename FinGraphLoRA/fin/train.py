"""Chronological A -> B -> C pipeline."""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from torch import nn
from torch_geometric.data import Batch

from .data import demo, embeddings, load
from .model import FinGraphLoRA, reconstruct, sim, structure


def mature(e, cut):
    return e.y >= 0 and e.label_at < cut


def metrics(y, s, threshold, k):
    y, s = np.array(y), np.array(s)
    pred = s >= threshold
    tp = int(y[pred].sum())
    both = len(set(y)) == 2
    fpr, tpr, _ = roc_curve(y, s) if both else (None, None, None)
    return {
        "n": len(y),
        "recall_at_fpr_01": float(tpr[fpr <= 0.01].max()) if both else None,
        "positives": int(y.sum()),
        "AP": float(average_precision_score(y, s)) if both else None,
        "ROC_AUC": float(roc_auc_score(y, s)) if both else None,
        "recall": tp / int(y.sum()) if y.sum() else None,
        "fpr": float((1 - y[pred]).sum() / (1 - y).sum()) if (1 - y).sum() else None,
        "precision_at_k": float(y[np.argsort(-s)[:k]].mean()) if len(y) else None,
        "F1": 2 * tp / max(1, int(pred.sum() + y.sum())) if len(y) else None,
    }


class Run:
    def __init__(self, args):
        self.a = args
        self.d = args.device
        self.defs, self.A, self.B, self.C = load(args.data)
        self.text = embeddings(
            [e.text for e in self.A + self.B + self.C]
            + [c for c, _ in self.defs.values()],
            args.encoder,
            self.d,
        )
        self.dim = len(next(iter(self.text.values())))
        self.net = FinGraphLoRA(self.dim, args.rank).to(self.d)
        self.log = []

    def vectors(self, strings):
        if not strings:
            return torch.empty((0, self.dim), device=self.d)
        return torch.stack([self.text[s] for s in strings]).to(self.d)

    def batches(self, events, shuffle=False):
        events = list(events)
        if shuffle:
            random.shuffle(events)
        for i in range(0, len(events), self.a.batch):
            yield events[i : i + self.a.batch]

    def graph(self, events):
        return self.net.graph(
            Batch.from_data_list([e.graph for e in events]).to(self.d)
        )

    def support(self, events, cut, exclude=(), sample=False):
        groups = {}
        for e in events:
            if e.id in exclude or e.verified >= cut:
                continue
            for k in sorted(e.tags):
                if self.defs[k][1] < cut:
                    groups.setdefault(k, []).append(e)
        if not groups:
            raise ValueError("No verified support outside queries at this cutoff")
        keys = sorted(groups)
        pool = {}
        for group in groups.values():
            for e in random.sample(group, min(len(group), 4)) if sample else group:
                pool[e.id] = e
        rows = list(pool.values())
        mu = torch.cat([self.net.encode(self.graph(b))[1] for b in self.batches(rows)])
        mask = self.members(rows, keys, cut).float().T
        p = mask @ mu / mask.sum(1, keepdim=True)
        w = self.net.t(self.vectors([self.defs[k][0] for k in keys]))
        return keys, w, p

    def members(self, events, keys, cut):
        return torch.tensor(
            [[e.verified < cut and k in e.tags for k in keys] for e in events],
            dtype=torch.bool,
            device=self.d,
        )

    def predict(self, b, z, mu, bank, train=False):
        keys, w, p = bank
        # Only online text, never event memberships or outcomes, selects a concept.
        requests = []
        names = {name: k for k, (name, _) in self.defs.items()}
        for i, e in enumerate(b):
            if train and random.random() < 0.12:
                continue
            if self.a.alerts:
                requests.extend(
                    (i, name, k) for k, (name, pub) in self.defs.items() if pub <= e.at
                )
            elif e.text:
                requests.append((i, e.text, names.get(e.text)))
        queries = self.net.t(self.vectors([s for _, s, _ in requests]))
        desc = [(i, q, k) for (i, _, k), q in zip(requests, queries)]
        return self.net.classify(
            z, mu, desc, keys, w, p, self.a.sim_threshold, self.a.mode
        )

    def fit(self, phase, events, cut, pool=None):
        net = self.net
        net.requires_grad_(False)
        pre = phase == "pretrain"
        if pre:
            net.graph.requires_grad_(True)
            for layer in net.graph.layers:
                layer.adapter.requires_grad_(False)
            head = nn.Linear(256, 1).to(self.d)
        elif phase == "align":
            net.g.requires_grad_(True)
            net.t.requires_grad_(True)
        elif phase == "joint":
            net.requires_grad_(True)
            net.graph.requires_grad_(False)
        else:
            for layer in net.graph.layers:
                layer.adapter.requires_grad_(True)
        params = [v for v in net.parameters() if v.requires_grad]
        if pre:
            params += list(head.parameters())
        adapt = phase == "adapt"
        opt = torch.optim.Adam(params, lr=self.a.adapt_lr if adapt else 0.001)
        labels = [e.y for e in events if mature(e, cut)]
        if phase in ("pretrain", "joint") and len(set(labels)) < 2:
            raise ValueError(f"{phase} needs mature labels from both classes")
        if adapt and not labels:
            return False
        weight = torch.tensor(
            labels.count(0) / max(1, labels.count(1)) if len(set(labels)) == 2 else 1.0,
            device=self.d,
        )
        net.train(not adapt)
        teacher = {}
        if adapt:
            with torch.no_grad():
                for b in self.batches(events):
                    teacher.update(zip([e.id for e in b], self.graph(b).cpu()))
        for epoch in range(self.a.epochs):
            values = []
            for b in self.batches(events, True):
                idx = [i for i, e in enumerate(b) if mature(e, cut)]
                if pre and not idx:
                    continue
                h = self.graph(b)
                if pre:
                    logits = head(h).flatten()
                    loss = h.new_zeros(())
                else:
                    z, mu, std = net.encode(h)
                    paired = [i for i, e in enumerate(b) if e.text and e.verified < cut]
                    texts = [b[i].text for i in paired]
                    t = self.vectors(texts)
                    frozen = (
                        torch.stack([teacher[e.id] for e in b]).to(self.d)
                        if adapt
                        else h
                    )
                    loss = self.a.ls * structure(frozen, z, t, net.t(t), paired, texts)
                    if phase != "align":
                        bank = self.support(pool, cut, {e.id for e in b}, sample=True)
                        keys, w, p = bank
                        target = self.members(b, keys, cut)
                        loss = loss + self.a.lm * net.mask_loss(
                            z, mu, std, p, w, target, self.a.mode != "no-rel"
                        )
                        logits, _ = self.predict(b, z, mu, bank, True)
                if phase != "align" and idx:
                    y = torch.tensor(
                        [b[i].y for i in idx], device=self.d, dtype=torch.float32
                    )
                    loss = loss + F.binary_cross_entropy_with_logits(
                        logits[idx], y, pos_weight=weight
                    )
                if not loss.requires_grad:
                    continue
                if not torch.isfinite(loss):
                    raise FloatingPointError(phase)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
                values.append(loss.item())
            if not values:
                raise ValueError(f"No usable batch for {phase}")
            entry = {
                "stage": phase,
                "epoch": epoch + 1,
                "loss": float(np.mean(values)),
                "params": sum(x.numel() for x in params),
                "mature": len(labels),
            }
            self.log.append(entry)
            print(entry, flush=True)
        net.eval()
        return True

    @torch.no_grad()
    def score(self, events, bank, name):
        self.net.eval()
        out = []
        for b in self.batches(events):
            z, mu, _ = self.net.encode(self.graph(b))
            logits, extra = self.predict(b, z, mu, bank)
            out.extend(zip(logits.sigmoid().tolist(), extra.tolist()))
        if name:
            with (self.a.out / f"{name}.csv").open("w") as f:
                wr = csv.writer(f)
                wr.writerow(
                    ["event_id", "at", "score", "max_match", "top3_mean", "missing"]
                )
                wr.writerows(
                    [e.id, e.at, s, *extra] for e, (s, extra) in zip(events, out)
                )
        return np.array([s for s, _ in out])

    @torch.no_grad()
    def evaluate(self, events, scores, bank):
        keys, w, p = bank
        valid = [i for i, e in enumerate(events) if mature(e, self.a.audit_cut)]

        def report(ids):
            return metrics(
                [events[i].y for i in ids], scores[ids], self.threshold, self.a.k
            )

        novel = [
            i
            for i in valid
            if events[i].verified < self.a.audit_cut and events[i].tags - set(keys)
        ]
        result = {
            "overall": report(valid),
            "unseen": report(novel),
            "prototype_cosine": {},
        }
        pairs = [e for e in events if e.text and e.verified < self.a.audit_cut][:1024]
        if len(pairs) > 1:
            g = torch.cat([self.net.g(self.graph(b)) for b in self.batches(pairs)])
            t = self.net.t(self.vectors([e.text for e in pairs]))
            labels = [e.text for e in pairs]
            nearest = sim(g, t).argmax(1).tolist()
            g0, t0 = g - g.mean(0), t - t.mean(0)
            cka = (g0.T @ t0).square().sum() / (
                (g0.T @ g0).norm() * (t0.T @ t0).norm()
            ).clamp_min(1e-12)

            def neighbors(x):
                return (
                    sim(x, x)
                    .fill_diagonal_(-torch.inf)
                    .topk(min(10, len(x) - 1))
                    .indices
                )

            overlap = (
                (neighbors(g)[:, :, None] == neighbors(t)[:, None, :])
                .any(2)
                .float()
                .mean()
            )
            result["alignment"] = {
                "n": len(pairs),
                "linear_cka": cka.item(),
                "neighbor_overlap": overlap.item(),
                "graph_to_text_r1": sum(
                    labels[i] == labels[j] for i, j in enumerate(nearest)
                )
                / len(pairs),
            }
        fraud = [events[i].at for i in novel if events[i].y]
        hits = [
            events[i].at for i in novel if events[i].y and scores[i] >= self.threshold
        ]
        result["first_unseen_fraud_delay"] = hits[0] - fraud[0] if hits else None
        # Evaluation only: independent future positives estimate the prototype.
        for k, (definition, when) in self.defs.items():
            if k in keys:
                continue
            rows = [
                e
                for e in events
                if e.at >= when and e.verified < self.a.audit_cut and k in e.tags
            ]
            if not rows:
                continue
            q = self.net.t(self.vectors([definition]))
            estimate, _ = reconstruct(q, w, p, 1 if self.a.mode == "nearest" else 3)
            true = torch.cat(
                [self.net.encode(self.graph(b))[1] for b in self.batches(rows)]
            ).mean(0, keepdim=True)
            result["prototype_cosine"][k] = sim(estimate, true).item()
        return result

    def save(self, name, bank):
        torch.save(
            {
                "stage": name,
                "state": self.net.state_dict(),
                "bank": bank,
                "threshold": self.threshold,
                "text_dim": self.dim,
                "rank": self.a.rank,
                "encoder": self.a.encoder,
                "mode": self.a.mode,
                "sim_threshold": self.a.sim_threshold,
                "alerts": self.a.alerts,
            },
            self.a.out / f"{name}.pt",
        )

    def run(self):
        A, B, C = self.A, self.B, self.C
        i, j = len(A) // 2, 4 * len(A) // 5
        if i == 0 or j <= i or A[i].at == A[i - 1].at or A[j].at == A[j - 1].at:
            raise ValueError("A split must have distinct chronological boundaries")
        train = [e for e in A[:j] if not self.a.holdout.intersection(e.tags)]
        early = [e for e in train if e.at < A[i].at]
        middle = [e for e in train if e.at >= A[i].at]
        self.fit("pretrain", early, A[i].at)
        self.fit("align", middle, A[j].at)
        self.fit("joint", middle, A[j].at, train)
        with torch.no_grad():
            bank = self.support(train, A[j].at)
        val = [
            e
            for e in A[j:]
            if mature(e, B[0].at) and not self.a.holdout.intersection(e.tags)
        ]
        if len({e.y for e in val}) != 2:
            raise ValueError("A validation needs both mature classes")
        pr, re, ts = precision_recall_curve(
            [e.y for e in val], self.score(val, bank, None)
        )
        self.threshold = float(ts[np.argmax((2 * pr * re / (pr + re + 1e-12))[:-1])])
        self.save("A", bank)
        ref = self.score(val, bank, None)
        results = {"threshold": self.threshold, "bank_A": bank[0]}
        scores = self.score(B, bank, "B")
        results["B"] = self.evaluate(B, scores, bank)
        if self.a.freeze:
            updated = False
        else:
            updated = self.fit("adapt", B, C[0].at, train + B)
        if updated:
            with torch.no_grad():
                bank = self.support(train + B, C[0].at)
        self.save("AB", bank)
        yval = [e.y for e in val]
        results["retention_A"] = {
            "before_AP": float(average_precision_score(yval, ref)),
            "after_AP": float(
                average_precision_score(yval, self.score(val, bank, None))
            ),
        }
        results.update(adapted=updated, bank_AB=bank[0])
        scores = self.score(C, bank, "C")
        results["C"] = self.evaluate(C, scores, bank)
        results["training"] = self.log
        results["config"] = {
            k: sorted(v) if isinstance(v, set) else str(v)
            for k, v in vars(self.a).items()
        }
        (self.a.out / "metrics.json").write_text(
            json.dumps(results, indent=2, allow_nan=False)
        )
        print(results["B"], results["C"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/demo"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--demo", action="store_true")
    p.add_argument(
        "--alerts",
        action="store_true",
        help="Use published definition list instead of per-event text",
    )
    p.add_argument("--replay", type=Path, help="Replay saved A or AB checkpoint")
    p.add_argument("--window", choices=["B", "C"], default="B")
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--holdout", default="")
    p.add_argument("--encoder", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--mode", choices=["full", "graph", "nearest", "no-rel"], default="full"
    )
    for k, v in {
        "seed": 42,
        "epochs": 3,
        "batch": 64,
        "rank": 8,
        "k": 20,
        "sim_threshold": 0.5,
        "audit_cut": 10**18,
        "adapt_lr": 0.0001,
        "ls": 1.0,
        "lm": 1.0,
    }.items():
        p.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    a = p.parse_args()
    if min(a.batch, a.epochs, a.k, a.rank) < 1 or a.rank >= 128 or a.batch < 3:
        p.error("Use batch >= 3, 1 <= rank < 128 and positive epochs and k")
    a.holdout = set(filter(None, a.holdout.split(",")))
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    if a.demo:
        demo(a.data, a.seed)
    a.out.mkdir(parents=True, exist_ok=False)
    if a.replay:
        saved = torch.load(a.replay, map_location=a.device, weights_only=True)
        if saved["stage"] == "AB" and a.window == "B":
            p.error("Post-B weights cannot score B")
        for key in ("rank", "encoder", "mode", "sim_threshold", "alerts"):
            setattr(a, key, saved[key])
        run = Run(a)
        run.net.load_state_dict(saved["state"])
        run.threshold = saved["threshold"]
        events = getattr(run, a.window)
        scores = run.score(events, saved["bank"], a.window)
        results = run.evaluate(events, scores, saved["bank"])
        (a.out / "metrics.json").write_text(json.dumps(results, indent=2))
    else:
        Run(a).run()


if __name__ == "__main__":
    main()
