"""Split, label isolation and seed aggregation checks for V2."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from fin.v2 import main, report, split
from fin.v2_models import classification


def snapshot(n):
    j = torch.arange(n)
    x = torch.stack([j % 4, j % 8, j % 3, j % 2], 1).float()
    return Data(x=x, edge_index=torch.stack([j[1:], j[:-1]]), y=(j % 4 == 0).long())


class V2Test(unittest.TestCase):
    def test_split(self):
        for n in (261, 253, 122):
            s = split(n, 42)
            ids = np.random.RandomState(42).permutation(n)
            self.assertEqual(s["train"], ids[: int(0.1 * n)].tolist())
            self.assertEqual(s["val"], ids[int(0.1 * n) : int(0.2 * n)].tolist())
            self.assertEqual(s["test"], ids[int(0.2 * n) :].tolist())
        self.assertNotEqual(split(261, 123), split(261, 42))
        self.assertEqual(report([0, 0, 0], [0.2, 0.3, 0.1], 20)["accuracy"], 1.0)
        self.assertIsNone(report([0, 0, 0], [0.2, 0.3, 0.1], 20)["ROC_AUC"])
        for kind in ("ce", "weighted_bce", "focal"):
            self.assertTrue(
                classification(
                    torch.zeros(3), torch.tensor([0, -1, 0]), kind
                ).isfinite()
            )

    def test_seeds_and_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(3):
                torch.save(snapshot(40 + i), root / f"2018_0{i + 1}.pt")
            args = [
                "--data",
                tmp,
                "--encoder",
                "hash",
                "--device",
                "cpu",
                "--pretrain",
                "2",
                "--epochs",
                "4",
                "--seeds",
                "42",
                "123",
                "--cache",
                str(root / "cache"),
            ]
            first = main(args + ["--out", str(root / "a")])
            self.assertEqual(len(first), 16)
            self.assertTrue(
                all(r["accuracy"] <= r["oracle_test_accuracy"] for r in first)
            )
            with (root / "a/summary.csv").open() as f:
                means = list(csv.DictReader(f))
            self.assertTrue(
                any(
                    r["month"] == "ALL"
                    and r["metric"] == "accuracy"
                    and r["seeds"] == "2"
                    and r["std"]
                    for r in means
                )
            )
            graph = snapshot(41)
            ids = split(41, 42)
            graph.y[ids["test"]] = 1 - graph.y[ids["test"]]
            torch.save(graph, root / "2018_02.pt")
            second = main(args + ["--out", str(root / "b"), "--seeds", "42"])
            for x, y in zip(first, second):
                self.assertEqual(x["best_epoch"], y["best_epoch"])
                path = Path("seed_42") / x["protocol"] / x["model"] / x["month"]

                def scores(name, path=path):
                    with (root / name / path / "predictions.csv").open() as f:
                        return [
                            (int(r["node_id"]), r["score"]) for r in csv.DictReader(f)
                        ]

                self.assertEqual(scores("a"), scores("b"))
                if x["month"] == "2018-02":
                    self.assertEqual([i for i, _ in scores("a")], ids["test"])
            self.assertEqual(
                json.loads((root / "a/seed_42/splits.json").read_text())["2018-02"], ids
            )


if __name__ == "__main__":
    unittest.main()
