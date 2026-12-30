"""Regression tests for label visibility, transfer and memory."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch_geometric.data import Data

from fin.node import main
from fin.node_data import describe
from fin.node_model import TemporalFinGraphLoRA


class NodeTests(unittest.TestCase):
    def test_gate_memory(self):
        m = TemporalFinGraphLoRA(384, 8)
        self.assertGreater(m.strength(torch.ones(3)), m.strength(torch.zeros(3)))
        m.remember(torch.eye(64)[:2], torch.tensor([0, 1]), 0.8)
        m.remember(torch.eye(64)[2:4], torch.tensor([0, -1]), 0.8)
        self.assertTrue(torch.equal(m.memory[1], torch.eye(64)[1]))
        self.assertGreater(m.memory[0, 2], 0)
        self.assertIn("9 transactions", describe([0, 24.488, 0, 9]))

    def test_thirteen_months(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, n in enumerate(
                [242, 261, 236, 261, 303, 281, 259, 182, 122, 246, 253, 269, 214]
            ):
                j = torch.arange(n)
                x = torch.stack([j % 7 + i, j % 11, j % 5, j % 3], 1).float()
                edge = torch.stack([j[:-1], j[1:]])
                g = Data(x=x, edge_index=edge, y=(j % 4 == 0).long())
                torch.save(
                    g, root / f"{2018 + i // 12}_{1 + i % 12:02d}_continual_graph.pt"
                )
                if i == 1:
                    second = g
            base = [
                "--data",
                tmp,
                "--pretrain",
                "2",
                "--epochs",
                "3",
                "--encoder",
                "hash",
                "--shots",
                "3",
                "--device",
                "cpu",
            ]
            out = root / "full"
            results = main(base + ["--out", str(out)])
            self.assertEqual(len(results["rolling"]), 12)
            self.assertEqual(results["rolling"][0], results["frozen"][0])
            self.assertEqual(results["rolling"][-1]["trained_through"], "2018-12")
            self.assertEqual(results["frozen"][-1]["trained_through"], "2018-01")
            folder = out / "rolling"
            report = json.loads((folder / "metrics.json").read_text())["training"]
            self.assertNotIn("2019-01", report)
            self.assertEqual(len(report["2018-02"]["selected"]), 6)
            self.assertGreater(min(report["2018-02"]["delta_norms"]), 0)
            self.assertGreater(report["2018-02"]["losses"][-1]["preserve"], 0)
            self.assertGreater(report["2018-02"]["losses"][-1]["proto"], 0)
            src, tgt = [
                torch.load(folder / f"model_2018-{m}.pt", weights_only=True)["state"]
                for m in ("01", "12")
            ]
            for k in src:
                if k.startswith("net.gnn."):
                    self.assertTrue(torch.equal(src[k], tgt[k]))
            self.assertFalse(torch.equal(src["gate_weight"], tgt["gate_weight"]))
            second.y = 1 - second.y
            torch.save(second, root / "2018_02_continual_graph.pt")
            main(
                base
                + ["--out", str(root / "flip"), "--mode", "rolling", "--end", "2018-02"]
            )

            def scores(path):
                return [r.split(",")[1] for r in path.read_text().splitlines()[1:]]

            self.assertEqual(
                scores(folder / "2018-02.csv"),
                scores(root / "flip/rolling/2018-02.csv"),
            )


if __name__ == "__main__":
    unittest.main()
