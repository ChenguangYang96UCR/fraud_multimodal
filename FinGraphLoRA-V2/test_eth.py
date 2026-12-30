import tempfile
import unittest
from pathlib import Path

import torch

from fin.eth import main, parser
from fin.eth_data import Window, build, read
from fin.eth_model import EdgeModel


def fixture(n=51):
    i = torch.arange(n)
    return {
        "edge_index": torch.stack([i % 5, (i + 1) % 5]),
        "amount": i.float(),
        "edge_time": i,
        "edge_y": (i % 4 == 0).long(),
        "label_at": torch.where(i % 7 == 0, 2000000000, 1),
    }


class EthTests(unittest.TestCase):
    def test_csv_and_snapshot(self):
        from fin.eth_csv import convert

        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "input.csv"
            out = Path(tmp) / "2018_nov_continual_graph.pt"
            raw.write_text(
                "src,dst,amt,ts,y,at\na,b,3,1541030403,0,1541030404\na,b,1,1541030399,0,1541030400\na,b,2,1541030400,1,1541030401\n"
            )
            convert(
                [
                    str(raw),
                    "--out",
                    str(out),
                    "--sender",
                    "src",
                    "--recipient",
                    "dst",
                    "--amount",
                    "amt",
                    "--time",
                    "ts",
                    "--label",
                    "y",
                    "--available",
                    "at",
                ]
            )
            a = parser().parse_args(["--available", "label_at"])
            w = Window(read(out), a, "2018-11")
            self.assertEqual(w.order.tolist(), [2, 0])
            self.assertEqual(w.y.tolist(), [1, 0])
            self.assertEqual(w.available.tolist(), [1541030401, 1541030404])
            self.assertEqual(w.parents[1, 0], 0)

    def test_schema(self):
        d = fixture()
        d["y"] = d.pop("edge_y")
        with self.assertRaisesRegex(ValueError, "edge labels"):
            build(d, parser().parse_args([]))

    def test_prefix_and_halo(self):
        a = parser().parse_args(["--batch", "8", "--device", "cpu"])
        w = Window(fixture(), a)
        x, e, *_ = build(fixture(), a)
        self.assertTrue((e[0] < e[1]).all())
        self.assertTrue(torch.equal(x[:17], build(fixture(17), a)[0]))
        model = EdgeModel(10, 4, torch.eye(6)).eval()
        with torch.no_grad():
            full = model(x, e, len(x), w.types)[0]
            chunks = torch.cat(
                [model(b, l, len(t), t)[0] for _, b, l, t in w.batches()]
            )
            torch.testing.assert_close(full, chunks)

    def test_walk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ["dec", "oct", "nov"]:
                torch.save(fixture(), root / f"2018_{name}_continual_graph.pt")
            args = [
                "--data",
                tmp,
                "--batch",
                "16",
                "--pretrain",
                "1",
                "--epochs",
                "1",
                "--device",
                "cpu",
                "--relative-time",
                "--available",
                "label_at",
            ]
            r = main(args + ["--out", str(root / "roll")])
            s = main(args + ["--out", str(root / "fixed"), "--freeze"])
            self.assertEqual(
                (root / "roll/2018-11.csv").read_bytes(),
                (root / "fixed/2018-11.csv").read_bytes(),
            )
            self.assertEqual(s["evaluation"]["2018-12"]["trained_through"], "2018-10")
            self.assertEqual(r["evaluation"]["2018-12"]["trained_through"], "2018-11")
            self.assertEqual(r["training"]["2018-11"]["mature"], 43)
            self.assertTrue(min(r["training"]["2018-11"]["adapter_delta"]) > 0)
            one, two = [
                read(root / name / "latest.pt")["model"] for name in ["roll", "fixed"]
            ]
            for key in one:
                if key.startswith("net.gnn."):
                    self.assertTrue(torch.equal(one[key], two[key]))


if __name__ == "__main__":
    unittest.main()
