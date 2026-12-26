import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch_geometric.data import Batch

from fin.data import load
from fin.model import FinGraphLoRA, Graph, diffusion, reconstruct, transition
from fin.train import mature, metrics


class Pipeline(unittest.TestCase):
    def setUp(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)
            (p / "concepts.csv").write_text("id,definition,published_at\n1,burst,0\n")
            (p / "events.csv").write_text(
                "id,window,t,at,u,v,amount,text,text_at,verified_at,concepts,fraud,label_at\n"
                "0,A,1,1,x,y,2,future,2,3,1,0,4\n"
                "1,A,2,2,y,x,3,,,,,,\n"
                "2,A,4,4,x,z,1,,,,,,\n"
                "3,A,3,5,y,x,9,,,,,,\n"
                "4,B,6,6,y,x,1,,,,,,\n"
                "5,C,7,7,y,x,1,,,,,,\n"
            )
            _, self.a, self.b, _ = load(p)

    def test_causal_multigraph(self):
        self.assertEqual([e.graph.num_edges for e in self.a], [2, 4, 6, 6])
        self.assertEqual(self.a[-1].graph.num_nodes, 2)
        self.assertEqual(self.b[0].graph.num_edges, 2)
        self.assertFalse(self.a[0].text)
        self.assertFalse(mature(self.a[0], 4))
        self.assertTrue(mature(self.a[0], 5))
        self.assertFalse(mature(self.a[1], 100))

    def test_symmetry_and_init(self):
        g = Batch.from_data_list([e.graph for e in self.a])
        model = Graph(8)
        self.assertEqual(
            sum(p.numel() for l in model.layers for p in l.adapter.parameters()), 6144
        )
        for l in model.layers:
            self.assertEqual(l.adapter(torch.randn(4, 256)).abs().sum(), 0)
        y = model(g)
        g.endpoints_index = g.endpoints_index.flip(0)
        torch.testing.assert_close(y, model(g))

    def test_diffusion(self):
        x = torch.randn(7, 12)
        p = transition(x)
        torch.testing.assert_close(p.sum(1), torch.ones(7))
        self.assertTrue(((p @ p).diag() > 0).all())
        self.assertAlmostEqual(diffusion(x, x, True).item(), 0)
        y = torch.randn(7, 5, requires_grad=True)
        diffusion(x, y).backward()
        self.assertTrue(torch.isfinite(y.grad).all())

    def test_transfer(self):
        w = torch.eye(3)
        p = torch.eye(3, 64)
        q = torch.tensor([[1.0, 1.0, 0.0]])
        torch.testing.assert_close(reconstruct(q, w, p, 2)[0], (p[:1] + p[1:2]) / 2)
        net = FinGraphLoRA(3, 8)
        _, extra = net.classify(
            torch.rand(3, 128),
            p,
            [(0, q[0], None), (1, -q[0], None)],
            ["a", "b", "c"],
            w,
            p,
            0.5,
            "full",
        )
        self.assertEqual(extra[:, 2].tolist(), [0.0, 1.0, 1.0])
        self.assertIsNone(metrics([], [], 0.5, 10)["AP"])


if __name__ == "__main__":
    unittest.main()
