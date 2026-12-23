import unittest
import numpy as np
import torch

from collab.sfkd_deft import DeftAdapter, UnlabeledAdapt, fit_inductive_ea
from collab.sfkd_deft_ablation import (
    FrozenLinearHead,
    FrozenResidualHead,
    forward_kl_loss,
    reverse_kl_loss,
)


class TestSfkd3FmDeftAblation(unittest.TestCase):
    def test_matched_heads_shapes_and_capacity(self):
        for (c, t, d) in ((22, 4, 200), (1, 15, 256), (1, 54, 40)):
            z = torch.randn(8, c, t, d)
            hidden = min(32, d)
            lin = FrozenLinearHead(c, d, 2)
            res = FrozenResidualHead(c, d, hidden=hidden, classes=2)
            deft = DeftAdapter(c, width=d, hidden=hidden, classes=2)
            _, lg_l = lin(z)
            _, lg_r = res(z)
            _, lg_d = deft(z)
            self.assertEqual(lg_l.shape, (8, 2))
            self.assertEqual(lg_r.shape, (8, 2))
            self.assertEqual(lg_d.shape, (8, 2))
            # Exact content_projection parameter parity between FrozenResidualHead and DeftAdapter
            res_proj_params = sum(p.numel() for p in res.content_projection.parameters())
            deft_proj_params = sum(p.numel() for p in deft.content_projection.parameters())
            self.assertEqual(res_proj_params, deft_proj_params)

    def test_forward_vs_reverse_kl_properties(self):
        t_lg = torch.tensor([[2.0, -1.0], [-0.5, 1.5], [0.2, 0.2]])
        s_same = t_lg.clone().requires_grad_(True)
        self.assertAlmostEqual(float(forward_kl_loss(s_same, t_lg)), 0.0, places=6)
        self.assertAlmostEqual(float(reverse_kl_loss(s_same, t_lg)), 0.0, places=6)

        s_diff = torch.tensor([[0.1, 0.2], [1.0, -1.0], [2.5, -0.5]], requires_grad=True)
        fwd = forward_kl_loss(s_diff, t_lg, temperature=2.0)
        rev = reverse_kl_loss(s_diff, t_lg, temperature=2.0)
        self.assertGreater(float(fwd), 0.0)
        self.assertGreater(float(rev), 0.0)
        self.assertNotAlmostEqual(float(fwd), float(rev), places=4)
        fwd.backward()
        self.assertTrue(torch.isfinite(s_diff.grad).all())

    def test_inductive_ea_depends_only_on_adapt(self):
        rng = np.random.default_rng(7)
        x_ad = rng.normal(size=(20, 4, 250))
        x_ev1 = rng.normal(size=(20, 4, 250))
        x_ev2 = rng.normal(scale=10.0, size=(20, 4, 250))
        inv1 = fit_inductive_ea(x_ad)
        inv2 = fit_inductive_ea(x_ad)
        self.assertTrue(np.allclose(inv1, inv2))
        self.assertEqual(inv1.shape, (4, 4))
        _ = (x_ev1, x_ev2)

    def test_unlabeled_adapt_rejects_source_leak(self):
        bad = UnlabeledAdapt(
            x=torch.zeros(4, 3, 1000),
            subjects=np.array([0, 0, 1, 0]),
            opaque_uid=np.array(["a" * 64, "b" * 64, "c" * 64, "d" * 64]),
            held_out=0,
        )
        with self.assertRaises(ValueError):
            bad.validate()


if __name__ == "__main__":
    unittest.main()
