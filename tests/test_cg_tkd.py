"""Synthetic CG-TKD checks. No dataset or pretrained weights are loaded."""

import hashlib
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from collab import cg_tkd as numerical
from experiments import registry, runtime, tkd, cg_tkd
from experiments.native_core import Native


class CGTKDTests(unittest.TestCase):
    def test_registry(self):
        r = registry.Registry(selection=("cg_tkd", "BNCI2014001-4", "neurogpt_eegnet"))
        plan = r.plan("cg_tkd", "BNCI2014001-4", "neurogpt_eegnet", 1, 666)
        self.assertEqual(plan["params"]["csp_strength"], 2)
        self.assertEqual(plan["fusion"]["mode"], "raw_equal")
        runtime.checked_plan(plan)
        plan["params"]["csp_strength"] = 1
        with self.assertRaisesRegex(ValueError, "differs from final"):
            runtime.checked_plan(plan)

    def test_hyphenated_public_method_name(self):
        from experiments.__main__ import main
        plan = main(["plan", "--method", "cg-tkd", "--dataset", "BNCI2014001-4",
                     "--key", "neurogpt_eegnet", "--subject", "1", "--seed", "666"])
        self.assertEqual(plan["method"], "cg_tkd")
        upper_list = main(["list", "--method", "CG-TKD", "--dataset", "BNCI2014001-4"])
        self.assertIn("cg_tkd", upper_list)
        upper_plan = main(["plan", "--method", "CG-TKD", "--dataset", "BNCI2014001-4",
                           "--key", "neurogpt_eegnet", "--subject", "1", "--seed", "666"])
        self.assertEqual(upper_plan["method"], "cg_tkd")
        direct = registry.Registry(selection=("cg-tkd", "BNCI2014001-4", "neurogpt_eegnet"))
        self.assertEqual(direct.plan("cg-tkd", "BNCI2014001-4", "neurogpt_eegnet", 1, 666)["method"], "cg_tkd")

    def test_legacy_import_paths_remain_available(self):
        from experiments import wcc as legacy_tkd, wcc_p as legacy_cg_tkd
        from collab import wcc_p as legacy_numerics
        self.assertTrue(callable(legacy_tkd.teacher))
        self.assertTrue(callable(legacy_tkd.receiver))
        self.assertTrue(callable(legacy_cg_tkd.run))
        self.assertTrue(callable(legacy_cg_tkd.folded_scores))
        self.assertTrue(callable(legacy_numerics.crossfit_csp))
        self.assertTrue(callable(legacy_numerics.loss))

    def test_legacy_method_ids_remain_readable(self):
        for old, dataset, key in (
            ("wcc", "BNCI2014001-4", "neurogpt_eegnet"),
            ("wcc_p", "BNCI2014001-4", "neurogpt_eegnet"),
        ):
            with self.subTest(method=old):
                plan = registry.Registry(selection=(old, dataset, key)).plan(old, dataset, key, 1, 666)
                self.assertEqual(plan["method"], old)
                runtime.checked_plan(plan)

    def test_explicit_initial_rates(self):
        r = registry.Registry()
        for method in ("tkd", "cg_tkd"):
            for ds, entries in r.docs[method]["entries"].items():
                for key, entry in entries.items():
                    p = entry["params"]
                    self.assertNotIn("head_lr_mult", p)
                    self.assertNotIn("low_shot_lr_ref_trials", p)
                    self.assertGreater(p["aux_head_lr"], 0)
                    if ds == "AlexMI":
                        self.assertEqual(p["probe_lr"], .001)
                        expected = .0013333333333333335 if key.endswith("_ifnet") else .05
                        self.assertEqual(p["aux_head_lr"], expected)
                    elif ds == "BNCI2014004":
                        self.assertEqual(p["probe_lr"], .0003)
                        self.assertEqual(p["aux_head_lr"], .0004 if key.endswith("_ifnet") else .02)

    def test_missing_and_locked(self):
        from experiments.__main__ import main
        with patch.object(runtime, "execute", side_effect=AssertionError("plan launched training")):
            main(["plan", "--method", "cg_tkd", "--dataset", "BNCI2014001",
                  "--key", "mirepnet_ifnet", "--subject", "1", "--seed", "666"])
        with self.assertRaises(ValueError):
            registry.Registry(selection=("cg_tkd", "BNCI2014008", "mirepnet_ifnet"))
        with self.assertRaisesRegex(ValueError, "confirm-train"):
            runtime.guard({}, "synthetic", False)
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(ValueError, "tmux"):
                runtime.guard({}, "synthetic", True)

    def test_crossfit_multiclass_and_heldout_isolation(self):
        rng = np.random.default_rng(78)
        x = rng.normal(size=(48, 6, 128))
        y = np.arange(len(x)) % 4
        p, fold, meta = numerical.crossfit_csp(x, y, 666)
        self.assertEqual(p.shape, (48, 4))
        self.assertEqual(len(meta), 3)
        self.assertTrue(np.all((p >= 0) & (p <= 1)))
        held = np.flatnonzero(fold == fold[0])
        altered = x.copy()
        altered[0] *= 3
        q, fold2, _ = numerical.crossfit_csp(altered, y, 666)
        np.testing.assert_array_equal(fold, fold2)
        np.testing.assert_allclose(p[held[held != 0]], q[held[held != 0]], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            numerical.crossfit_csp(x[:4], y[:4], 666)

    def test_loss_gradient_and_mass(self):
        torch.manual_seed(22)
        for k in (2, 4):
            teacher = torch.randn(12, k, 7, requires_grad=True)
            student = torch.randn(12, k, 9, requires_grad=True)
            prob = torch.rand(12, 4, requires_grad=True)
            labels = torch.arange(12) % k
            result = numerical.loss(teacher, student, labels, prob, temperature=4, strength=2)
            result.backward()
            self.assertIsNone(teacher.grad)
            self.assertIsNone(prob.grad)
            self.assertGreater(float(student.grad.abs().sum()), 0)
            g = torch.rand(12, 4)
            a = (torch.rand(12, 4) > .5).float()
            r = torch.rand(12, 4)
            weights, baseline, total = numerical._allocate(g, a, r, 2)
            torch.testing.assert_close(weights.sum(1, keepdim=True), total)
            torch.testing.assert_close((weights*a).sum(1), (baseline*a).sum(1))
            torch.testing.assert_close(weights*(1-a), baseline*(1-a))

    def test_fold_native_students(self):
        from models.ifnet.ifnet import IFNet
        from models.eegnet.residual_eegnet import ResidualEEGNet
        from models.adfcnn.adfcnn import ADFCNN_Net

        torch.manual_seed(9)
        for name, cls in (("ifnet", IFNet), ("eegnet", ResidualEEGNet), ("adfcnn", ADFCNN_Net)):
            model = cls(6, 1000, 4).eval()
            head = tkd.receiver(model, name, "cam", 4, 99, 1000, 4).eval()
            x = torch.randn(3, 6, 1000)
            try:
                with torch.no_grad():
                    main = model(x)
                    aux, _ = tkd.take(head, len(x))
                    n = SimpleNamespace(name=name, net=model, test=x, batch=3, forward=lambda m, b: m(b))
                    fused, error = cg_tkd.folded_scores(n, head, main, aux)
                    self.assertLess(error, 1e-4)
                    self.assertEqual(tuple(fused.shape), (3, 4))
            finally:
                head.close()

    def test_mock_training_chain(self):
        # Exercise the real epoch loop, teacher probe and CG-TKD objective on synthetic tensors.
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = nn.Linear(6, 8)
                self.fc = nn.Linear(8, 3)

            def forward(self, x):
                return self.fc(torch.tanh(self.features(x)))

        class Head(nn.Module):
            def __init__(self, net, detached):
                super().__init__()
                self.readout = nn.Linear(8, 12)
                self.detached = detached
                self.value = None
                self.handle = net.features.register_forward_hook(self.capture)

            def capture(self, module, inputs, value):
                self.value = value.detach() if self.detached else value

            def take(self, size):
                value, self.value = self.value, None
                maps = self.readout(torch.tanh(value)).reshape(size, 3, 4)
                return maps.mean(-1), maps

            def close(self):
                self.handle.remove()

        class Stream:
            def use(self, size):
                return nullcontext()

        class FakeNative(Native):
            def __init__(self, t, name):
                self.t, self.name = t, name
                self.net = Net()
                self.forward = lambda model, x: model(x)
                self.train, self.test = t.train, t.test
                self.stream = Stream()
                self.batch, self.epochs = 6, 3
                schedule = dict(type="epoch_cosine", update="epoch_end", warmup_epochs=0, min_lr=0)
                self.cfg = dict(lr=.01, label_smoothing=0., clip_grad_norm=1., lr_schedule=schedule)
                self.opt = torch.optim.Adam(self.net.parameters(), lr=.01)
                self.opt.param_groups[0]["base_lr"] = .01
                self.generator = torch.Generator().manual_seed(3)
                self.order_hash = hashlib.sha256()
                self.trace = t.trace.setdefault("models", {}).setdefault(name, {})

        torch.manual_seed(6)
        rng = np.random.default_rng(6)
        y = np.arange(36) % 3
        p = dict(probe_lr=.01, probe_optimizer=dict(
            optimizer_type="adamw", optimizer_eps=1e-8, optimizer_betas=[.9, .999]),
            probe_wd=.1, probe_clip=1., probe_lr_schedule=dict(type="epoch_cosine", update="epoch_end",
            warmup_epochs=0, min_lr=0), head_seed_offset=10, head_model_seed_offset=1,
            aux_head_lr=.004, target_steps=4, kd_weight=.5, warmup_epochs=0, ramp_epochs=1,
            temperature=4., csp_strength=2., aux_ce_weight=0.)
        t = SimpleNamespace(p=p, plan={"fusion": {"mode": "raw_equal"}}, seed=666,
            method="cg_tkd", names=["teacher", "student"], classes=3, device=torch.device("cpu"), weight=None,
            y=torch.as_tensor(y), split={"x_cal_raw": rng.normal(size=(36, 6, 128)), "y_cal": y},
            train=torch.randn(36, 6), test=torch.randn(8, 6), trace={})

        def fake_fold(n, head, main, aux):
            self.assertEqual(main.shape, aux.shape)
            return .5 * (main + aux), 0.

        def mock_execute(plan, run_id, gpu, confirm, **kwargs):
            self.assertTrue(confirm)
            self.assertEqual(plan["method"], "cg_tkd")
            t.plan = plan
            return runtime.run_method(t)

        from experiments.__main__ import main
        with patch.object(runtime, "execute", side_effect=mock_execute), \
             patch.object(tkd, "Native", FakeNative), patch.object(cg_tkd, "Native", FakeNative), \
             patch.object(tkd, "make_probe", side_effect=lambda t, n: Head(n.net, True)), \
             patch.object(tkd, "receiver", side_effect=lambda model, *args: Head(model, False)), \
             patch.object(cg_tkd, "folded_scores", side_effect=fake_fold):
            outputs = main(["train", "--method", "cg_tkd", "--dataset", "BNCI2014001",
                            "--key", "mirepnet_ifnet", "--subject", "1", "--seed", "666",
                            "--run-id", "synthetic", "--confirm-train"])
        self.assertEqual(set(outputs), {"teacher", "main", "aux", "fused"})
        self.assertEqual(tuple(outputs["fused"].shape), (8, 3))
        self.assertEqual(t.trace["models"]["teacher"]["probe_lr"], .01)
        self.assertEqual(t.trace["models"]["student"]["head_lr"], .004)
        self.assertIn("csp_oof", t.trace)
        self.assertIn("head_sha256", t.trace["models"]["student"])


if __name__ == "__main__":
    unittest.main()
