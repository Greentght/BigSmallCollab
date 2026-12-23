"""Geometry, source-only fitting, native head, and inspection noninterference."""
import copy
import random
import unittest

from diagnostics import student_task_direction_audit as audit
import numpy as np
import torch


class GeometryTests(unittest.TestCase):
    def test_exact_cosines_and_angles(self):
        for other, cos, degrees in (([1., 0.], 1., 0.), ([0., 1.], 0., 90.), ([-1., 0.], -1., 180.)):
            self.assertEqual(audit.cosine([1., 0.], other), cos)
            self.assertEqual(audit.angle([1., 0.], other), degrees)
        self.assertIsNone(audit.cosine([0., 0.], [1., 0.]))

    def test_no_target_leakage_scaler_and_identity_basis(self):
        rng = np.random.default_rng(9)
        subjects = np.repeat(np.arange(9), 12)
        h = rng.normal(size=(108, 20))
        perturbed = h.copy()
        perturbed[subjects == 8] = 1e7*rng.normal(size=(12, 20))
        a, b = (audit.source_coordinates(x, subjects, 8) for x in (h, perturbed))
        np.testing.assert_array_equal(a.mean_, b.mean_)
        np.testing.assert_array_equal(a.scale_, b.scale_)
        za, zb = a.transform(h), b.transform(perturbed)
        va = audit.identity_basis(za[subjects != 8], subjects[subjects != 8])
        vb = audit.identity_basis(zb[subjects != 8], subjects[subjects != 8])
        np.testing.assert_array_equal(va@va.T, vb@vb.T)
        self.assertLessEqual(va.shape[1], 7)
        np.testing.assert_allclose(va.T@va, np.eye(va.shape[1]), atol=1e-12)

    def test_direction_mean_uses_unit_source_vectors(self):
        subjects = np.repeat(np.arange(9), 4)
        y = np.tile([0, 0, 1, 1], 9)
        h = np.zeros((36, 2))
        ds = [np.array([1., 0.])*i if i < 5 else np.array([0., 1.])*i for i in range(1, 9)]
        ds.append(np.array([1., 1.]))
        for u, d in enumerate(ds):
            h[(subjects == u) & (y == 1)] = d
        metrics, _ = audit.geometry(h, y, subjects, 8)
        self.assertAlmostEqual(metrics['target_to_source_cos'], 1.)
        self.assertAlmostEqual(metrics['target_to_source_angle_deg'], 0., places=5)
        self.assertAlmostEqual(metrics['target_split_half_cos'], 1.)

    def test_split_halves_disjoint_complete_and_reproducible(self):
        y = np.array([0]*7+[1]*8)
        a, b = audit.split_halves(y), audit.split_halves(y)
        self.assertEqual(len(a), 20)
        for (x, z), (x2, z2) in zip(a, b):
            self.assertFalse(set(x)&set(z))
            self.assertEqual(set(x)|set(z), set(range(len(y))))
            self.assertEqual(set(y[x]), {0, 1})
            self.assertEqual(set(y[z]), {0, 1})
            np.testing.assert_array_equal(x, x2)
            np.testing.assert_array_equal(z, z2)


class InspectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        audit.stage.cpu_budget()

    def _trajectory(self, inspect):
        torch.manual_seed(666)
        np.random.seed(666)
        random.seed(666)
        model = torch.nn.Sequential(torch.nn.Linear(4, 7), torch.nn.BatchNorm1d(7),
            torch.nn.Dropout(.4), torch.nn.Linear(7, 2))
        x = torch.arange(32, dtype=torch.float32).reshape(8, 4)/10
        y = torch.tensor([0, 1]*4)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        initial = copy.deepcopy(model.state_dict())
        if inspect:
            with audit.isolated_inspection(model):
                model(x)
                # Simulate native eval-time max-norm mutation and RNG-consuming diagnostics.
                model[0].weight.data.mul_(.3)
                torch.rand(3)
                np.random.rand(3)
                random.random()
            for k, v in model.state_dict().items():
                self.assertTrue(torch.equal(initial[k], v))
            self.assertTrue(model.training)
        for _ in range(100):
            optimizer.zero_grad()
            torch.nn.functional.cross_entropy(model(x), y).backward()
            optimizer.step()
        return copy.deepcopy(model.state_dict()), torch.get_rng_state(), np.random.get_state(), random.getstate()

    def test_epoch0_inspection_does_not_change_epoch100_training(self):
        a, b = self._trajectory(False), self._trajectory(True)
        for key in a[0]:
            self.assertTrue(torch.equal(a[0][key], b[0][key]), key)
        self.assertTrue(torch.equal(a[1], b[1]))
        np.testing.assert_array_equal(a[2][1], b[2][1])
        self.assertEqual(a[3], b[3])

    def test_native_heads_all_students(self):
        for name in audit.STUDENTS:
            with self.subTest(name=name):
                cfg = audit.stage.resolved_config('BNCI2014004', name)
                model = audit.get_adapter(name, device='cpu', **cfg).build(2)
                channels = 6 if name == 'ifnet' else 3
                x = torch.randn(4, channels, 1000)
                before = copy.deepcopy(model.state_dict())
                rng = torch.get_rng_state().clone()
                h, native, w, b, eq, affine = audit.extract(model, name, x, 2)
                np.testing.assert_allclose(h@w.T+b, affine, atol=1e-4, rtol=0)
                self.assertLess(eq['native_max_abs'], 1e-4)
                np.testing.assert_array_equal(native.argmax(1), affine.argmax(1))
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                for k, v in model.state_dict().items():
                    self.assertTrue(torch.equal(before[k], v))

    def test_standardized_covector_preserves_head(self):
        rng = np.random.default_rng(4)
        h = rng.normal(size=(50, 7))*np.arange(1, 8)
        w = rng.normal(size=7)
        scaler = audit.StandardScaler().fit(h[:40])
        z = scaler.transform(h)
        np.testing.assert_allclose(z@(w*scaler.scale_)+scaler.mean_@w, h@w, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
