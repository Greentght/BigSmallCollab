"""Synthetic checks independent of EEG files, checkpoints, and CUDA."""
import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from sklearn.preprocessing import StandardScaler

from diagnostics import frozen_fm_identity_audit as audit

audit.cpu_budget()


class VarianceTests(unittest.TestCase):
    def test_orthogonal_subject_and_task_factors(self):
        subject = np.repeat([0, 1], 20)
        task = np.tile(np.repeat([0, 1], 10), 2)
        x = np.column_stack((subject * 2 - 1, task * 2 - 1))
        result = audit.variance_decomposition(x, subject, task)
        self.assertAlmostEqual(result["var_subj_r2"], .5)
        self.assertAlmostEqual(result["var_task_r2"], .5)
        self.assertAlmostEqual(result["var_task_within_subj_r2"], 1.)
        self.assertAlmostEqual(result["subj_to_task_var_ratio"], 1.)
        rng = np.random.default_rng(666)
        z = StandardScaler().fit_transform(x)
        null = []
        for _ in range(50):
            shuffled = rng.permutation(subject)
            between = sum(np.sum(shuffled == s) * np.square(z[shuffled == s].mean(0)).sum()
                          for s in (0, 1))
            null.append(between / np.square(z).sum())
        self.assertAlmostEqual(result["null_subj_r2"], np.mean(null))
        self.assertAlmostEqual(result["subj_var_enrichment"], .5 / np.mean(null))

    def test_weighted_centroids_not_equal_group_weight(self):
        x = np.array([[0.], [0.], [3.], [5.]])
        s = np.array([0, 0, 0, 1])
        y = np.array([0, 1, 0, 1])
        total = np.square(x - x.mean(0)).sum()
        between = 3 * (1. - 2.) ** 2 + (5. - 2.) ** 2
        self.assertAlmostEqual(audit.variance_decomposition(x, s, y)["var_subj_r2"], between / total)

    def test_degenerate_variance_is_explicit(self):
        with self.assertRaises(ValueError):
            audit.variance_decomposition(np.ones((8, 2)), np.repeat([0, 1], 4), np.tile([0, 1], 4))
        x = np.array([[-1.], [1.], [-1.], [1.]])
        result = audit.variance_decomposition(x, [0, 0, 1, 1], [0, 0, 1, 1])
        self.assertIsNone(result["subj_to_task_var_ratio"])


class ErasureTests(unittest.TestCase):
    def setUp(self):
        self.subjects = np.repeat([0, 1, 2], 40)
        self.tasks = np.tile(np.tile([0, 1], 20), 3)
        self.x = np.column_stack((self.subjects * 4., self.tasks * 2. - 1.))

    def test_erases_identity_axis_preserves_orthogonal_task(self):
        fit = audit.InductiveSubjectErasure().fit(self.x, self.subjects)
        z = fit.transform(self.x)
        self.assertEqual(fit.basis_.shape, (2, 1))
        self.assertEqual(fit.requested_rank_, 2)
        np.testing.assert_allclose(z[:, 0], 0., atol=1e-12)
        np.testing.assert_allclose(z[:, 1], self.x[:, 1], atol=1e-12)
        np.testing.assert_allclose(fit.basis_.T @ fit.basis_, np.eye(1), atol=1e-12)

    def test_test_distribution_cannot_refit_scaler_or_subspace(self):
        fit = audit.InductiveSubjectErasure().fit(self.x, self.subjects)
        mean, scale, basis = fit.scaler_.mean_.copy(), fit.scaler_.scale_.copy(), fit.basis_.copy()
        a = np.array([[999., 3.]])
        alone = fit.transform(a)
        batch = fit.transform(np.concatenate([a, [[-1e9, 1e9]]]))
        np.testing.assert_array_equal(alone[0], batch[0])
        np.testing.assert_array_equal(mean, fit.scaler_.mean_)
        np.testing.assert_array_equal(scale, fit.scaler_.scale_)
        np.testing.assert_array_equal(basis, fit.basis_)
        expected = (a - mean) / scale
        expected -= (expected @ basis) @ basis.T
        np.testing.assert_allclose(alone, expected)

    def test_loso_fit_never_receives_held_out_subject(self):
        original = audit.InductiveSubjectErasure.fit
        observed = []

        def inspect(instance, features, subjects):
            observed.append(np.unique(subjects).tolist())
            self.assertEqual(len(features), 80)
            return original(instance, features, subjects)

        with patch.object(audit.InductiveSubjectErasure, "fit", inspect):
            scores, prediction = audit.loso_probe(self.x, self.tasks, self.subjects, erase=True)
        self.assertEqual(observed, [[1, 2], [0, 2], [0, 1]])
        self.assertEqual(scores["acc"], 100.)
        np.testing.assert_array_equal(prediction, self.tasks)

    def test_requested_rank_cap_eight(self):
        s = np.repeat(np.arange(12), 4)
        x = np.random.default_rng(666).normal(size=(48, 20))
        fit = audit.InductiveSubjectErasure().fit(x, s)
        self.assertEqual(fit.basis_.shape, (20, 8))

    def test_subject_centering_invariant_within_probe(self):
        z = audit.subject_center(self.x, self.subjects)
        for key in np.unique(self.subjects):
            np.testing.assert_allclose(z[self.subjects == key].mean(0), 0., atol=1e-12)
        first, pred1, _ = audit.within_probe(self.x, self.tasks, self.subjects)
        second, pred2, _ = audit.within_probe(z, self.tasks, self.subjects)
        self.assertEqual(first["acc"], second["acc"])
        np.testing.assert_array_equal(pred1, pred2)

    def test_cv_scaling_only_sees_training_rows(self):
        fit_rows = []

        class Scaler(StandardScaler):
            def fit(self, x, *args, **kwargs):
                fit_rows.append(x[:, 0].copy())
                return super().fit(x, *args, **kwargs)

        x = np.column_stack((np.arange(40), np.tile([0, 1], 20)))
        y = np.tile([0, 1], 20)
        with patch.object(audit, "StandardScaler", Scaler):
            _, _, fold_ids = audit.cv_probe(x, y)
        self.assertEqual(len(fit_rows), 5)
        for fold, rows in enumerate(fit_rows):
            np.testing.assert_array_equal(rows, x[fold_ids != fold, 0])
            self.assertEqual(len(set(rows) & set(x[fold_ids == fold, 0])), 0)


class FingerprintTests(unittest.TestCase):
    def test_known_orthogonal_fingerprints_both_k(self):
        s = np.repeat([0, 1, 2], 40)
        x = np.eye(3)[s]
        for k in (8, 16):
            metrics, detail = audit.fingerprint_stability(x, s, k=k)
            self.assertEqual(metrics[f"fp_same_cos_k{k}"], 1.)
            self.assertEqual(metrics[f"fp_diff_cos_k{k}"], 0.)
            self.assertEqual(metrics[f"fp_1nn_acc_k{k}"], 100.)
            self.assertEqual(detail["repeats"], 50)

    def test_matches_disjoint_manual_draw_and_is_deterministic(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(120, 7))
        s = np.repeat([0, 1, 2], 40)
        a, detail = audit.fingerprint_stability(x, s, k=16, repeats=1)
        rng = np.random.default_rng(666)
        draws = np.stack([rng.choice(np.flatnonzero(s == key), 32, replace=False) for key in (0, 1, 2)])
        for draw in draws:
            self.assertEqual(len(set(draw[:16]) & set(draw[16:])), 0)
        q, g = x[draws[:, :16]].mean(1), x[draws[:, 16:]].mean(1)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        cosine = q @ g.T
        self.assertAlmostEqual(a["fp_same_cos_k16"], np.diag(cosine).mean())
        self.assertAlmostEqual(a["fp_diff_cos_k16"], cosine[~np.eye(3, dtype=bool)].mean())
        self.assertAlmostEqual(a["fp_1nn_acc_k16"], (cosine.argmax(1) == np.arange(3)).mean() * 100)
        b, second = audit.fingerprint_stability(x, s, k=16, repeats=1)
        self.assertEqual(a, b)
        self.assertEqual(detail, second)

    def test_insufficient_or_zero_norm_trials_rejected(self):
        for x, s in ((np.ones((40, 2)), np.repeat([0, 1], 20)),
                     (np.zeros((80, 2)), np.repeat([0, 1], 40))):
            with self.assertRaises(ValueError):
                audit.fingerprint_stability(x, s, k=16)


class ShapeTests(unittest.TestCase):
    def test_object_trial_uids_are_saved_as_pickle_free_unicode(self):
        source = SimpleNamespace(y=np.array([0, 1]), subjects=np.array([0, 1]),
                                 trial_uid=np.array(["AlexMI|s1|t1", "AlexMI|s2|t1"], dtype=object),
                                 sample_uid=np.array([[0, 0], [1, 0]]))
        identity = dict(source=dict(trial_uid_sha256=audit.array_hash(
            np.asarray(source.trial_uid, dtype=str))))
        with TemporaryDirectory() as tmp, patch.object(audit, "CACHE_ROOT", Path(tmp)):
            audit.save_features("fixture", "fixture", np.ones((2, 3)), source, identity, {})
            arrays, _ = audit.read_features("fixture", "fixture", expected_identity=identity)
            self.assertEqual(arrays["trial_uid"].dtype.kind, "U")
            np.testing.assert_array_equal(arrays["trial_uid"], source.trial_uid)
        with self.assertRaises(ValueError):
            audit.array_hash(source.trial_uid)

    def test_cbramod_preserves_channel_order(self):
        h = np.arange(2 * 3 * 4 * 200, dtype=np.float32).reshape(2, 3, 4, 200)
        result = audit.pool_cbramod(h)
        self.assertEqual(result["cbramod_spatial_preserve"].shape, (2, 600))
        self.assertEqual(result["cbramod_global_mean"].shape, (2, 200))
        np.testing.assert_array_equal(result["cbramod_spatial_preserve"].reshape(2, 3, 200), h.mean(2))
        np.testing.assert_array_equal(result["cbramod_global_mean"], h.mean((1, 2)))

    def test_neurogpt_chunk_and_token_order(self):
        h = np.arange(2 * 2 * 27 * 40, dtype=np.float32).reshape(2, 2, 27, 40)
        result = audit.pool_neurogpt(h)
        self.assertEqual(result["neurogpt_flatten"].shape, (2, 2160))
        self.assertEqual(result["neurogpt_global_mean"].shape, (2, 40))
        np.testing.assert_array_equal(result["neurogpt_flatten"].reshape(h.shape), h)
        np.testing.assert_array_equal(result["neurogpt_global_mean"], h.mean((1, 2)))

    def test_invalid_shapes_finiteness_and_labels(self):
        for x in (np.zeros((2, 3, 4)), np.empty((0, 3)), np.array([[np.nan]])):
            with self.assertRaises(ValueError):
                audit.features_2d(x)
        with self.assertRaises(ValueError):
            audit.aligned_labels(np.zeros((4, 2)), [0, 1])
        with self.assertRaises(ValueError):
            audit.pool_cbramod(np.zeros((2, 3, 200)))
        with self.assertRaises(ValueError):
            audit.pool_neurogpt(np.zeros((2, 54, 40)))

    def test_full_metric_contract_on_synthetic_features(self):
        s = np.repeat([0, 1, 2], 40)
        y = np.tile([0, 1], 60)
        x = np.column_stack((np.eye(3)[s], y * 2. - 1.))
        summary, detail, predictions = audit.evaluate_features(x, y, s)
        for key in ("subj_id_acc_5fold", "task_loso_acc", "task_loso_ba", "task_within_acc",
                    "task_within_ba", "task_within_after_subj_center_acc",
                    "task_pooled_5fold_raw", "task_pooled_5fold_erased",
                    "task_loso_after_subj_center_acc", "task_loso_after_subspace_erasure_acc",
                    "null_subj_r2", "subj_var_enrichment", "fp_1nn_acc_k8", "fp_1nn_acc_k16"):
            self.assertIn(key, summary)
        self.assertEqual(summary["n_trials"], 120)
        self.assertEqual(summary["task_loso_acc"], 100.)
        self.assertEqual(len(detail["loso_raw"]["subjects"]), 3)
        for array in predictions.values():
            self.assertEqual(len(array), 120)


if __name__ == "__main__":
    unittest.main()
