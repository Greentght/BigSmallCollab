"""Synthetic EA isolation/whitening and exact Stage 0 metric-contract checks."""
import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from diagnostics import frozen_fm_ea_audit as audit
from diagnostics import frozen_fm_identity_audit as stage0

stage0.cpu_budget()


class EuclideanAlignmentTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(666)
        self.subjects = np.repeat([2, 7, 15], [13, 19, 23])
        self.x = rng.normal(size=(len(self.subjects), 4, 120)).astype(np.float32)
        for s in np.unique(self.subjects):
            mixing = rng.normal(size=(4, 4)) + np.eye(4) * 4
            self.x[self.subjects == s] = mixing @ self.x[self.subjects == s]

    def test_each_subject_whitens_to_identity_with_symmetric_inverse(self):
        before = self.x.copy()
        out, evidence = audit.per_subject_ea(self.x, self.subjects)
        np.testing.assert_array_equal(before, self.x)
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.isfinite(out).all())
        self.assertTrue(evidence["config"]["preprocessing_transductive"])
        for record in evidence["subjects"]:
            rows = self.subjects == record["subject"]
            np.testing.assert_allclose(audit.spatial_covariance(out[rows]), np.eye(4), atol=2e-7)
            transform = np.array(record["inverse_sqrt"])
            np.testing.assert_allclose(transform, transform.T, atol=1e-14)
            np.testing.assert_allclose(transform @ np.array(record["covariance"]) @ transform, np.eye(4), atol=1e-12)
            self.assertEqual(record["n_trials"], int(rows.sum()))
            self.assertEqual(record["clipped_eigenvalues"], 0)

    def test_covariance_definition_matches_normalized_uncentered_trials(self):
        x = np.array([[[1., 2., 3.], [3., 1., 2.]], [[3., 2., 1.], [1., 2., 3.]]])
        expected = sum(trial @ trial.T / 3 for trial in x) / 2
        np.testing.assert_array_equal(audit.spatial_covariance(x), expected)

    def test_other_subject_changes_cannot_change_source_or_target_transform(self):
        out, evidence = audit.per_subject_ea(self.x, self.subjects)
        changed = self.x.copy()
        changed[self.subjects == 15, 0] += 30
        changed[self.subjects == 15, 1] *= 7
        other, changed_evidence = audit.per_subject_ea(changed, self.subjects)
        np.testing.assert_array_equal(out[self.subjects != 15], other[self.subjects != 15])
        self.assertGreater(np.max(np.abs(out[self.subjects == 15] - other[self.subjects == 15])), .1)
        self.assertEqual(evidence["subjects"][:2], changed_evidence["subjects"][:2])
        # Removing all other subjects must preserve the target's EA exactly.
        target = self.subjects == 15
        alone, _ = audit.per_subject_ea(self.x[target], self.subjects[target])
        np.testing.assert_array_equal(out[target], alone)

    def test_own_evaluation_trial_can_change_own_covariance_only(self):
        out, _ = audit.per_subject_ea(self.x, self.subjects)
        changed = self.x.copy()
        changed[0, 0] += 100
        other, _ = audit.per_subject_ea(changed, self.subjects)
        np.testing.assert_array_equal(out[self.subjects != 2], other[self.subjects != 2])
        self.assertGreater(np.max(np.abs(out[1:13] - other[1:13])), .01)

    def test_trial_permutation_preserves_alignment_and_subject_labels(self):
        out, _ = audit.per_subject_ea(self.x, self.subjects)
        order = np.random.default_rng(99).permutation(len(self.x))
        shuffled, _ = audit.per_subject_ea(self.x[order], self.subjects[order])
        np.testing.assert_allclose(shuffled, out[order], atol=2e-7)

    def test_invalid_nonfinite_and_rank_deficient_data_fail(self):
        for data in (np.zeros((4, 2)), np.empty((0, 4, 120)),
                     np.full((4, 2, 30), np.nan), np.full((4, 2, 30), np.inf),
                     np.zeros((4, 2, 30)), np.ones((4, 2, 30))):
            with self.assertRaises(ValueError):
                audit.per_subject_ea(data, np.zeros(len(data), dtype=int))
        with self.assertRaises(ValueError):
            audit.per_subject_ea(self.x, self.subjects[:-1])
        with self.assertRaises(ValueError):
            audit.per_subject_ea(self.x, self.subjects.astype(float))


class MatchedContractTests(unittest.TestCase):
    def test_metric_entrypoint_is_the_imported_stage0_function(self):
        self.assertIs(audit.evaluate_features, stage0.evaluate_features)

    def test_complete_metric_details_and_prediction_parity(self):
        rng = np.random.default_rng(55)
        subjects = np.repeat([0, 1, 2], 40)
        tasks = np.tile([0, 1], 60)
        x = rng.normal(size=(120, 9))
        x[:, :3] += np.eye(3)[subjects] * 3
        x[:, 3] += tasks * 2
        first, detail, prediction = audit.evaluate_features(x, tasks, subjects)
        expected, expected_detail, expected_prediction = stage0.evaluate_features(x, tasks, subjects)
        self.assertEqual(first, expected)
        self.assertEqual(detail, expected_detail)
        for key in prediction:
            np.testing.assert_array_equal(prediction[key], expected_prediction[key])
        for key in ("var_subj_r2", "var_task_r2", "subj_to_task_var_ratio", "subj_var_enrichment",
                    "subj_id_acc_5fold", "task_within_acc", "task_loso_acc",
                    "task_loso_after_subj_center_acc", "task_loso_after_subspace_erasure_acc",
                    "fp_1nn_acc_k8", "fp_1nn_acc_k16"):
            self.assertIn(key, first)

    def test_source_identity_rejects_window_or_trial_order_change(self):
        source = SimpleNamespace(y=np.array([0, 1]), subjects=np.array([0, 1]),
                                 trial_uid=np.array(["a", "b"], dtype=object), sample_uid=np.array([[0, 0], [1, 0]]))
        provenance = dict(window="canonical", source_array_sha256="fixture")
        record = dict(manifest=dict(identity=dict(source=provenance)),
                      labels={k: np.array(getattr(source, k), copy=True) for k in ("y", "subjects", "trial_uid", "sample_uid")})
        audit.validate_source(source, provenance, record)
        with self.assertRaises(RuntimeError):
            audit.validate_source(source, dict(provenance, window="changed"), record)
        source.trial_uid = source.trial_uid[::-1]
        with self.assertRaises(RuntimeError):
            audit.validate_source(source, provenance, record)

    def test_cache_roundtrip_identity_checksum_and_no_overwrite(self):
        source = SimpleNamespace(y=np.array([0, 1]), subjects=np.array([0, 1]),
                                 trial_uid=np.array(["a", "b"], dtype=object), sample_uid=np.array([[0, 0], [1, 0]]))
        identity = dict(source=dict(trial_uid_sha256=stage0.array_hash(source.trial_uid.astype(str))))
        with TemporaryDirectory() as tmp, patch.object(audit, "CACHE_ROOT", Path(tmp)):
            audit.save_features("d", "v", np.ones((2, 4)), source, identity, {})
            arrays, _ = audit.read_features("d", "v", expected_identity=identity)
            self.assertEqual(arrays["trial_uid"].dtype.kind, "U")
            with self.assertRaises(RuntimeError):
                audit.read_features("d", "v", expected_identity={})
            with self.assertRaises(FileExistsError):
                audit.save_features("d", "v", np.ones((2, 4)), source, identity, {})
            path = Path(tmp) / "d/v/features.npz"
            with path.open("ab") as stream:
                stream.write(b"corruption")
            with self.assertRaises(RuntimeError):
                audit.read_features("d", "v")

    def test_gpu_other_than_one_rejected_before_resource_or_cuda_calls(self):
        for visible in ("", "0", "4", "8", "1,4", "GPU-any"):
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=visible), patch.object(stage0, "gpu_resource") as query:
                with self.assertRaises(RuntimeError):
                    audit.gpu_resource()
                query.assert_not_called()
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="1"), patch.object(stage0, "gpu_resource", return_value={"selected": "1, GPU-test"}):
            self.assertEqual(audit.gpu_resource()["selected"], "1, GPU-test")

    def test_comparison_keeps_exact_six_deltas_and_mirepnet_references(self):
        def evaluation(scores):
            return dict(details=dict(loso_raw=dict(subjects=[dict(subject=i, acc=x) for i, x in enumerate(scores)])))
        with TemporaryDirectory() as tmp:
            left, right = evaluation([40., 60.]), evaluation([45., 70.])
            path = Path(tmp) / "evaluation.json"
            path.write_text(json.dumps(right))
            baseline = dict(dataset="fixture", model_variant="cbramod_global_mean", evaluation="old")
            baseline.update({key: 1.234567890123 for key in audit.COMPARE_METRICS})
            ea = dict(baseline, model_variant="cbramod_ea_global_mean", evaluation=str(path))
            ea.update({key: 2.345678901234 for key in audit.COMPARE_METRICS})
            records = {("fixture", "cbramod_global_mean"): dict(row=baseline, evaluation=left)}
            records[("fixture", "mirepnet_no_ea")] = dict(row=dict(baseline, model_variant="mirepnet_no_ea"), evaluation=left)
            records[("fixture", "mirepnet_ea")] = dict(row=dict(ea, model_variant="mirepnet_ea"), evaluation=right)
            with patch.object(audit, "DATASETS", ("fixture",)):
                compared, paired = audit.comparison_rows([ea], records)
            self.assertEqual(len(compared), 2)
            self.assertEqual(compared[1]["foundation_model"], "MIRepNet")
            for key in audit.COMPARE_METRICS:
                self.assertEqual(compared[0][key + "_delta"], ea[key] - baseline[key])
            self.assertEqual(paired[0]["differences_pp"], [5., 10.])
            self.assertEqual(paired[0]["mean_pp"], 7.5)


if __name__ == "__main__":
    unittest.main()
