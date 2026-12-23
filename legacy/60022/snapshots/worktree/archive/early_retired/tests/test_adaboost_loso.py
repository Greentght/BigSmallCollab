import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.distill import run_adaboost_loso as adaboost


class AdaBoostLOSOTests(unittest.TestCase):
    class _Adapter:
        @staticmethod
        def forward(model, x):
            return model(x)

    def test_diagnostic_prediction_preserves_rng_mode_and_batchnorm_state(self):
        model = torch.nn.Sequential(torch.nn.BatchNorm1d(3), torch.nn.Dropout(0.7),
                                    torch.nn.Linear(3, 2))
        model.train()
        before_buffers = {name: value.detach().clone()
                          for name, value in model.named_buffers()}
        torch.manual_seed(137)
        rng_before = torch.get_rng_state().clone()
        probs = adaboost._predict(self._Adapter(), model, np.ones((4, 3), np.float32),
                                  torch.device('cpu'), batch_size=2)
        self.assertEqual(probs.shape, (4, 2))
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
        for name, value in model.named_buffers():
            self.assertTrue(torch.equal(value, before_buffers[name]))

    def test_diagnostic_prediction_restores_forward_time_parameter_constraints(self):
        from models.ifnet.ifnet import LinearWithConstraint
        model = LinearWithConstraint(3, 2, max_norm=0.1)
        with torch.no_grad():
            model.weight.fill_(3.0)
        before = {name: value.detach().clone()
                  for name, value in model.state_dict().items()}
        logits = adaboost._predict_preserving_model(
            self._Adapter(), model, np.ones((4, 3), np.float32),
            torch.device('cpu'), batch_size=2)
        self.assertEqual(logits.shape, (4, 2))
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]))

    def test_uniform_weighted_ce_matches_plain_ce(self):
        torch.manual_seed(7)
        logits = torch.randn(5, 2, dtype=torch.float64, requires_grad=True)
        labels = torch.tensor([0, 1, 0, 1, 1])
        weights = torch.full((5,), 1.0 / 5, dtype=torch.float64)
        weighted = adaboost.weighted_ce_batch(
            logits, labels, weights, total_sample_count=5)
        plain = torch.nn.functional.cross_entropy(logits, labels)
        self.assertTrue(torch.allclose(weighted, plain, atol=1e-12, rtol=1e-12))
        weighted.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_weighted_batch_uses_actual_partial_batch_size(self):
        logits = torch.tensor([[4.0, 0.0], [0.0, 4.0]], dtype=torch.float64)
        labels = torch.tensor([0, 0])
        weights = torch.tensor([0.1, 0.2], dtype=torch.float64)
        got = adaboost.weighted_ce_batch(logits, labels, weights, total_sample_count=5)
        per_example = torch.nn.functional.cross_entropy(logits, labels, reduction='none')
        expected = (per_example * torch.tensor([0.5, 1.0], dtype=torch.float64)).mean()
        self.assertTrue(torch.allclose(got, expected))

    def test_adaboost_alpha_and_error_boundaries(self):
        self.assertIsNone(adaboost.boost_alpha(0.0))
        self.assertIsNone(adaboost.boost_alpha(0.5))
        self.assertIsNone(adaboost.boost_alpha(0.5001))
        self.assertAlmostEqual(adaboost.boost_alpha(0.1), 0.5 * np.log(9.0))
        with self.assertRaises(ValueError):
            adaboost.boost_alpha(-0.1)

    def test_weight_update_and_ess(self):
        weights = np.full(4, 0.25)
        labels = np.array([0, 0, 1, 1])
        predictions = np.array([0, 1, 1, 0])
        self.assertIsNone(adaboost.boost_alpha(0.5))
        alpha = 0.5 * np.log(3.0)
        updated = adaboost.update_weights(weights, labels, predictions, alpha)
        self.assertAlmostEqual(float(updated.sum()), 1.0)
        self.assertTrue(np.all(updated[[1, 3]] > updated[[0, 2]]))
        self.assertTrue(np.isclose(updated[1] / updated[0], np.exp(2 * alpha)))
        diag = adaboost.weight_diagnostics(
            updated, np.array([[0, i] for i in range(4)]), np.zeros(4), labels)
        self.assertAlmostEqual(1.0 / np.sum(updated ** 2), diag['ess'])

    def test_uid_alignment_rejects_duplicate_and_missing(self):
        source_uids = np.array([[1, 4], [0, 8], [1, 2]])
        expected = np.array([[1, 2], [1, 4], [0, 8]])
        arrays = adaboost.align_uid_arrays(
            source_uids, expected, y=np.array([0, 1, 0]),
            probs=np.arange(6).reshape(3, 2))
        self.assertEqual(arrays['y'].tolist(), [0, 0, 1])
        self.assertEqual(arrays['probs'].tolist(), [[4, 5], [0, 1], [2, 3]])
        with self.assertRaises(ValueError):
            adaboost.align_uid_arrays(source_uids, expected[[0, 0, 2]], y=np.zeros(3))
        with self.assertRaises(ValueError):
            adaboost.align_uid_arrays(source_uids, expected[:2], y=np.zeros(3))

    def test_weighted_vote_tie_falls_back_to_teacher(self):
        got = adaboost.hard_vote(
            [1.0, 1.0], [np.array([0, 1]), np.array([1, 0])], np.array([1, 0]))
        self.assertEqual(got.tolist(), [1, 0])
        self.assertEqual(adaboost.hard_vote_ensemble(
            [np.array([0]), np.array([1]), np.array([0]), np.array([1])]).tolist(), [0])

    def test_training_checkpoint_restores_model_optimizer_scheduler_and_rng(self):
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
        loss = model(torch.ones(1, 2)).sum()
        loss.backward()
        optimizer.step()
        scheduler.step()
        expected = {k: v.detach().clone() for k, v in model.state_dict().items()}
        identity = {'run': 'test', 'weight_hash': 'abc'}
        device = torch.device('cpu')
        saved_rng = adaboost._rng_state(device)
        state = {'identity': identity, 'completed_epoch': 1,
                 'model': {k: v.detach().clone() for k, v in model.state_dict().items()},
                 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                 'rng': saved_rng, 'history': [{'epoch': 1}]}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'resume.pt'
            torch.save(state, path)
            with torch.no_grad():
                for param in model.parameters():
                    param.add_(10)
            epoch, history = adaboost._restore_training_checkpoint(
                path, identity, model, optimizer, scheduler, device)
        self.assertEqual(epoch, 1)
        self.assertEqual(history, [{'epoch': 1}])
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, expected[key]))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'resume.pt'
            torch.save(state, path)
            with self.assertRaises(RuntimeError):
                adaboost._restore_training_checkpoint(
                    path, {'run': 'other'}, model, optimizer, scheduler, device)

    def test_known_diagnostic_only_code_change_can_migrate_resume_identity(self):
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
        old_identity = {'run_id': adaboost.LEGACY_EVAL_ONLY_RUN_ID,
                        'runner_source_sha256': adaboost.LEGACY_EVAL_ONLY_RUNNER_SHA256,
                        'train_uid_sha256': 'stable', 'learner_seed': 666}
        current_identity = dict(old_identity, runner_source_sha256='new-source')
        state = {'identity': old_identity, 'completed_epoch': 3,
                 'model': {k: v.detach().clone() for k, v in model.state_dict().items()},
                 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                 'rng': adaboost._rng_state(torch.device('cpu')), 'history': []}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'resume.pt'
            torch.save(state, path)
            epoch, _ = adaboost._restore_training_checkpoint(
                path, current_identity, model, optimizer, scheduler, torch.device('cpu'))
            migrated = torch.load(path, map_location='cpu', weights_only=False)
        self.assertEqual(epoch, 3)
        self.assertEqual(migrated['identity'], current_identity)


if __name__ == '__main__':
    unittest.main()
