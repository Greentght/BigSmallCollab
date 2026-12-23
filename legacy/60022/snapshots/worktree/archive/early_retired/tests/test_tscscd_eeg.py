from __future__ import annotations

import json
import random

import numpy as np
import pytest
import torch
from torch import nn

from collab import tscscd_eeg as method
from experiments.distill import run_tscscd_eeg_loso as runner
from models.ifnet.ifnet import IFNet


def _track_rows(uids, labels, probabilities, epoch, permutation):
    return {
        'epoch': epoch,
        'uids': uids[permutation],
        'y': labels[permutation],
        'probabilities': probabilities[permutation],
    }


def test_csh_uses_complete_epoch_1_to_100_and_aligns_every_epoch_by_uid():
    uids = np.asarray([[0, 10], [0, 11], [1, 20], [1, 21]], dtype=np.int64)
    labels = np.asarray([0, 1, 0, 1], dtype=np.int64)
    kd_epochs, ce_epochs = {}, {}
    expected_d = np.zeros(4)
    expected_b = np.zeros(4)
    for epoch in method.EPOCHS_FOR_CSH:
        kd_true = 0.25 + 0.001 * np.arange(4) + 0.002 * epoch
        ce_true = 0.15 + 0.002 * np.arange(4) + 0.001 * epoch
        kd_prob = np.column_stack((np.where(labels == 0, kd_true, 1 - kd_true),
                                   np.where(labels == 1, kd_true, 1 - kd_true)))
        ce_prob = np.column_stack((np.where(labels == 0, ce_true, 1 - ce_true),
                                   np.where(labels == 1, ce_true, 1 - ce_true)))
        permutation = np.roll(np.arange(4), epoch % 4)
        kd_epochs[epoch] = _track_rows(uids, labels, kd_prob, epoch, permutation)
        ce_epochs[epoch] = _track_rows(uids, labels, ce_prob, epoch, permutation[::-1])
        weight = (100 - epoch) / 100
        expected_d += np.abs(kd_true - ce_true)
        expected_b += weight * kd_true

    result = method.compute_csh(uids, labels, kd_epochs, ce_epochs)
    np.testing.assert_allclose(result['D'], expected_d, rtol=1e-6)
    np.testing.assert_allclose(result['B'], expected_b, rtol=1e-6)
    np.testing.assert_allclose(result['c_raw'], expected_d * expected_b, rtol=1e-6)
    assert result['epochs_used'] == [1, 100]
    assert result['normalization']['fit_uid_count'] == 4
    assert result['c_norm'].min() == 0 and result['c_norm'].max() == 1
    with pytest.raises(ValueError, match='exactly epochs 1 through 100'):
        method.compute_csh(uids, labels, {**kd_epochs, 0: kd_epochs[1]}, ce_epochs)


def test_source_only_minmax_and_degenerate_scores_are_finite():
    normalized, info = method.normalize_csh([2.0, 4.0, 6.0])
    np.testing.assert_allclose(normalized, [0.0, 0.5, 1.0])
    assert info['method'] == 'source_train_uid_min_max_v1'
    assert info['fit_uid_count'] == 3
    constant, constant_info = method.normalize_csh([3.0, 3.0, 3.0])
    np.testing.assert_array_equal(constant, np.ones(3, dtype=np.float32))
    assert constant_info['degenerate'] is True
    assert np.isfinite(constant).all()


def test_shuffle_is_fixed_within_source_subject_and_class_and_preserves_margin():
    uids = np.asarray([[0, i] for i in range(4)] + [[1, i] for i in range(4)])
    subjects = np.asarray([0] * 4 + [1] * 4)
    labels = np.asarray([0, 0, 1, 1] * 2)
    scores = np.asarray([0.0, 1.0, 0.1, 0.9, 0.2, 0.8, 0.3, 0.7], dtype=np.float32)
    first, mapping = method.shuffle_csh_within_source_class(
        uids, subjects, labels, scores, seed=91)
    second, _ = method.shuffle_csh_within_source_class(
        uids, subjects, labels, scores, seed=91)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(np.sort(first), np.sort(scores))
    for row in mapping:
        assert row['subject'] == row['source_uid'][0]
        source_index = next(i for i, uid in enumerate(uids.tolist())
                            if tuple(uid) == tuple(row['source_uid']))
        destination_index = next(i for i, uid in enumerate(uids.tolist())
                                 if tuple(uid) == tuple(row['destination_uid']))
        assert labels[source_index] == labels[destination_index]


def test_ssc_is_identity_at_c_one_and_caps_negative_raw_targets():
    q = torch.tensor([[0.03, 0.97], [0.72, 0.28]], dtype=torch.float64)
    y = torch.tensor([0, 0])
    corrected, stats = method.ssc_correct_probabilities(
        q, torch.tensor([0.0, 1.0], dtype=torch.float64), y)
    assert stats['raw_negative_target_rows'] == 1
    assert stats['truncated_rows'] == 1
    assert stats['delta_max'] <= 0.03
    assert corrected[0, 0].item() == pytest.approx(1e-6)
    torch.testing.assert_close(corrected[1], q[1])
    assert torch.isfinite(corrected).all() and (corrected >= 0).all()
    torch.testing.assert_close(corrected.sum(1), torch.ones(2, dtype=q.dtype))


def test_ssc_uncapped_transfer_matches_the_fixed_probability_equation():
    q = torch.tensor([[0.8, 0.2]], dtype=torch.float64)
    corrected, stats = method.ssc_correct_probabilities(
        q, torch.tensor([0.5], dtype=torch.float64), torch.tensor([0]))
    torch.testing.assert_close(corrected, torch.tensor([[0.3, 0.7]], dtype=q.dtype))
    assert stats['truncated_rows'] == 0
    assert stats['argmax_flip_count'] == 1


def test_teacher_inference_does_not_change_parameters_or_batchnorm_state():
    teacher = nn.Sequential(nn.BatchNorm1d(3), nn.Linear(3, 2)).train()
    original = {key: value.clone() for key, value in teacher.state_dict().items()}
    output = method.frozen_teacher_forward(teacher, torch.randn(8, 3))
    assert output.shape == (8, 2)
    assert not teacher.training
    assert all(not parameter.requires_grad and parameter.grad is None
               for parameter in teacher.parameters())
    for key, value in teacher.state_dict().items():
        torch.testing.assert_close(value, original[key])


def test_training_partition_accepts_source_only_uids_and_rejects_leakage():
    train = np.asarray([[0, i] for i in range(4)])
    feedback = np.asarray([[1, i] for i in range(2)])
    target = np.asarray([[2, i] for i in range(2)])
    method.validate_training_partition(train, feedback, target, train[[2, 0, 3, 1]])
    with pytest.raises(ValueError, match='exactly equal'):
        method.validate_training_partition(train, feedback, target,
                                           np.vstack((train[:3], feedback[:1])))


@pytest.fixture(scope='module')
def ifnet_warmup_bundle():
    torch.manual_seed(12)
    backbone = IFNet(in_channels=3, samples=1000, num_classes=2, use_filter_bank=True)
    optimizer = torch.optim.AdamW(backbone.parameters(), lr=0.001, weight_decay=0.01,
                                  betas=(0.9, 0.999), eps=1e-8,
                                  amsgrad=False, foreach=False, fused=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
    x = torch.randn(4, 6, 1000)
    y = torch.tensor([0, 1, 0, 1])
    optimizer.zero_grad(set_to_none=True)
    backbone(x).sum().backward()
    optimizer.step()
    scheduler.step()
    bundle = {
        'student_config': {'lr': 0.001, 'weight_decay': 0.01, 'epochs': 100},
        'optimizer_defaults': {'student': {
            'betas': (0.9, 0.999), 'eps': 1e-8,
            'amsgrad': False, 'foreach': False, 'fused': False}},
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
    }
    return backbone, bundle, x, y


def test_three_ifnet_depths_optimizer_membership_and_backbone_gradients(ifnet_warmup_bundle):
    backbone, warmup, x, y = ifnet_warmup_bundle
    bank = method.IFNetHeadBank(backbone, 2, multihead=True, learned_w=True,
                                auxiliary_seed=2024)
    optimizer, scheduler = method.optimizer_from_warmup(bank, warmup)
    assert scheduler.state_dict()['last_epoch'] == warmup['scheduler']['last_epoch']
    optimizer_ids = {id(parameter) for group in optimizer.param_groups
                     for parameter in group['params']}
    assert all(id(parameter) in optimizer_ids for parameter in bank.parameters())
    torch.testing.assert_close(bank.weights(), torch.ones(3, 2))
    raw = bank(x)
    assert [tuple(item.shape) for item in raw] == [(4, 2), (4, 2), (4, 2)]
    assert bank.tap_shapes == {
        'stem.sconv': (4, 128, 1000),
        'stem.interFre': (4, 64, 1000),
        'deep_feature': (4, 512),
    }
    loss, parts = method.tscscd_loss(
        raw, y, torch.randn(4, 2), torch.full((4,), 0.5), ssc=True,
        weights=bank.weights(), use_regularizer=False)
    assert torch.isfinite(loss)
    assert parts['regularizer_shallow'].item() == 0
    assert parts['regularizer_deep'].item() == 0
    loss.backward()
    for parameter in (bank.backbone.stem.sconv.conv.weight,
                      bank.backbone.stem.tconv[0].conv.weight,
                      bank.backbone.fc.weight,
                      bank.shallow_head.weight,
                      bank.middle_head.weight,
                      bank.v):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.norm() > 0
    optimizer.step()


def test_bounded_w_starts_at_identity_and_regularizer_moves_shallow_up_deep_down():
    torch.manual_seed(21)
    bank = method.IFNetHeadBank(
        IFNet(in_channels=3, samples=1000, num_classes=2, use_filter_bank=True),
        2, multihead=True, learned_w=True, auxiliary_seed=31)
    initial = bank.weights().detach().clone()
    torch.testing.assert_close(initial, torch.ones_like(initial))
    optimizer = torch.optim.SGD([bank.v], lr=1.0)
    weights = bank.weights()
    regularizer_only = (-0.6 * weights[:-1].abs().sum(dim=1).mean() / 2
                        + 0.3 * weights[-1].abs().sum() / 2)
    regularizer_only.backward()
    optimizer.step()
    updated = bank.weights().detach()
    assert (updated > 0).all() and (updated < 2).all()
    assert updated[:-1].mean() > 1.0
    assert updated[-1].mean() < 1.0


def test_condition_mapping_and_full_objective_switches():
    expected = {
        'KD_SINGLE_MATCHED': (False, False, False, False),
        'SSC_SINGLE': (False, True, False, False),
        'KD_MULTIHEAD': (True, False, False, False),
        'SSC_MULTIHEAD_NO_REG': (True, True, True, False),
        'SSC_SSL_FULL': (True, True, True, True),
        'CSH_SHUFFLE_FULL': (True, True, True, True),
    }
    for condition, values in expected.items():
        actual = runner._condition_settings(condition)
        assert (actual['multihead'], actual['ssc'], actual['learned_w'],
                actual['regularizer']) == values

    torch.manual_seed(6)
    logits = [torch.randn(4, 2, requires_grad=True) for _ in range(3)]
    weights = torch.ones(3, 2, requires_grad=True)
    _, parts = method.tscscd_loss(
        logits, torch.tensor([0, 1, 0, 1]), torch.randn(4, 2),
        torch.full((4,), 0.6), ssc=True, weights=weights,
        use_regularizer=False)
    assert parts['regularizer_shallow'].item() == 0
    assert parts['regularizer_deep'].item() == 0
    full_loss, full_parts = method.tscscd_loss(
        logits, torch.tensor([0, 1, 0, 1]), torch.randn(4, 2),
        torch.full((4,), 0.6), ssc=True, weights=weights,
        use_regularizer=True)
    assert full_parts['regularizer_shallow'].item() == pytest.approx(1.0)
    assert full_parts['regularizer_deep'].item() == pytest.approx(1.0)
    assert torch.isfinite(full_loss)


def test_resume_restores_optimizer_scheduler_rng_and_fixed_score_identity(ifnet_warmup_bundle):
    _, warmup, _, _ = ifnet_warmup_bundle
    backbone = IFNet(in_channels=3, samples=1000, num_classes=2, use_filter_bank=True)
    bank = method.IFNetHeadBank(backbone, 2, multihead=True, learned_w=True,
                                auxiliary_seed=2024)
    optimizer, scheduler = method.optimizer_from_warmup(bank, warmup)
    assert optimizer.param_groups[0]['lr'] == pytest.approx(
        warmup['optimizer']['param_groups'][0]['lr'])
    assert scheduler.state_dict() == warmup['scheduler']
    assert len(optimizer.state) == len(warmup['optimizer']['state'])

    random.seed(18)
    np.random.seed(18)
    torch.manual_seed(18)
    rng = runner._capture_rng(torch.device('cpu'))
    expected = (random.random(), np.random.random(), torch.rand(2))
    runner._restore_rng(rng, torch.device('cpu'), 0)
    actual = (random.random(), np.random.random(), torch.rand(2))
    assert actual[:2] == expected[:2]
    torch.testing.assert_close(actual[2], expected[2])

    context = {
        'key': 'synthetic-fold',
        'split': {'train': {'uids': np.asarray([[0, 1], [0, 2]])}},
        'teacher_checkpoint_sha256': 'teacher-hash',
        'warmup': {'warmup_state_sha256': 'warmup-hash'},
        'schedule_sha256': 'schedule-hash',
    }
    base = {'resolved_config_sha256': 'base-config'}
    config = {'lambda_kd': 0.5}
    fingerprint = runner._run_fingerprint(
        context, 'SSC_SSL_FULL', 'c-hash', 'shuffle-hash', base, config, 99)
    assert fingerprint != runner._run_fingerprint(
        context, 'SSC_SSL_FULL', 'other-c-hash', 'shuffle-hash', base, config, 99)
    assert fingerprint != runner._run_fingerprint(
        context, 'SSC_SSL_FULL', 'c-hash', 'other-shuffle-hash', base, config, 99)


def test_multhead_prediction_uses_equal_probability_average():
    probabilities = torch.tensor([
        [[0.9, 0.1], [0.4, 0.6]],
        [[0.2, 0.8], [0.8, 0.2]],
        [[0.8, 0.2], [0.6, 0.4]],
    ])
    ensemble = method.ensemble_probabilities(probabilities)
    torch.testing.assert_close(ensemble, probabilities.mean(0))
    torch.testing.assert_close(ensemble.sum(1), torch.ones(2))
    assert ensemble.argmax(1).tolist() == [0, 0]
    assert probabilities.argmax(2).tolist() == [[0, 1], [1, 0], [0, 0]]


def test_completed_evaluation_reads_retained_reports_without_student_weights(tmp_path, monkeypatch):
    result_root = tmp_path / 'external_results'
    report_root = tmp_path / 'checkout_results'
    result_root.mkdir()
    report_root.mkdir()
    marker = {
        'status': 'complete',
        'target_evaluation_started_after_all_54_training_runs': True,
        'new_completed_runs': 54,
    }
    summary = {'status': 'complete', 'new_completed_student_runs': 54}
    (result_root / 'evaluation_complete.json').write_text(json.dumps(marker))
    (result_root / 'summary.json').write_text(json.dumps(summary))
    for name in (
        'metrics_by_subject.csv', 'paired_comparisons.csv', 'results.csv',
        'run_health.csv', 'prediction_class_counts.csv', 'inference_times.csv',
        'parameter_counts.csv', 'report.md',
    ):
        (result_root / name).write_text('retained')
    for name in ('metrics_by_subject.csv', 'paired_comparisons.csv',
                 'results.csv', 'summary.json', 'report.md'):
        (report_root / name).write_text('retained')
    monkeypatch.setattr(runner, 'RESULT_ROOT', result_root)
    monkeypatch.setattr(runner, 'REPORT_ROOT', report_root)
    monkeypatch.setattr(runner, 'WEIGHT_ROOT', tmp_path / 'pruned_weights')

    assert runner._read_completed_evaluation() == summary
    assert not runner.WEIGHT_ROOT.exists()


def test_completed_resume_skips_pruned_students_without_loading_training_inputs(tmp_path, monkeypatch):
    result_root = tmp_path / 'external_results'
    result_root.mkdir()
    folds = []
    for fold_index in range(9):
        target_subject = fold_index + 1
        feedback_subject = (fold_index + 1) % 9 + 1
        split_hash = f'{fold_index + 1:064x}'
        folds.append({
            'target_subject_id': target_subject,
            'feedback_subject_id': feedback_subject,
            'split_sha256': split_hash,
        })
        key = (f'target_{target_subject:02d}_feedback_{feedback_subject:02d}_seed_666_'
               f'{split_hash[:16]}')
        for condition in method.CONDITIONS:
            cell = result_root / 'folds' / key / condition
            cell.mkdir(parents=True)
            (cell / 'manifest.json').write_text(json.dumps({
                'status': 'complete', 'final_epoch': 100,
                'final_checkpoint_retained': False,
            }))
    (result_root / 'training_progress.json').write_text(json.dumps({
        'complete_formal_matrix': True,
    }))
    (result_root / 'controls_reuse_audit.json').write_text(json.dumps({
        'all_nine_folds': folds,
    }))
    monkeypatch.setattr(runner, 'RESULT_ROOT', result_root)
    monkeypatch.setattr(runner, 'WEIGHT_ROOT', tmp_path / 'pruned_weights')
    monkeypatch.setattr(runner, '_load_source',
                        lambda _device: pytest.fail('completed resume loaded training inputs'))

    rows = runner._run_training(
        runner.argparse.Namespace(resume=True, folds=None, conditions=None),
        {}, torch.device('cpu'))

    assert len(rows) == 9 * len(method.CONDITIONS)
    assert all(row['status'] == 'complete' and row['final_epoch'] == 100 for row in rows)
    assert not runner.WEIGHT_ROOT.exists()

