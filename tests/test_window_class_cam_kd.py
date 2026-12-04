"""Numerical, gradient, spatial-axis, RNG and causal-control WCC contracts."""
import math
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from collab.window_class_cam_kd import DetachedSpatialCAMProbe, WindowClassCAMKDLoss, TARGET_MODES


class Teacher(nn.Module):
    def __init__(self, architecture='cbramod'):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.))
        if architecture == 'cbramod':
            self.backbone = nn.Identity()
            self.clshead = nn.Linear(2 * 4 * 200, 3)
        else:
            self.transformer = nn.Identity()
            self.clshead = nn.Linear(8, 3)
        self.architecture = architecture

    def forward(self, x):
        if self.architecture == 'cbramod':
            return self.clshead(self.backbone(x * self.scale).flatten(1))
        return self.clshead(self.transformer(x * self.scale).mean(1))


@pytest.mark.parametrize('arch,shape,channels', [('cbramod', (5, 2, 4, 200), 400), ('mirepnet', (5, 61, 8), 8)])
def test_probe_shape_detachment_and_rng(arch, shape, channels):
    model = Teacher(arch)
    state = torch.get_rng_state().clone()
    probe = DetachedSpatialCAMProbe(model, arch, 3, 2, 123)
    assert torch.equal(torch.get_rng_state(), state)
    assert probe.readout.in_channels == channels
    assert len(list(probe.parameters())) == 2
    x = torch.randn(shape, requires_grad=True)
    logits = model(x)
    ce = F.cross_entropy(logits, torch.tensor([0, 1, 2, 0, 1]))
    expected = torch.autograd.grad(ce, tuple(model.parameters()), retain_graph=True)
    p_logits, maps = probe.take(5)
    assert maps.shape == (5, 3, 4 if arch == 'cbramod' else 61)
    assert torch.equal(p_logits, maps.mean(-1))
    F.cross_entropy(p_logits, torch.tensor([0, 1, 2, 0, 1])).backward()
    assert x.grad is None
    assert all(v.grad is None for v in model.parameters())
    assert probe.readout.weight.grad.abs().sum() > 0
    ce.backward()
    for value, reference in zip(model.parameters(), expected):
        torch.testing.assert_close(value.grad, reference, rtol=0, atol=0)
    probe.close()
    with pytest.raises(ValueError): probe.take(5)


def test_cbramod_preserves_antisymmetric_spatial_signal():
    model = Teacher()
    probe = DetachedSpatialCAMProbe(model, 'cbramod', 3, 2, 123)
    with torch.no_grad():
        probe.readout.weight.zero_(); probe.readout.bias.zero_()
        probe.readout.weight[0, 0, 0] = 1
        probe.readout.weight[0, 200, 0] = -1
    x = torch.zeros(1, 2, 4, 200)
    x[:, 0] = 1; x[:, 1] = -1
    model(x)
    _, maps = probe.take(1)
    torch.testing.assert_close(maps[:, 0], torch.full((1, 4), 2.))
    probe.close()


def manual(t, s, temp, gate=True):
    t, s = F.adaptive_avg_pool1d(t.detach(), 4), F.adaptive_avg_pool1d(s, 4)
    p, p1 = (t / temp).softmax(1), t.softmax(1)
    h = -(p1 * p1.clamp_min(1e-12).log()).sum(1)
    g = (1 - h / math.log(t.shape[1])).clamp(0, 1) if gate else torch.ones_like(h)
    kl = (p * (p.clamp_min(1e-12).log() - (s / temp).log_softmax(1))).sum(1) * temp**2
    return (g * kl).sum() / (g.sum() + 1e-8)


@pytest.mark.parametrize('classes', [2, 4])
@pytest.mark.parametrize('gate', [True, False])
def test_exact_weighted_class_axis_formula(classes, gate):
    torch.manual_seed(22)
    teacher = torch.randn(5, classes, 61, requires_grad=True)
    student = torch.randn(5, classes, 31, requires_grad=True)
    loss, diag = WindowClassCAMKDLoss(use_entropy_gate=gate)(teacher, student)
    torch.testing.assert_close(loss, manual(teacher, student, 4., gate))
    loss.backward()
    assert teacher.grad is None
    assert student.grad.abs().sum() > 0
    assert len(diag['window_kl_per_bin']) == 4
    assert 0 <= diag['mean_gate'] <= 1
    assert all(math.isfinite(v) for v in diag['window_kl_per_bin'])


def test_class_constant_over_time_does_not_collapse_to_uniform():
    t = torch.tensor([[[8.] * 4, [-8.] * 4]])
    s = -t.clone().requires_grad_()
    loss, _ = WindowClassCAMKDLoss()(t, s)
    assert loss > 10  # A time-axis softmax would incorrectly give zero here.


def test_zero_entropy_gate_is_finite_zero():
    s = torch.randn(3, 2, 31, requires_grad=True)
    loss, diag = WindowClassCAMKDLoss()(torch.zeros(3, 2, 4), s)
    assert loss == 0 and diag['mean_gate'] == 0
    loss.backward()
    assert torch.isfinite(s.grad).all() and torch.count_nonzero(s.grad) == 0


def test_shuffled_windows_roll_gate_together():
    t = torch.tensor([[[12.] * 4, [-12.] * 4], [[.1] * 4, [-.1] * 4], [[-2.] * 4, [2.] * 4]])
    s = torch.randn(3, 2, 13)
    shuffled, diag = WindowClassCAMKDLoss(target_mode='shuffled_window_kd')(t, s)
    expected, _ = WindowClassCAMKDLoss()(t.roll(1, 0), s)
    torch.testing.assert_close(shuffled, expected)
    assert float(shuffled) == pytest.approx(diag['shuffled_loss'])


def test_trial_broadcast_uses_untouched_main_logits():
    z = torch.randn(5, 3, requires_grad=True)
    s = torch.randn(5, 3, 21, requires_grad=True)
    loss, _ = WindowClassCAMKDLoss(target_mode='trial_to_window_kd')(None, s, teacher_logits=z)
    torch.testing.assert_close(loss, manual(z.unsqueeze(-1).expand(-1, -1, 4), s, 4.))
    loss.backward()
    assert z.grad is None and s.grad.abs().sum() > 0
    with pytest.raises(ValueError): WindowClassCAMKDLoss(target_mode='trial_to_window_kd')(None, s)


def test_uniform_is_teacher_free_with_unit_gate():
    s = torch.randn(5, 3, 21, requires_grad=True)
    criterion = WindowClassCAMKDLoss(target_mode='uniform_smooth')
    a, diag = criterion(None, s)
    b, _ = criterion(torch.randn(5, 3, 61) * 100, s)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(a, manual(torch.zeros(5, 3, 4), s, 4., False))
    assert diag['mean_gate'] == 1.
    assert diag['real_loss'] == diag['shuffled_loss']


def test_zero_weight_objective_and_default_ramp():
    from experiments.bidir.run_window_class_cam_kd import student_objective
    from experiments.bidir.run_multiblock_temporal_attn import _ramp
    main, cam = torch.tensor(1., requires_grad=True), torch.tensor(2., requires_grad=True)
    kd = torch.tensor(3., requires_grad=True)
    loss = student_objective(main, cam, kd, 0.)
    loss.backward()
    assert kd.grad is None and float(loss) == 3.
    assert [_ramp(e, 10, 10) for e in (1, 10, 11, 20, 100)] == [0., 0., .1, 1., 1.]


def test_manifest_size_and_parity_pairs():
    from experiments.bidir import window_class_cam_kd_protocol as p
    jobs = p.all_jobs()
    assert len(jobs) == 324
    assert len({tuple(j.items()) for j in jobs}) == 324
    assert len(p.parity_jobs()) == 3
    assert all(j['subject'] == 0 and j['seed'] == 666 and j['parity'] for j in p.parity_jobs())


def test_invalid_shapes_and_modes_fail():
    with pytest.raises(ValueError): WindowClassCAMKDLoss(temperature=0)
    with pytest.raises(ValueError): WindowClassCAMKDLoss(target_mode='time_axis')
    with pytest.raises(ValueError): WindowClassCAMKDLoss()(torch.randn(2, 3, 4), torch.randn(2, 2, 4))


def report_rows(deltas, seeds=(666, 667, 668)):
    return [dict(subject=s, seed=z, student=dict(accuracy=50 + deltas[s] + (z - 667)*.5))
            for s in range(9) for z in seeds]


def test_paired_ci_uses_seed_averaged_subjects_and_rejects_missing_seeds():
    from experiments.bidir.report_window_class_cam_kd import paired
    shifts = list(range(-4, 5))
    result = paired(report_rows(shifts), report_rows([0] * 9))
    margin = 2.306004 * np.std(shifts, ddof=1) / 3
    assert result['subject_deltas'] == shifts
    assert result['ci95'] == pytest.approx([-margin, margin])
    assert (result['pos'], result['zero'], result['neg']) == (4, 1, 4)
    with pytest.raises(ValueError): paired(report_rows(shifts, (666, 667)), report_rows([0] * 9))
    duplicated = report_rows(shifts); duplicated[-1] = duplicated[-2]
    with pytest.raises(ValueError): paired(duplicated, report_rows([0] * 9))


def test_report_requires_all_324_jobs_before_export(tmp_path):
    from experiments.bidir import report_window_class_cam_kd as report
    from experiments.bidir import window_class_cam_kd_protocol as p
    destination = tmp_path / 'final_reports'
    with patch.object(p, 'verify_frozen'), patch.object(p, 'verify_parity', return_value={'passed':True}), \
            patch.object(p, 'validate_job', return_value=False), patch.object(p, 'REPORT', destination):
        with pytest.raises(ValueError, match='requires all 324 jobs; missing 324'):
            report.report({})
    assert not destination.exists()


def test_diagnostic_zero_and_missing_are_distinguished():
    from experiments.bidir.report_window_class_cam_kd import aggregate_diagnostics
    values = aggregate_diagnostics([dict(diagnostics=[dict(epoch=10, kd_loss=0., grad_cosine=None,
                auxiliary_to_main_ratio=0., mean_gate=.4)])])
    assert values['10']['kd_loss'] == 0.
    assert values['10']['grad_cosine'] is None
    assert values['20']['kd_loss'] is None and values['20']['batches'] == 0
