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
from collab.window_class_cam_kd import reparameterize_student_cam
from collab.temporal_cam import TemporalCAM


@pytest.mark.parametrize('architecture', ['ifnet', 'eegnet'])
@pytest.mark.parametrize('alpha', [0., .25, .5, .75, 1.])
def test_real_native_classifier_folding(architecture, alpha):
    from models.ifnet.ifnet import IFNet
    from models.eegnet.residual_eegnet import ResidualEEGNet
    torch.set_num_threads(1)
    torch.manual_seed(243)
    model = (IFNet(22, 1000, 4) if architecture == 'ifnet' else
             ResidualEEGNet(3, 1000, 2)).eval()
    classes = model.num_classes
    cam = TemporalCAM(model, architecture, classes).eval()
    # Deliberately exceed the IFNet cap in both heads: naive folding is wrong.
    with torch.no_grad():
        cam.readout.weight.mul_(3.)
        if architecture == 'ifnet':
            model.fc.weight.mul_(30.)
        classifier = model.fc if architecture == 'ifnet' else model.fc1
        classifier.bias.copy_(torch.linspace(-.4, .6, classes))
        cam.readout.bias.copy_(torch.linspace(.7, -.2, classes))
    original = {k: v.clone() for k, v in model.state_dict().items()}
    cam_state = {k: v.clone() for k, v in cam.state_dict().items()}
    rng = torch.get_rng_state().clone()
    folded = reparameterize_student_cam(model, cam, architecture, alpha)
    assert torch.equal(torch.get_rng_state(), rng)
    assert all(torch.equal(original[k], v) for k, v in model.state_dict().items())
    assert all(torch.equal(cam_state[k], v) for k, v in cam.state_dict().items())
    assert sum(p.numel() for p in folded.parameters()) == sum(p.numel() for p in model.parameters())
    assert list(folded.state_dict()) == list(model.state_dict())
    assert [type(m) for m in folded.modules()] == [type(m) for m in model.modules()]
    assert not any(isinstance(m, TemporalCAM) for m in folded.modules())
    assert all(not m._forward_hooks and not m._forward_pre_hooks and not m._backward_hooks
               for m in folded.modules())
    for batch in (1, 5):
        x = torch.randn(batch, 22 if architecture == 'ifnet' else 3, 1000)
        with torch.no_grad():
            main = model(x)
            auxiliary, _ = cam.take(batch)
            expected = (1. - alpha) * main + alpha * auxiliary
            actual = folded(x)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
        assert torch.equal(actual.argmax(-1), expected.argmax(-1))
    cam.close()
    # Native direct inference still works after the source CAM hook is deleted.
    with torch.no_grad():
        torch.testing.assert_close(folded(x), actual, atol=0, rtol=0)


def test_folding_rejects_training_unsupported_architecture_and_invalid_alpha():
    from models.eegnet.residual_eegnet import ResidualEEGNet
    model = ResidualEEGNet(3, 1000, 2)
    cam = TemporalCAM(model, 'eegnet', 2)
    with pytest.raises(ValueError, match='eval'):
        reparameterize_student_cam(model, cam, 'eegnet')
    model.eval()
    for alpha in (-.1, 1.1, float('nan')):
        with pytest.raises(ValueError, match='alpha'):
            reparameterize_student_cam(model, cam, 'eegnet', alpha)
    with pytest.raises(ValueError, match='only IFNet and EEGNet'):
        reparameterize_student_cam(model, cam, 'cbramod')
    cam.close()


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
    from experiments.bidir.protocol_utils import ramp as _ramp
    main, cam = torch.tensor(1., requires_grad=True), torch.tensor(2., requires_grad=True)
    kd = torch.tensor(3., requires_grad=True)
    loss = student_objective(main, cam, kd, 0.)
    loss.backward()
    assert kd.grad is None and float(loss) == 3.
    assert [_ramp(e, 10, 10) for e in (1, 10, 11, 20, 100)] == [0., 0., .1, 1., 1.]


@pytest.mark.parametrize('architecture', ['ifnet', 'eegnet'])
@pytest.mark.parametrize('kd_weight', [0.0, 0.5])
def test_zero_cam_weight_head_receives_exclusively_wcc_gradient(architecture, kd_weight):
    from experiments.bidir.run_window_class_cam_kd import student_objective
    from models.ifnet.ifnet import IFNet
    from models.eegnet.residual_eegnet import ResidualEEGNet
    torch.set_num_threads(1)
    torch.manual_seed(910007)
    model = IFNet(22, 1000, 4) if architecture == 'ifnet' else ResidualEEGNet(3, 1000, 2)
    cam = TemporalCAM(model, architecture, model.num_classes)
    try:
        parameters = tuple(cam.parameters())
        optimizer = torch.optim.AdamW(list(model.parameters()) + list(parameters), lr=.01, weight_decay=.1)
        assert all(any(p is v for g in optimizer.param_groups for v in g['params']) for p in parameters)
        z = model(torch.randn(5, 22 if architecture == 'ifnet' else 3, 1000))
        cam_logits, maps = cam.take(5)
        labels = torch.arange(5) % model.num_classes
        main, cam_ce = F.cross_entropy(z, labels), F.cross_entropy(cam_logits, labels)
        teacher = (torch.randn(5, model.num_classes, 4) * 3).requires_grad_()
        kd, _ = WindowClassCAMKDLoss()(teacher, maps)
        expected = (torch.autograd.grad(kd_weight * kd, parameters, retain_graph=True)
                    if kd_weight else [None] * len(parameters))
        loss = student_objective(main, cam_ce, kd, kd_weight, cam_weight=0.0)
        torch.testing.assert_close(loss, main if kd_weight == 0 else main + kd_weight * kd, atol=0, rtol=0)
        before = [p.detach().clone() for p in parameters]
        loss.backward()
        assert teacher.grad is None
        for p, target in zip(parameters, expected):
            if target is None:
                assert p.grad is None  # no AdamW decay/moment update during warmup
            else:
                torch.testing.assert_close(p.grad, target, atol=0, rtol=0)
                assert p.grad.abs().sum() > 0
        optimizer.step()
        assert all(torch.equal(p, b) for p, b in zip(parameters, before)) == (kd_weight == 0)
    finally:
        cam.close()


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


@pytest.mark.parametrize('epoch,expected', [
    (1, 0.), (5, 0.), (10, .125), (15, .25), (20, .25), (35, .25),
    (48, .125 * (1 + math.cos(math.pi * 13 / 25))), (60, 0.), (100, 0.),
])
def test_v2_trapezoid_cosine_schedule(epoch, expected):
    from experiments.bidir.run_window_class_cam_kd import effective_kd_weight
    assert effective_kd_weight(epoch, .25, 5, 10, 35, 60) == pytest.approx(expected)


@pytest.mark.parametrize('warmup,ramp', [(10, 10), (5, 0), (0, 10)])
def test_schedule_none_endpoints_preserves_v1_exactly(warmup, ramp):
    from experiments.bidir.run_window_class_cam_kd import effective_kd_weight
    from experiments.bidir.protocol_utils import ramp as _ramp
    for epoch in range(1, 101):
        assert effective_kd_weight(epoch, .5, warmup, ramp, hold_end_epoch=None) == .5 * _ramp(epoch, warmup, ramp)


@pytest.mark.parametrize('hold,decay', [(35, None), (None, 60), (14, 60), (35, 35), (35, 34)])
def test_schedule_rejects_partial_or_misordered_endpoints(hold, decay):
    from experiments.bidir.run_window_class_cam_kd import effective_kd_weight
    with pytest.raises(ValueError):
        effective_kd_weight(20, .25, 5, 10, hold, decay)


def test_decayed_objective_has_exactly_zero_late_kd_gradient():
    from experiments.bidir.run_window_class_cam_kd import effective_kd_weight, student_objective
    for epoch in (60, 61, 100):
        main, cam, kd = (torch.tensor(v, requires_grad=True) for v in (1., 2., 3.))
        student_objective(main, cam, kd, effective_kd_weight(epoch, .25, 5, 10, 35, 60)).backward()
        assert main.grad == cam.grad == 1.
        assert kd.grad is None


@pytest.mark.parametrize('recipe', ['v1', 'v2_decayed', 'no_cam'])
def test_runner_cli_wires_frozen_schedule(tmp_path, monkeypatch, recipe):
    import json
    import sys
    from experiments.bidir import run_window_class_cam_kd as runner
    from experiments.bidir import window_class_cam_kd_protocol as v1
    from experiments.bidir import window_class_cam_kd_v2_protocol as v2
    from experiments.bidir import wcc_no_cam_protocol as no_cam
    p = {'v1': v1, 'v2_decayed': v2, 'no_cam': no_cam}[recipe]
    spec = p.job('cbramod_ifnet', 'BNCI2014001', 'window_cam_kd', 0, 666)
    (tmp_path / 'job.json').write_text(json.dumps(spec))
    (tmp_path / 'frozen.json').write_text('{}')
    module = dict(kd_weight=.5, temperature=4., warmup_epochs=10, ramp_epochs=10,
                  cam_weight=0. if recipe == 'no_cam' else 1.)
    if recipe == 'v2_decayed':
        module.update(kd_weight=.25, warmup_epochs=5, hold_end_epoch=35, decay_end_epoch=60)
    monkeypatch.setattr(p, 'ROOT', tmp_path)
    monkeypatch.setattr(p, 'expected_module', lambda frozen, spec: module)
    monkeypatch.setattr(runner, 'require_external_output', lambda path: path)
    argv = ['worker', '--folder', str(tmp_path), '--gpu', '2']
    if recipe == 'v2_decayed':
        argv += ['--recipe', recipe, '--hold-end-epoch', '35', '--decay-end-epoch', '60']
    elif recipe == 'no_cam':
        argv += ['--recipe', recipe, '--cam-weight', '0.0']
    monkeypatch.setattr(sys, 'argv', argv)
    with patch.object(runner, 'run_job') as run:
        runner.main()
    assert run.call_args.args == ('cbramod_ifnet', 'BNCI2014001', 0, 666, 2, tmp_path)
    assert run.call_args.kwargs == dict(target_mode='window_cam_kd', recipe=recipe,
        **{k: module.get(k) for k in ('kd_weight', 'temperature', 'warmup_epochs', 'ramp_epochs',
                                    'hold_end_epoch', 'decay_end_epoch', 'cam_weight')})


def test_v2_grid_and_identical_schedule_for_all_pairs():
    from experiments.bidir import window_class_cam_kd_v2_protocol as p
    from experiments.bidir import fixed_fewshot as f
    specs = p.all_jobs()
    assert len(specs) == len({tuple(s.items()) for s in specs}) == 243
    parameters = f.parameter_yaml(p.PARAMETERS)
    for spec in specs:
        module = parameters[spec['dataset']][spec['pair']][spec['arm']]['module']
        assert (module['kd_weight'], module['temperature'], module['warmup_epochs'], module['ramp_epochs'],
                module['hold_end_epoch'], module['decay_end_epoch']) == (.25, 4., 5, 10, 35, 60)
        assert module['cam_weight'] == 1. and module['cam_head_seed_offset'] == 910007


def test_v2_report_cannot_export_an_incomplete_grid(tmp_path):
    from experiments.bidir import report_window_class_cam_kd_v2 as report
    from experiments.bidir import window_class_cam_kd_v2_protocol as p
    destination = tmp_path / 'final_reports'
    with patch.object(p, 'verify_frozen'), patch.object(p, 'validate_job', return_value=False), \
            patch.object(p, 'REPORT', destination):
        with pytest.raises(ValueError, match='requires all 243 jobs; missing 243'):
            report.report({})
    assert not destination.exists()


def test_v2_report_retention_requires_each_strictly_positive_lower_ci():
    from experiments.bidir.report_window_class_cam_kd_v2 import retention_decision, REQUIRED
    contrasts = {'vs_' + key: {'accuracy': {'ci95': [.01, 1.]}} for key in REQUIRED}
    assert retention_decision(contrasts)['supported']
    for key in REQUIRED:
        contrasts['vs_' + key]['accuracy']['ci95'][0] = 0.
        assert not retention_decision(contrasts)['supported']
        contrasts['vs_' + key]['accuracy']['ci95'][0] = .01


def test_v2_diagnostic_weight_ratio_and_missing_epoch35():
    from experiments.bidir.report_window_class_cam_kd_v2 import aggregate_diagnostics
    result = aggregate_diagnostics([dict(diagnostics=[dict(epoch=100, effective_weight=0.,
        auxiliary_to_main_ratio=0., kd_loss=4., shuffled_loss=6., mean_gate=.99,
        teacher_probe_acc=100., grad_cosine=None)])])
    assert result['100']['effective_weight'] == result['100']['kd_to_main_ratio'] == 0.
    assert result['100']['grad_cosine'] is None and result['100']['grad_cosine_n'] == 0
    assert result['35']['batches'] == 0 and result['35']['effective_weight'] is None


def test_v2_complete_report_includes_all_pairs_subjects_and_verdicts(tmp_path, monkeypatch):
    import json
    from experiments.bidir import report_window_class_cam_kd_v2 as report
    from experiments.bidir import window_class_cam_kd_v2_protocol as p
    from experiments.bidir import window_class_cam_kd_protocol as old
    from experiments.bidir.run_window_class_cam_kd import effective_kd_weight
    destination = tmp_path / 'synthetic_reports'
    artifact = tmp_path / 'artifacts'
    artifact.mkdir()
    monkeypatch.setattr(p, 'ROOT', artifact)
    monkeypatch.setattr(p, 'REPORT', destination)
    monkeypatch.setattr(p, 'verify_frozen', lambda frozen, **kwargs: None)
    monkeypatch.setattr(p, 'verify_retained_v1', lambda frozen: {'passed': True, 'rows': []})
    monkeypatch.setattr(p, 'validate_job', lambda frozen, spec: True)
    monkeypatch.setattr(old, 'validate_job', lambda frozen, spec: True)
    monkeypatch.setattr(old, 'read', lambda path: {})
    monkeypatch.setattr(report, 'require_report_output', lambda path: path)
    monkeypatch.setattr(report, 'audit_resources', lambda specs: dict(
        max_local_workers_at_launch=4, max_shared_workers_at_launch=4,
        minimum_selected_free_mb=20000, poll_seconds=10))
    monkeypatch.setattr(p, 'source_record', lambda path: dict(path=str(path)))

    def baseline(frozen, pair, dataset, kind):
        return [dict(subject=s, seed=z, teacher=dict(accuracy=75., balanced_accuracy=75.),
            student=dict(accuracy=60., balanced_accuracy=60., cam_aux_accuracy=None,
                         avg_head_accuracy=None, window_accuracy=None),
            student_source=dict(path='synthetic-baseline')) for s in range(9) for z in p.SEEDS]

    def document(spec, historical=False):
        teacher, student = spec['pair'].split('_')
        diagnostics = [dict(epoch=e, effective_weight=.5 if historical else effective_kd_weight(e, .25, 5, 10, 35, 60),
            kd_loss=1., shuffled_loss=2., mean_gate=.9, teacher_probe_acc=99., grad_cosine=None,
            auxiliary_to_main_ratio=1. if historical or e < 60 else 0.)
            for e in ((1, 10, 20, 50, 100) if historical else report.EPOCHS)]
        accuracy = 65. if spec['arm'] == 'window_cam_kd' and not historical else 60.
        return dict(pair=spec['pair'], subject=spec['subject'], seed=spec['seed'], wall_seconds=1.,
            models={teacher: dict(accuracy=75., balanced_accuracy=75.),
                    student: dict(accuracy=accuracy, balanced_accuracy=accuracy, cam_aux_accuracy=accuracy,
                                  avg_head_accuracy=accuracy, window_accuracy=[accuracy]*4)}, diagnostics=diagnostics)

    monkeypatch.setattr(report, 'baseline_rows', baseline)
    monkeypatch.setattr(p, 'validate_result', lambda frozen, spec: document(spec))
    monkeypatch.setattr(old, 'validate_result', lambda frozen, spec: document(spec, True))
    summary = report.report({})
    assert summary['complete_jobs'] == 243 and len(summary['pairs']) == 3
    assert {v.name for v in destination.iterdir()} == {'summary.json', 'summary.csv', 'report.md'}
    assert json.loads((destination / 'summary.json').read_text())['resources']['training_worker_seconds'] == 243.
    for pair in summary['pairs'].values():
        assert len(pair['methods']) == 6 and pair['verdict']['supported']
        assert pair['paired']['vs_CE']['accuracy']['subject_deltas'] == [5.]*9
        assert pair['mechanism']['late_runs'] == 27 and pair['mechanism']['late_transfer_zero_all_runs']


def test_no_cam_fixed_grid_and_only_declared_parameter_changes():
    from experiments.bidir import wcc_no_cam_protocol as p
    from experiments.bidir import window_class_cam_kd_protocol as old
    from experiments.bidir import fixed_fewshot as f
    specs = p.all_jobs()
    assert len(specs) == len({str(s) for s in specs}) == 81
    fresh = dict(parameters=f.parameter_yaml(p.PARAMETERS))
    original = dict(parameters=f.parameter_yaml(old.PARAMETERS))
    for spec in specs:
        expected = dict(old.entry_for(original, spec))
        expected['module'] = dict(expected['module'], cam_weight=0.0)
        assert p.entry_for(fresh, spec) == expected
    with pytest.raises(ValueError):
        p.job(*p.CASES[0], 'window_cam_kd', 0, 666, True)


def test_no_cam_report_refuses_incomplete_grid(tmp_path, monkeypatch):
    from experiments.bidir import wcc_no_cam_protocol as p
    from experiments.bidir import report_wcc_no_cam as report
    destination = tmp_path / 'final'
    monkeypatch.setattr(p, 'REPORT', destination)
    monkeypatch.setattr(p, 'verify_frozen', lambda frozen, **kwargs: None)
    monkeypatch.setattr(p, 'validate_job', lambda frozen, spec: False)
    with pytest.raises(ValueError, match='requires all 81 jobs; missing 81'):
        report.report({})
    assert not destination.exists()


def test_no_cam_decision_is_endpoint_specific_and_strict():
    from experiments.bidir.report_wcc_no_cam import decision
    assert decision(dict(ci95=[.01, 1.])) == 'remove CAM_CE'
    assert decision(dict(ci95=[-1., -.01])) == 'keep CAM_CE'
    assert decision(dict(ci95=[0., 1.])).startswith('inconclusive')
    assert decision(dict(ci95=[-1., 0.])).startswith('inconclusive')
