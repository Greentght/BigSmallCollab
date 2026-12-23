"""WCC-Final geometry, exact folding, original-provenance reuse and report gates."""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'

import copy
from pathlib import Path
import numpy as np
import pytest
import torch
from torch.nn import functional as F

from collab.wcc_final_adfcnn import (adfcnn_branch_alignment, BranchAlignedADFReceiver,
    fold_branch_aligned_adfcnn, audit_adfcnn_attention_locality)
from models.adfcnn.adfcnn import ADFCNN_Net
from experiments.bidir import wcc_final_protocol as p
from experiments.bidir import report_wcc_final as report
from experiments.bidir import queue_wcc_final as queue

torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)


def test_retained_mirepnet_cache_rejects_content_corruption(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from experiments.bidir import wcc_final_preprocessing as prep
    monkeypatch.setattr(prep, 'DATA_CACHE_ROOT', tmp_path)
    monkeypatch.setattr(prep, 'require_external_output', lambda path: Path(path))
    split = dict(x_cal_raw=np.zeros((2, 3, 1000), np.float32),
                 x_test_raw=np.ones((1, 3, 1000), np.float32))
    adapter = SimpleNamespace(cfg=dict(dataset_name='BNCI2014004', skip_preprocess=True))
    request = prep._mirepnet_request('BNCI2014004', split, adapter)
    directory = tmp_path / 'wcc-final/model_inputs' / prep.MIREPNET_VERSION / prep.f.digest(request)
    directory.mkdir(parents=True)
    cal, test = np.zeros((2, 45, 1000), np.float32), np.ones((1, 45, 1000), np.float32)
    output = directory / 'model_inputs.npz'
    np.savez(output, cal=cal, test=test)
    prep.f.write_json(directory / 'manifest.json', dict(request=request, packages=prep.REFERENCE_PACKAGES,
                      CPU_threads=1, interop_threads=1, dataloader_workers=0, effective_nice=10,
                      input_file_sha256=prep.f.sha(output), cal_input_sha256=prep.f.array_sha(cal),
                      test_input_sha256=prep.f.array_sha(test), ea_sha256='fixture'))
    actual_cal, actual_test, details = prep.retained_mirepnet_inputs('BNCI2014004', split, adapter)
    assert np.array_equal(actual_cal.numpy(), cal) and np.array_equal(actual_test.numpy(), test)
    assert details['fit_trials'] == 'calibration_only'
    # Appended ZIP bytes are accepted by NumPy; the manifest must still reject them.
    with output.open('ab') as stream:
        stream.write(b'corrupted-cache-content')
    with pytest.raises(ValueError, match='cache manifest/resource/content mismatch'):
        prep.retained_mirepnet_inputs('BNCI2014004', split, adapter)


@pytest.mark.parametrize('samples', [500, 750, 1000, 1125])
@pytest.mark.parametrize('steps', [1, 4, 7])
def test_branch_geometry(samples, steps):
    model = ADFCNN_Net(3, samples, 2).eval()
    g = adfcnn_branch_alignment(model, samples, steps)
    assert (g['L1'], g['L2']) == ((samples - 32) // 32 + 1, (samples - 75) // 25 + 1)
    assert g['L1'] + g['L2'] == model.time_out
    for branch in (1, 2):
        span, a = g[f'spans{branch}'], g[f'A{branch}']
        overlap = (torch.minimum(span[None, :, 1], g['windows'][1:, None]) -
                   torch.maximum(span[None, :, 0], g['windows'][:-1, None])).clamp_min(0)
        assert torch.equal(a, (overlap / overlap.sum(1, keepdim=True)).float())
        assert (a >= 0).all() and torch.allclose(a.sum(1), torch.ones(steps), atol=1e-6, rtol=0)
    assert g['cross_branch_leakage'] == 0
    assert torch.count_nonzero(g['block_alignment'][:steps, g['L1']:]) == 0
    assert torch.count_nonzero(g['block_alignment'][steps:, :g['L1']]) == 0
    assert g['c'].sum().item() == pytest.approx(1, abs=1e-6)
    if samples == 1000:
        assert (g['L1'], g['L2']) == (31, 38)
        assert g['spans1'][0].tolist() == [0, 32]
        assert g['spans1'][-1].tolist() == [960, 992]
        assert g['spans2'][0].tolist() == [0, 75]
        assert g['spans2'][-1].tolist() == [925, 1000]


def test_dynamic_pools_and_empty_row_rejection():
    model = ADFCNN_Net(3, 1000, 2).eval()
    model.backbone.spatial_1[7] = torch.nn.AvgPool2d((1, 40), stride=40)
    with pytest.raises(ValueError, match='lengths'):
        adfcnn_branch_alignment(model, 1000)
    model.time_out = 25 + 38
    model.classifier[0] = torch.nn.Conv2d(8, 2, (1, model.time_out))
    g = adfcnn_branch_alignment(model, 1000)
    assert g['L1'] == 25
    # The last 8 samples of native branch 1 are uncovered; very fine windows fail.
    native = ADFCNN_Net(3, 1000, 2).eval()
    with pytest.raises(ValueError, match='Empty'):
        adfcnn_branch_alignment(native, 1000, 1000)


@pytest.mark.parametrize('trained', [False, True])
@pytest.mark.parametrize('channels,classes', [(3, 2), (22, 4), (13, 2), (16, 2)])
@pytest.mark.parametrize('alpha', [0., .5, 1.])
def test_exact_fold_random_and_trained(trained, channels, classes, alpha):
    torch.manual_seed(67)
    model = ADFCNN_Net(channels, 1000, classes)
    rng = torch.get_rng_state().clone()
    head = BranchAlignedADFReceiver(model, classes, 77, 1000)
    assert torch.equal(rng, torch.get_rng_state())
    if trained:
        optimizer = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=.001)
        for step in range(3):
            optimizer.zero_grad(set_to_none=True)
            x = torch.randn(3, channels, 1000)
            main = model(x)
            auxiliary, _ = head.take(len(x))
            labels = torch.arange(3) % classes
            (F.cross_entropy(main, labels) + .5 * F.cross_entropy(auxiliary, labels)).backward()
            optimizer.step()
    model.eval(); head.eval()
    x = torch.randn(3, channels, 1000)
    with torch.no_grad():
        model(x)  # Materialize max-norm.
        raw = []
        handle = model.classifier[0].register_forward_hook(lambda m, a, z: raw.append((a[0].clone(), z.flatten(1).clone())))
        native = model(x)
        aux, maps = head.take(3)
        assert maps.shape == (3, classes, 4)
        assert torch.equal(aux, maps.mean(-1))
        feat, logits = raw[-1]
        folded_aux = F.conv2d(feat, head.readout.weight[:, :, 0, None, None] * head.c[None, None, None, :], head.readout.bias).flatten(1)
        assert (aux - folded_aux).abs().max() < 1e-5
        snapshot = {k: v.clone() for k, v in model.state_dict().items()}
        head_snapshot = {k: v.clone() for k, v in head.state_dict().items()}
        handles = len(model.classifier[0]._forward_pre_hooks), len(model.classifier[0]._forward_hooks)
        merged = fold_branch_aligned_adfcnn(model, head, alpha)
        expected = F.log_softmax((1 - alpha) * logits + alpha * maps.mean(-1), 1)
        assert (merged(x) - expected).abs().max() < 1e-5
        assert torch.equal(merged(x).argmax(1), expected.argmax(1))
        assert all(torch.equal(v, model.state_dict()[k]) for k, v in snapshot.items())
        assert all(torch.equal(v, head.state_dict()[k]) for k, v in head_snapshot.items())
        assert handles == (len(model.classifier[0]._forward_pre_hooks), len(model.classifier[0]._forward_hooks))
        assert all(not m._forward_hooks and not m._forward_pre_hooks and not m._backward_hooks for m in merged.modules())
        assert [type(m) for m in merged.modules()] == [type(m) for m in model.modules()]
        assert [(k, v.shape) for k, v in merged.state_dict().items()] == [(k, v.shape) for k, v in model.state_dict().items()]
        assert sum(v.numel() for v in merged.parameters()) == sum(v.numel() for v in model.parameters())
        assert isinstance(merged.classifier[1], torch.nn.LogSoftmax)
        handle.remove()
    head.close()


def test_no_cross_branch_reindexing_and_capture_contract():
    model = ADFCNN_Net(3, 1000, 2)
    head = BranchAlignedADFReceiver(model, 2, 7, 1000)
    value = torch.cat((torch.ones(2, 8, 1, 31), 3 * torch.ones(2, 8, 1, 38)), -1)
    head._capture(None, (value,))
    actual, maps = head.take(2)
    expected = head.readout(torch.full((2, 8, 4), 2.))
    assert torch.allclose(maps, expected, atol=1e-6)
    with pytest.raises(ValueError):
        head.take(2)
    head.close()


@pytest.mark.parametrize('alpha', [-1., 1.1, float('nan')])
def test_fold_contract(alpha):
    model = ADFCNN_Net(3, 1000, 2).eval()
    head = BranchAlignedADFReceiver(model, 2, 7, 1000).eval()
    with pytest.raises(ValueError):
        fold_branch_aligned_adfcnn(model, head, alpha)
    head.close()


def test_eval_and_matching_head_required():
    model = ADFCNN_Net(3, 1000, 2)
    head = BranchAlignedADFReceiver(model, 2, 7, 1000)
    with pytest.raises(ValueError):
        fold_branch_aligned_adfcnn(model, head)
    model.eval(); head.eval()
    with pytest.raises(ValueError):
        fold_branch_aligned_adfcnn(copy.deepcopy(model), head)
    head.close()


def test_zero_kd_preserves_native_gradient_step():
    from collab.direct_fc_kd import student_objective
    model = ADFCNN_Net(3, 1000, 2)
    reference = copy.deepcopy(model)
    head = BranchAlignedADFReceiver(model, 2, 7, 1000)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=.001)
    refopt = torch.optim.AdamW(reference.parameters(), lr=.001)
    x, y = torch.randn(3, 3, 1000), torch.tensor([0, 1, 0])
    rng = torch.get_rng_state()
    main = model(x)
    _, maps = head.take(3)
    ce = F.cross_entropy(main, y)
    loss = student_objective(ce, maps.square().mean(), 0.)
    assert loss is ce
    loss.backward()
    assert all(v.grad is None for v in head.parameters())
    torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.)
    opt.step()
    torch.set_rng_state(rng)
    F.cross_entropy(reference(x), y).backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.)
    refopt.step()
    assert all(torch.equal(v, reference.state_dict()[k]) for k, v in model.state_dict().items())
    head.close()


@pytest.fixture(scope='module')
def recipe():
    return p.parameter_entries(p.f.parameter_yaml(p.CE_PARAMETERS))


@pytest.mark.parametrize('field,value', [('probe_lr', .001), ('aux_ce_weight', .1), ('alpha', .6),
    ('target_steps', 5), ('head_lr_mult', 20.), ('adfcnn_receiver', 'historical'), ('ramp_epochs', 10)])
def test_frozen_parameter_rules(recipe, field, value):
    changed = copy.deepcopy(recipe)
    changed['BNCI2014001']['cbramod_ifnet'][p.ARM]['module'][field] = value
    with pytest.raises(ValueError):
        p.validate_parameter_rules(changed)


def test_matrix_and_lr_scale(recipe):
    assert len(p.all_jobs()) == 1269
    assert len(p.parity_jobs()) == 9
    assert len(p.all_teacher_groups()) == 423
    assert len({s['pair'] for s in p.parity_jobs()}) == 9
    assert {s['pair'].split('_')[0] for s in p.spotcheck_jobs()} == set(p.TEACHERS)
    frozen = dict(parameters=recipe, splits={'BNCI2014004:1:666': dict(n_cal=36)})
    spec = p.job('cbramod_eegnet', 'BNCI2014004', subject=1)
    lr = p.learning_rates(frozen, spec)
    assert lr['effective_probe_lr'] == pytest.approx(.0003333333333333333, abs=1e-12)
    assert lr['effective_head_lr'] == pytest.approx(.02222222222222222, abs=1e-12)
    assert p.learning_rates(frozen, spec, 'v1')['lr_scale'] == 1


@pytest.mark.parametrize('student,version,n_cal,valid', [('ifnet', 'v4', 12, True), ('eegnet', 'v2', 12, True),
    ('eegnet', 'v1', 43, True), ('eegnet', 'v1', 36, False), ('adfcnn', 'v4', 43, False)])
def test_reuse_semantics_no_module_overwrite(recipe, student, version, n_cal, valid):
    expected = recipe['BNCI2014001']['cbramod_' + student][p.ARM]['module']
    mod = copy.deepcopy(expected)
    del mod['student_head_lr_mult']; del mod['adfcnn_receiver']
    if version == 'v1':
        del mod['low_shot_lr_ref_trials']
    before = copy.deepcopy(mod)
    if valid:
        p.check_reuse_module(mod, expected, student, version, n_cal, .001)
    else:
        with pytest.raises(ValueError):
            p.check_reuse_module(mod, expected, student, version, n_cal, .001)
    assert mod == before


@pytest.mark.parametrize('pair,ds,subject,valid', [('cbramod_ifnet', 'BNCI2014001', 0, True),
    ('mirepnet_eegnet', 'AlexMI', 0, True), ('neurogpt_eegnet', 'BNCI2014001', 0, True),
    ('cbramod_eegnet', 'BNCI2014004', 1, False), ('cbramod_adfcnn', 'BNCI2014001', 0, False)])
def test_real_historical_reuse_reader(recipe, pair, ds, subject, valid):
    spec = p.job(pair, ds, subject=subject)
    version, original, path = p.candidate_for(spec)
    old = p.read(p.historical_protocol(version).ROOT / 'frozen.json')
    source, split, train, test = p.f.data_for(ds, subject, 666, old['protocol'])
    frozen = dict(parameters=recipe, protocol=old['protocol'], references=old['references'],
                  splits={p.split_key(spec): dict(n_cal=len(split['y_cal']))})
    before = path.read_bytes()
    if valid:
        record = p.verify_reuse_candidate(frozen, spec, version, original, path, old)
        assert record['actual_module'] == p.read(path)['module']
        assert record['origin_version'] == version
    else:
        with pytest.raises(ValueError, match='effective_learning_rate_mismatch|historical_adfcnn'):
            p.verify_reuse_candidate(frozen, spec, version, original, path, old)
    assert path.read_bytes() == before


@pytest.mark.parametrize('passed', [0, 3, 9])
def test_dynamic_parity_count(monkeypatch, tmp_path, passed):
    jobs = p.parity_jobs()
    monkeypatch.setattr(p, 'validate_job', lambda frozen, spec: jobs.index(spec) < passed)
    monkeypatch.setattr(p, 'folder', lambda spec: tmp_path / 'parity' / spec['pair'])
    monkeypatch.setattr(p, 'read', lambda path: dict(verification={'differing_predictions_vs_ce': 0}))
    summary = report.parity_summary({})
    assert summary['passed'] == passed and summary['total'] == 9
    assert all('/parity/' in r['source'] for r in summary['rows'])


@pytest.mark.parametrize('value,teacher,baseline,color', [(80, 70, 75, 'FFC7CE'), (75, 70, 75, 'C6EFCE'),
    (70, 70, 65, 'FFF2CC'), (70, 70, 70, None), (None, 70, 70, None)])
def test_report_strict_colors(value, teacher, baseline, color):
    assert report.comparison_fill(value, teacher, baseline) == color


def test_dispatch_resource_contract():
    spec = p.parity_jobs()[0]
    cmd = queue.worker_command('parity', spec, 2, p.folder(spec))
    assert cmd[:4] == ['nice', '-n', '10', queue.PYTHON]
    assert '--folder' in cmd and '--gpu' in cmd and '--parity' in cmd
    assert '--mode' in cmd and cmd[cmd.index('--mode') + 1] == 'job'
    with pytest.raises(ValueError):
        queue.dispatch('parity', 5, 10)
    with pytest.raises(ValueError):
        queue.dispatch('parity', 4, 9)


def test_locality_audit_deterministic_and_honest():
    rng = torch.get_rng_state().clone()
    audit = audit_adfcnn_attention_locality(in_channels=3)
    assert torch.equal(rng, torch.get_rng_state())
    assert audit['boundary']['old_concat_mixed_windows'] == 1
    assert audit['boundary']['old_concat_boundary_overlap_positions'] == [14, 4]
    assert audit['boundary']['new_cross_branch_leakage'] == 0
    for item in audit['measurements'].values():
        m = np.asarray(item['sensitivity_matrix'])
        assert m.shape == (4, 4) and (m >= 0).all()
        assert item['diagonal_energy_share'] == pytest.approx(np.trace(m) / m.sum())
        assert item['off_diagonal_leakage_ratio'] == pytest.approx(1 - np.trace(m) / m.sum())
    assert audit['measurements']['pre_attention_branch_aligned']['diagonal_energy_share'] > .5
    assert audit['measurements']['post_attention_branch_aligned']['off_diagonal_leakage_ratio'] > 0
    assert 'reshape' in audit['limitation']


def test_retained_filter_state_is_byte_exact():
    import hashlib
    from experiments.bidir.wcc_final_preprocessing import retained_filtfilt
    x = np.random.RandomState(42).standard_normal((2, 3, 800))
    y = retained_filtfilt(retained_filtfilt(x, 'bandpass'), 'notch')
    # Computed independently using the retained NumPy 1.24.4/SciPy 1.11.4
    # native butter -> filtfilt -> iirnotch -> filtfilt implementation.
    assert hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest() == '9154bc0d093183e3007bc8c328e1646677414d7820cf7a1acba80bce2d6b279a'

@pytest.mark.parametrize("dataset,cal_hash,test_hash", [('BNCI2014001', '500cf289ae8fcc5a15b6ded816b3ec9ce7cb3acec97d3aebf41152f572ffd5e7', 'b7a0aef939f5e07eb858cb3655ddcf2423923c7cec791e38e9918e1d06ddea21'), ('BNCI2014001-4', '974b81c7daa03f91510bd152003bb042756ab98387d5f1379032470a71e639af', '5873030e1ea1db67f40fc2d64b31ba70211d5b5a5877eeeaaa01814169394855'), ('BNCI2014004', '02f5ab8c8d0a19bdc2d3dcecb683583c3f7f069ad2e57a49eaa9dec190d8966e', '51993adbd9ae085874224e2bf104d19918f05cb3162315f3dd50b6f18543b685'), ('AlexMI', '7829a455bbc3210c08693c5952a7984e5398e860ac67cc8737274984e12205ed', '1a11aad4a6d3dd29f11ae2345c0facc28a88e4252ac70b74ef6cfa2a45846774')])
def test_retained_real_cbramod_inputs(dataset, cal_hash, test_hash):
    from experiments.bidir.wcc_final_preprocessing import prepare_input
    from experiments.bidir.ce_rng_replay import adapter
    source, split, train, test = p.f.data_for(dataset, 0, 666, p.f.load_protocol())
    a = adapter('cbramod', dataset, split['x_cal_raw'].shape[1], torch.device('cpu'))
    x, y, details = prepare_input('cbramod', dataset, split, a)
    assert p.f.array_sha(x.numpy()) == cal_hash
    assert p.f.array_sha(y.numpy()) == test_hash
    assert details['cal_input_sha256'] == cal_hash
    assert details['test_input_sha256'] == test_hash
