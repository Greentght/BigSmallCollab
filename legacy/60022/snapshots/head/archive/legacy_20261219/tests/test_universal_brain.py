"""AP-FT verification against installed upstream and the real source/checkpoint.

All temporary model/data files go in pytest's /tmp directory, never the checkout.
The real-checkpoint test skips only while the canonical download is incomplete.
"""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_key] = '1'

import ast
from collections import namedtuple
import copy
from contextlib import nullcontext
import json
from pathlib import Path
import random
from types import SimpleNamespace
import zipfile

import mne
import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from neuralbench.modules import AttentivePool
from neuralset.extractors.channels import fsaverage_head_to_mni
from neuraltrain.optimizers.base import TwoPhaseCosine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

import config
import models
from experiments import storage
from experiments.finetune import run_universal_brain as runner
from models.universal_brain import adapter as adapter_module
from models.universal_brain.adapter import UniversalBrainAdapter, enforce_threads, make_schedule
from models.universal_brain.compat import CompatibleTitan, official_encoder_compatibility
from models.universal_brain.model import UniversalBrainClassifier, checkpoint_status, EXPECTED_WEIGHT_BYTES
from models.universal_brain.montage import DATASET_CHANNELS, canonical_names, channel_positions
from models.universal_brain.preprocessing import EegPreprocessor

enforce_threads()


class MockEncoder(nn.Module):
    def __init__(self, dim=16):
        super().__init__()
        self.proj = nn.Linear(100, dim)
        self.dropout = nn.Dropout(.2)
        self.fixed = nn.Parameter(torch.ones(1), requires_grad=False)

    def forward(self, x, channel_positions):
        assert channel_positions.shape == (len(x), x.shape[1], 3)
        return self.dropout(self.proj(x.reshape(len(x), -1, 100)))


def mock_model():
    return UniversalBrainClassifier(2, channel_positions('BNCI2014004'),
                                    encoder=MockEncoder(), emb_dim=16)


def seed_all(seed=17):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


@pytest.mark.parametrize('dataset,count', [(k, len(v)) for k, v in DATASET_CHANNELS.items()])
@pytest.mark.parametrize('montage', ['standard_1005', 'standard_1020'])
def test_all_native_channels_are_known_exact_head_to_mni(dataset, count, montage):
    names = canonical_names(DATASET_CHANNELS[dataset], montage)
    info = mne.create_info(names, 200., 'eeg')
    info.set_montage(mne.channels.make_standard_montage(montage))
    expected = mne.transforms.apply_trans(fsaverage_head_to_mni(), np.array([ch['loc'][:3] for ch in info['chs']]))
    actual = channel_positions(dataset, montage=montage)
    assert actual.shape == (count, 3)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-8)
    assert np.isfinite(actual).all()
    assert (np.linalg.norm(actual, axis=1) > 0).all()
    assert abs(actual).max() < .2  # metres, never mm


def test_case_mapping_and_unknown_rejected():
    assert canonical_names(['FZ', 'FCZ', 'CZ', 'CPZ', 'PZ', 'POZ', 'FPZ']) == ['Fz', 'FCz', 'Cz', 'CPz', 'Pz', 'POz', 'Fpz']
    with pytest.raises(ValueError, match='unknown'):
        channel_positions(names=['made_up'])
    with pytest.raises(ValueError, match='duplicate'):
        canonical_names(['CZ', 'Cz'])


def test_mock_forward_matches_exact_neuralbench_readout():
    model = mock_model().eval()
    x = torch.randn(2, 3, 800)
    tokens = model.encoder(x, model.channel_positions[None].expand(2, -1, -1))
    reference = nn.Sequential(AttentivePool(16, num_heads=8), nn.Linear(16, 2)).eval()
    reference[0].load_state_dict(model.pool.state_dict())
    reference[1].load_state_dict(model.head.state_dict())
    feat, logits = model(x)
    assert feat.shape == (2, 16) and logits.shape == (2, 2)
    torch.testing.assert_close(logits, reference(tokens), rtol=0, atol=0)
    model.freeze_encoder()
    assert not any(p.requires_grad for p in model.encoder.parameters())
    model.unfreeze_encoder()
    assert model.encoder.proj.weight.requires_grad and not model.encoder.fixed.requires_grad
    with pytest.raises(ValueError, match='patches'):
        model(torch.zeros(1, 3, 801))


@pytest.mark.parametrize('epochs,steps', [(4, 1), (4, 3), (40, 1), (40, 5)])
def test_schedule_identical_to_installed_two_phase_cosine(epochs, steps):
    a = torch.optim.AdamW(nn.Linear(1, 1).parameters(), lr=1e-4)
    b = torch.optim.AdamW(nn.Linear(1, 1).parameters(), lr=1e-4)
    ours = make_schedule(a, epochs, steps)
    official = TwoPhaseCosine(probe_lr=5e-4).build(b, total_steps=epochs * steps, unfreeze_step=3 * steps)
    for _ in range(epochs * steps + 1):
        assert a.param_groups[0]['lr'] == b.param_groups[0]['lr']
        a.step(); b.step(); ours.step(); official.step()


@pytest.mark.parametrize('epochs', [1, 2, 3])
def test_tiny_calibration_probe_only_schedule(epochs):
    optimizer = torch.optim.AdamW(nn.Linear(1, 1).parameters(), lr=1e-4)
    schedule = make_schedule(optimizer, epochs, 1)
    for _ in range(epochs):
        assert np.isfinite(optimizer.param_groups[0]['lr'])
        optimizer.step(); schedule.step()
    with pytest.raises(ValueError):
        make_schedule(optimizer, 1, 0)


@pytest.mark.parametrize('seconds,samples', [(3., 600), (4., 800)])
@pytest.mark.parametrize('band', [(.1, 75.), (0., 120.)])
def test_preprocess_patch_grid_scaling_and_isolation(seconds, samples, band):
    raw = np.random.default_rng(3).normal(5, 12, (3, 3, round(seconds * 250) + 1))
    processor = EegPreprocessor(duration=seconds, source_band=band)
    filtered = processor.filter_resample(raw)
    expected_scaler = RobustScaler().fit(filtered.transpose(0, 2, 1).reshape(-1, 3))
    actual = processor.fit_transform(raw)
    assert actual.shape == (3, 3, samples) and actual.dtype == np.float32
    np.testing.assert_allclose(processor.scaler.center_, expected_scaler.center_, rtol=0, atol=0)
    np.testing.assert_allclose(processor.scaler.scale_, expected_scaler.scale_, rtol=0, atol=0)
    center = processor.scaler.center_.copy()
    scale = processor.scaler.scale_.copy()
    batch = processor.transform(raw[:1] + 1000.)
    isolated = processor.transform(np.concatenate([raw[:1] + 1000., raw[1:] * 100]))[:1]
    np.testing.assert_array_equal(batch, isolated)
    np.testing.assert_array_equal(center, processor.scaler.center_)
    np.testing.assert_array_equal(scale, processor.scaler.scale_)
    assert abs(batch).max() <= 20
    assert processor.provenance()['continuous_preprocessing_equivalent'] is False


def test_unfitted_bad_input_and_oversized_fir_are_safe():
    processor = EegPreprocessor()
    with pytest.raises(RuntimeError, match='calibration'):
        processor.transform(np.zeros((1, 3, 1000)))
    with pytest.raises(ValueError, match='samples'):
        processor.filter_resample(np.zeros((1, 3, 900)))
    with pytest.raises(ValueError, match='finite'):
        processor.fit_transform(np.full((1, 3, 1000), np.nan))
    scaled = processor.fit_transform(np.ones((1, 3, 1000)))
    assert np.isfinite(scaled).all()


def test_car_order_zero_spatial_mean_and_trial_independence(monkeypatch):
    raw = np.random.default_rng(71).normal(50, 12, (3, 22, 1000))
    original = raw.copy()
    notch = mne.filter.notch_filter
    observed = []
    def check_reference(x, *args, **kwargs):
        np.testing.assert_allclose(x.mean(axis=-2), 0,
                                   atol=10*np.finfo(x.dtype).eps*np.max(abs(x)))
        observed.append(True)
        return notch(x, *args, **kwargs)
    monkeypatch.setattr(mne.filter, 'notch_filter', check_reference)
    processor = EegPreprocessor(reference='car')
    filtered = processor.filter_resample(raw)
    np.testing.assert_allclose(filtered.mean(axis=-2), 0, atol=1e-19)
    changed = raw.copy()
    changed[1:] *= 1000
    np.testing.assert_array_equal(filtered[:1], processor.filter_resample(changed)[:1])
    np.testing.assert_array_equal(filtered[:1], processor.filter_resample(raw[:1]))
    np.testing.assert_array_equal(raw, original)
    assert observed and processor.provenance()['reference'] == 'car'
    assert processor.provenance()['operation_order'][1:4] == [
        'per_trial_spatial_reference', 'reflected_notch', 'reflected_bandpass_if_needed']
    # Per-channel median/IQR scaling can change the final spatial mean; the
    # zero-mean guarantee belongs to CAR and the subsequent linear filters.
    with pytest.raises(ValueError, match='reference'):
        EegPreprocessor(reference='average_recording')


@pytest.mark.parametrize('band', [(4., 40.), (8., 30.)])
def test_custom_bandpass_reflected_fir_and_signal_response(monkeypatch, band):
    t = np.arange(1000) / 250
    raw = (np.sin(2*np.pi*2*t) + np.sin(2*np.pi*15*t) + np.sin(2*np.pi*65*t))[None, None]
    calls = []
    original = mne.filter.filter_data
    def check_fir(x, sfreq, low, high, *args, **kwargs):
        if np.isscalar(low):
            calls.append((x.shape[-1], low, high, kwargs['method'], kwargs['phase']))
        return original(x, sfreq, low, high, *args, **kwargs)
    monkeypatch.setattr(mne.filter, 'filter_data', check_fir)
    processor = EegPreprocessor(reference='car', bandpass_hz=band)
    x = processor.filter_resample(np.concatenate((raw, -raw), axis=1))
    assert x.shape == (1, 2, 800) and np.isfinite(x).all()
    assert calls == [(21000, *band, 'fir', 'zero')]
    frequencies = np.fft.rfftfreq(600, 1/200)
    spectrum = abs(np.fft.rfft(x[0, 0, 100:700]))
    power = lambda f: spectrum[np.argmin(abs(frequencies-f))]
    assert power(15) > 10 * max(power(2), power(65))
    assert processor.provenance()['bandpass_hz'] == list(band)
    assert processor.provenance()['bandpass_reapplied']


@pytest.mark.parametrize('epochs,steps', [(1, 1), (2, 1), (20, 3)])
def test_zero_probe_single_phase_schedule_and_immediate_encoder_updates(epochs, steps):
    optimizer = torch.optim.AdamW(nn.Linear(1, 1).parameters(), lr=2e-4)
    schedule = make_schedule(optimizer, epochs, steps, probe_epochs=0)
    shape = TwoPhaseCosine(probe_lr=5e-4, pct_start=.1)
    rates = []
    for step in range(epochs*steps+1):
        rate = optimizer.param_groups[0]['lr']
        assert np.isfinite(rate) and rate == 2e-4 * shape._shape(step, 0, epochs*steps)
        rates.append(rate)
        optimizer.step(); schedule.step()
    assert max(rates) == 2e-4
    seed_all()
    model = mock_model()
    initial = model.encoder.proj.weight.detach().clone()
    requires_grad = []
    hook = model.encoder.register_forward_pre_hook(
        lambda m, args: requires_grad.append(m.proj.weight.requires_grad))
    adapter = UniversalBrainAdapter(dataset_name='BNCI2014004', epochs=1,
        probe_epochs=0, lr=2e-4, weight_decay=.1, batch_size=2, seed=17, protocol='fewshot')
    adapter.finetune(model, torch.randn(2, 3, 800), [0, 1], 2, preprocessed=True, progress=False)
    hook.remove()
    assert requires_grad == [True]
    assert not torch.equal(initial, model.encoder.proj.weight)
    assert adapter.history[0]['phase'] == 'ft' and adapter.history[0]['weight_decay'] == .1


def test_registry_configs_and_directory_weight_resolution(tmp_path, monkeypatch):
    assert 'universal_brain' in models.KNOWN and 'universal_brain' in models.BIG_MODELS
    for dataset in DATASET_CHANNELS:
        for protocol in ('neuralbench_ext', 'fewshot'):
            cfg = config.load_model_config('universal_brain', dataset, protocol)
            assert cfg['env'] == 'universal_brain'
            assert cfg['probe_epochs'] == 3 and cfg['lr'] == .0001 and cfg['probe_lr'] == .0005
            assert cfg['weight_decay'] == .05 and cfg['probe_weight_decay'] == 0
            assert cfg['epochs'] == 40 and cfg['num_workers'] == 0
            assert cfg['batch_size'] == (16 if protocol == 'fewshot' else 64)
            assert 'neuralbench_ext' not in cfg  # protocol subtrees must not leak
    checkpoint = tmp_path / 'release'
    checkpoint.mkdir(); (checkpoint / 'config.json').write_text('{}')
    monkeypatch.setenv('UNIVERSAL_BRAIN_WEIGHT', str(checkpoint))
    assert config.weight_path('universal_brain') == str(checkpoint)
    assert not checkpoint_status(checkpoint)['ready']
    (checkpoint / 'model.safetensors').write_bytes(b'partial')
    assert not checkpoint_status(checkpoint)['ready']
    monkeypatch.setenv('LABRAM_WEIGHT', str(tmp_path / 'labram.pth'))
    (tmp_path / 'labram.pth').write_bytes(b'mock file')
    assert config.weight_path('labram') == str(tmp_path / 'labram.pth')
    adapter = models.get_adapter('universal_brain', dataset_name='BNCI2014004', encoder=MockEncoder(), emb_dim=16)
    assert isinstance(adapter.build(2), UniversalBrainClassifier)


def test_paper_subject_split_matches_two_sklearn_splits():
    train_val, test = train_test_split(list(range(9)), test_size=.2, random_state=33)
    train, val = train_test_split(train_val, test_size=.2 / .8, random_state=33)
    assert runner.neuralbench_subject_split() == {'train': sorted(train), 'val': sorted(val), 'test': sorted(test)}
    assert [len(v) for v in runner.neuralbench_subject_split().values()] == [5, 2, 2]


@pytest.mark.parametrize('dataset', list(DATASET_CHANNELS))
def test_real_canonical_fewshot_split_uids_all_three_seeds(dataset):
    if not (runner.source_root(dataset) / 'manifest.json').is_file():
        pytest.skip('shared broadband export unavailable')
    source = runner.loso_source.load_dataset_subjects(dataset, [0])
    for seed in (666, 667, 668):
        reference = runner._split_subject(source, dataset, 0, seed, .3, .7)
        actual, evidence = runner.load_fewshot(dataset, 0, seed)
        assert evidence['window']['samples_200hz'] == 800
        for role, part in (('train', 'cal'), ('test', 'test')):
            np.testing.assert_array_equal(actual[role]['uid'], reference['uid_' + part])
            np.testing.assert_array_equal(actual[role]['trial_uid'], reference['trial_uid_' + part])
            np.testing.assert_array_equal(actual[role]['y'], reference['y_' + part])
            assert actual[role]['x'].shape[-1] == 1000


def test_small_synthetic_official_checkpoint_roundtrip(tmp_path):
    from neuraltrain.pretrain.encoder import load_pretrained_model
    from safetensors.torch import save_file
    official_config = json.loads(Path('/data1/llx/pre_weight/universal_brain/base/config.json').read_text())
    brain = official_config['brain_model_config']
    brain['encoder_dim'] = 32
    brain['encoder'].update(depth=1, heads=4)
    directory = tmp_path / 'small_release'
    directory.mkdir()
    (directory / 'config.json').write_text(json.dumps(official_config))
    with official_encoder_compatibility():
        pretrained = load_pretrained_model(directory, load_weights=False, device='eeg')
    save_file({key: tensor.contiguous() for key, tensor in pretrained.state_dict().items()},
              str(directory / 'model.safetensors'))
    loaded = UniversalBrainClassifier(2, channel_positions('BNCI2014004'), directory).eval()
    assert loaded.emb_dim == 32
    for key, tensor in pretrained.encoder.state_dict().items():
        torch.testing.assert_close(loaded.encoder.model.encoder.state_dict()[key], tensor, rtol=0, atol=0)
    with torch.no_grad():
        features, logits = loaded(torch.randn(1, 3, 600))
    assert features.shape == (1, 32) and logits.shape == (1, 2)


def synthetic_source(tmp_path, dataset):
    nchan = len(DATASET_CHANNELS[dataset])
    classes = {'left_hand': 0, 'right_hand': 1}
    sessions = ['0train', '1train', '2train', '3test', '4test']
    length = 1126
    if dataset == 'BNCI2014001-4':
        classes.update(feet=2, tongue=3)
        sessions, length = ['0train', '1test'], 1001
    rows = [dict(subject=s, session=session, class_name=name, label_id=y,
                 trial_uid=f'{s}|{session}|{name}', native_fs_hz=250, source_row=i)
            for i, (s, session, name, y) in enumerate(
                (s, session, name, y) for s in range(1, 10) for session in sessions for name, y in classes.items())]
    root = tmp_path / dataset
    root.mkdir()
    x = np.broadcast_to(np.arange(length, dtype=np.float32), (len(rows), nchan, length)).copy()
    np.save(root / 'X.npy', x)
    np.save(root / 'labels.npy', np.array([r['class_name'] for r in rows]))
    pd.DataFrame(rows).to_csv(root / 'trials.csv', index=False)
    manifest = {'shape': list(x.shape), 'native_fs_hz': 250, 'source_filter_hz': [0., 120.] if length == 1126 else [.1, 75.],
                'unit': 'microvolt', 'class_map': classes, 'files': {}}
    for name in ('X.npy', 'labels.npy', 'trials.csv'):
        path = root / name
        manifest['files'][name] = {'bytes': path.stat().st_size, 'sha256': runner.sha256(path)}
    (root / 'manifest.json').write_text(json.dumps(manifest))
    return root


@pytest.mark.parametrize('dataset,stop,output', [('BNCI2014001-4', 875, 600), ('BNCI2014004', 1125, 800)])
def test_all_session_source_and_exact_postcue_crop(tmp_path, monkeypatch, dataset, stop, output):
    root = synthetic_source(tmp_path, dataset)
    monkeypatch.setattr(runner, 'source_root', lambda _: root)
    payload, evidence = runner.load_paper(dataset)
    assert evidence['window']['slice'] == [125, stop]
    assert evidence['window']['samples_200hz'] == output
    assert set(payload['train']['uid'][:, 0]).isdisjoint(payload['test']['uid'][:, 0])
    np.testing.assert_array_equal(payload['test']['x'][0, 0], np.arange(125, stop))
    audit = evidence['source'].copy()
    audit['epoch_post_cue_inclusive_s'] = [0., 3.]
    with pytest.raises(ValueError, match='exceeds'):
        runner.paper_window(dataset, audit)
    with (root / 'X.npy').open('ab') as stream:
        stream.write(b'corrupt')
    with pytest.raises(ValueError, match='size'):
        runner.audit_source(dataset)


def test_native_freeze_full_ft_and_zero_worker_training(tmp_path):
    seed_all()
    model = mock_model()
    initial = model.encoder.proj.weight.detach().clone()
    snapshots = []
    hook = model.encoder.register_forward_pre_hook(lambda m, args: snapshots.append(m.proj.weight.detach().clone()))
    adapter = UniversalBrainAdapter(dataset_name='BNCI2014004', epochs=4, batch_size=8, seed=17,
                                    protocol='fewshot', encoder=MockEncoder(), emb_dim=16)
    adapter.finetune(model, torch.randn(2, 3, 800), [0, 1], 2, preprocessed=True, progress=False)
    hook.remove()
    for weight in snapshots[:4]:
        torch.testing.assert_close(weight, initial, rtol=0, atol=0)
    assert not torch.equal(initial, model.encoder.proj.weight)
    assert [r['phase'] for r in adapter.history] == ['probe'] * 3 + ['ft']
    assert [r['weight_decay'] for r in adapter.history] == [0., 0., 0., .05]
    assert adapter.selected_epoch == 4
    assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
    with pytest.raises(ValueError, match='forbids'):
        adapter.finetune(model, torch.zeros(2, 3, 800), [0, 1], 2, validation=(torch.zeros(2, 3, 800), [0, 1]))
    with pytest.raises(ValueError):
        adapter.finetune(model, torch.zeros(2, 3, 800), [0, 1], 2, checkpoint_path=runner.PROJECT_ROOT / 'bad.pt')


def test_resume_exact_optimizer_dropout_shuffle_and_rng(tmp_path, monkeypatch):
    x = torch.arange(4 * 3 * 800, dtype=torch.float32).reshape(4, 3, 800) / 3000
    cfg = dict(dataset_name='BNCI2014004', epochs=5, batch_size=2, seed=17)
    seed_all()
    baseline = mock_model()
    UniversalBrainAdapter(**cfg).finetune(baseline, x, [0, 1, 0, 1], 2, preprocessed=True, progress=False)
    expected_rng = torch.get_rng_state().clone()
    seed_all()
    interrupted = mock_model()
    original = adapter_module.atomic_torch_save
    checkpoint = tmp_path / 'training_state.pt'
    def stop_at_two(payload, path):
        original(payload, path)
        if payload.get('next_epoch') == 2:
            raise InterruptedError('simulated process interruption')
    monkeypatch.setattr(adapter_module, 'atomic_torch_save', stop_at_two)
    with pytest.raises(InterruptedError):
        UniversalBrainAdapter(**cfg).finetune(interrupted, x, [0, 1, 0, 1], 2, preprocessed=True,
                                              checkpoint_path=checkpoint, identity_sha256='identity', progress=False)
    monkeypatch.setattr(adapter_module, 'atomic_torch_save', original)
    resumed = mock_model()
    UniversalBrainAdapter(**cfg).finetune(resumed, x, [0, 1, 0, 1], 2, preprocessed=True,
                                          checkpoint_path=checkpoint, identity_sha256='identity', resume=True, progress=False)
    for key, value in baseline.state_dict().items():
        torch.testing.assert_close(value, resumed.state_dict()[key], rtol=0, atol=0)
    torch.testing.assert_close(expected_rng, torch.get_rng_state(), rtol=0, atol=0)
    with pytest.raises(ValueError, match='identity'):
        UniversalBrainAdapter(**cfg).finetune(mock_model(), x, [0, 1, 0, 1], 2, preprocessed=True,
                                              checkpoint_path=checkpoint, identity_sha256='different', resume=True)


def test_validation_stops_on_loss_selects_balanced_accuracy(tmp_path, monkeypatch):
    model = mock_model()
    adapter = UniversalBrainAdapter(dataset_name='BNCI2014004', protocol='neuralbench_ext',
                                    epochs=8, patience=2, batch_size=2)
    # First state has the best balanced accuracy. Loss worsens thereafter.
    scores = iter([np.array([[2., 0.], [0., 2.]]), np.zeros((2, 2)), np.zeros((2, 2))])
    monkeypatch.setattr(adapter, 'predict_preprocessed', lambda m, x: (np.zeros((2, 16)), next(scores)))
    adapter.finetune(model, torch.randn(2, 3, 800), [0, 1], 2, preprocessed=True,
                     validation=(torch.randn(2, 3, 800), [0, 1]), checkpoint_path=tmp_path / 'last.pt',
                     identity_sha256='test', progress=False)
    assert len(adapter.history) == 3 and adapter.selected_epoch == 1
    state = torch.load(tmp_path / 'best.pt', weights_only=False)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, state['model'][key], rtol=0, atol=0)


def test_hub_artifacts_and_corrupt_completion_never_retrain(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'DATA_CACHE_ROOT', tmp_path)
    path = tmp_path / 'cache' / 'test.npz'
    block = dict(y=np.array([0, 1]), uid=np.array([[0, 0], [0, 1]]), trial_uid=np.array(['a', 'b']))
    identity = {'splits': {'test': {key: value.tolist() for key, value in block.items()}}}
    logits = np.eye(2, dtype=np.float32)
    entry = runner.export_artifact(path, feats=np.ones((2, 16)), logits=logits, block=block, protocol='fewshot')
    record = {'identity': identity, 'identity_sha256': runner.digest_json(identity),
              'artifacts': {'test': entry}, 'metrics': runner.metrics(block['y'], logits.argmax(1))}
    runner.verify_completion(record, identity)
    with np.load(path, allow_pickle=False) as data:
        assert set(['logits', 'feats', 'y', 'uid', 'sample_uid', 'trial_uid']).issubset(data.files)
    path.unlink()
    with pytest.raises(ValueError, match='refusing retraining'):
        runner.verify_completion(record, identity)


def test_cli_storage_and_incomplete_summary(tmp_path, monkeypatch):
    args = runner.parse_args(['--protocol', 'neuralbench_ext'])
    assert args.seeds == [0, 1, 2] and args.datasets == list(runner.EXT_DATASETS)
    assert runner.parse_args([]).seeds == [666, 667, 668]
    for argv in (['--tag', '../bad'], ['--epochs', '0'], ['--protocol', 'neuralbench_ext', '--subjects', '0']):
        with pytest.raises((ValueError, SystemExit)):
            runner.parse_args(argv)
    monkeypatch.setattr(runner, 'ARTIFACT_ROOT', tmp_path / 'external')
    args = runner.parse_args(['--action', 'summarize', '--datasets', 'BNCI2014004', '--subjects', '0', '--tag', 'unit_summary'])
    # Redirect the reporting root through the storage validator, never save models there.
    report = tmp_path / 'project/results'
    monkeypatch.setattr(storage, 'PROJECT_ROOT', tmp_path / 'project')
    monkeypatch.setattr(storage, 'REPORTS_ROOT', report)
    monkeypatch.setattr(runner, 'REPORT_ROOT', report / runner.PILOT)
    runner.summarize(args)
    value = json.loads((report / runner.PILOT / 'unit_summary/fewshot/summary.json').read_text())
    assert value['aggregates'][0]['accuracy_pct'] is None
    assert len(value['aggregates'][0]['missing_seed_subjects']) == 3


def test_cli_recipe_overrides_and_frozen_pilot_identity():
    ledger = json.loads((runner.PROJECT_ROOT / 'configs/models/universal_brain_identity_v1.json').read_text())
    args = runner.parse_args(['--action', 'train', '--tag', 'pilot_v1'])
    default = runner.resolved_config(args, 'BNCI2014001')
    assert default == ledger['pilot_fewshot_training']
    identity = dict(schema=1, training=default, code_sha256=runner.identity_code_hashes(args))
    assert runner.digest_json(identity) == ledger['pilot_default_recipe_identity_sha256']
    for flag, key, value in [('--lr', 'lr', '0.00003'), ('--probe-epochs', 'probe_epochs', '10'),
                             ('--probe-lr', 'probe_lr', '0.001'), ('--weight-decay', 'weight_decay', '0.02'),
                             ('--label-smoothing', 'label_smoothing', '0.05')]:
        changed = runner.parse_args(['--action', 'train', flag, value])
        cfg = runner.resolved_config(changed, 'BNCI2014001')
        assert cfg[key] == float(value)
        assert {k: v for k, v in cfg.items() if k != key} == {k: v for k, v in default.items() if k != key}
        assert runner.digest_json(dict(identity, training=cfg)) != runner.digest_json(identity)
        assert runner.identity_code_hashes(changed) == runner.execution_code_hashes()
    for argv in (['--lr', 'nan'], ['--probe-lr', '0'], ['--probe-epochs', '-1'],
                 ['--weight-decay', '-1'], ['--label-smoothing', '1.1']):
        with pytest.raises(SystemExit):
            runner.parse_args(argv)


def test_new_cli_preprocessing_parameters_are_explicit_identity_components():
    default = runner.parse_args(['--tag', 'pilot_v1'])
    cfg = runner.resolved_config(default, 'BNCI2014001')
    assert 'reference' not in cfg and 'bandpass_hz' not in cfg and cfg['probe_epochs'] == 3
    changed = runner.parse_args(['--reference', 'car', '--bandpass', '4', '40', '--probe-epochs', '0'])
    tuned = runner.resolved_config(changed, 'BNCI2014001')
    assert tuned['reference'] == 'car' and tuned['bandpass_hz'] == [4., 40.]
    assert tuned['probe_epochs'] == 0
    assert runner.identity_code_hashes(changed) == runner.execution_code_hashes()
    assert runner.digest_json(tuned) != runner.digest_json(cfg)
    explicit_none = runner.resolved_config(runner.parse_args(['--reference', 'none']), 'BNCI2014001')
    assert 'reference' in explicit_none and explicit_none['reference'] is None
    for pair in [('40', '4'), ('0', '75'), ('4', '125'), ('nan', '40')]:
        with pytest.raises(SystemExit):
            runner.parse_args(['--bandpass', *pair])


@pytest.mark.parametrize('batch_size,updates', [(16, 1), (8, 2)])
def test_alexmi_size_partial_batches(batch_size, updates):
    adapter = UniversalBrainAdapter(dataset_name='BNCI2014004', protocol='fewshot',
                                    epochs=4, batch_size=batch_size, seed=17)
    adapter.finetune(mock_model(), torch.randn(12, 3, 800), [0, 1] * 6,
                     2, preprocessed=True, progress=False)
    assert [row['updates'] for row in adapter.history] == [updates] * 4
    assert adapter.selected_epoch == 4


def test_cv_loader_reads_only_outer_calibration_eeg(monkeypatch):
    from experiments.finetune import tune_universal_brain as cv
    from data.split import split_indices_with_val_ratio
    y = np.array([0, 1] * 72)
    calibration, _ = split_indices_with_val_ratio(np.arange(144), y, .7, 666)
    expected = set(calibration)
    class CalibrationOnlyArray:
        def __getitem__(self, rows):
            assert set(rows) == expected  # fails if any test EEG is requested
            return np.ones((len(rows), 3, 1000), dtype=np.float32)
    metadata = dict(subjects=np.zeros(144, dtype=int), y=y, source_rows=np.arange(144),
                    sample_uid=np.column_stack((np.zeros(144, dtype=int), np.arange(144))),
                    trial_uid=np.arange(144).astype(str), manifest_sha256='verified',
                    source_dir=Path('/tmp/source'), session='3test')
    monkeypatch.setattr(cv.loso_source, '_load_source_index', lambda *args: metadata)
    monkeypatch.setattr(cv.np, 'load', lambda *args, **kwargs: CalibrationOnlyArray())
    block, evidence = cv.load_calibration('BNCI2014004', 0)
    assert len(block['y']) == 43
    np.testing.assert_array_equal(block['uid'][:, 1], calibration)
    assert evidence['outer_test_eeg_materialized'] is False


def test_summary_complete_grid_recomputes_verified_predictions(tmp_path, monkeypatch):
    project = tmp_path / 'project'
    external = tmp_path / 'external'
    cache = tmp_path / 'cache'
    monkeypatch.setattr(storage, 'PROJECT_ROOT', project)
    monkeypatch.setattr(storage, 'REPORTS_ROOT', project / 'results')
    monkeypatch.setattr(runner, 'REPORT_ROOT', project / 'results' / runner.PILOT)
    monkeypatch.setattr(runner, 'ARTIFACT_ROOT', external)
    monkeypatch.setattr(runner, 'DATA_CACHE_ROOT', cache)
    for seed in (666, 667, 668):
        block = dict(y=np.array([0, 1]), uid=np.array([[0, 0], [0, 1]]), trial_uid=np.array(['a', 'b']))
        logits = np.array([[1., 0.], [1., 0.]]) if seed == 667 else np.eye(2)
        identity = {'dataset': 'BNCI2014004', 'protocol': 'fewshot', 'subject': 0, 'seed': seed,
                    'smoke': False, 'training': {'epochs': 40}, 'pretrained_sha256': 'weights',
                    'code_sha256': {}, 'source': {'source': {'manifest_sha256': 'source'}},
                    'splits': {'test': {key: value.tolist() for key, value in block.items()}}}
        entry = runner.export_artifact(cache / f'{seed}/test.npz', feats=np.zeros((2, 16)),
                                        logits=logits, block=block, protocol='fewshot')
        score = runner.metrics(block['y'], logits.argmax(1))
        record = {'identity': identity, 'identity_sha256': runner.digest_json(identity),
                  'artifacts': {'test': entry}, 'metrics': score,
                  'subject_metrics': [{'subject': 0, **score}],
                  'pretraining_overlap': runner.overlap_disclosure('BNCI2014004', 'fewshot')}
        runner.write_json(external / f'complete/fewshot/BNCI2014004/sub0/seed{seed}/completed.json', record)
    args = runner.parse_args(['--action', 'summarize', '--datasets', 'BNCI2014004',
                              '--subjects', '0', '--tag', 'complete'])
    runner.summarize(args)
    summary = json.loads((runner.REPORT_ROOT / 'complete/fewshot/summary.json').read_text())
    assert summary['aggregates'][0]['complete_requested_grid']
    assert summary['aggregates'][0]['accuracy_pct'] == pytest.approx(250 / 3)
    assert len(summary['per_subject']) == 3
    assert len(summary['sources']) == 3


@pytest.mark.parametrize('full_mask', [False, True])
@pytest.mark.parametrize('device,input_dtype', [
    ('cpu', torch.float32),
    pytest.param('cuda', torch.float32, marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason='CUDA unavailable')),
    pytest.param('cuda', torch.bfloat16, marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason='CUDA unavailable')),
])
def test_compatible_titan_batched_matches_masked_sequences(full_mask, device, input_dtype):
    if device == 'cuda' and not torch.cuda.is_bf16_supported():
        pytest.skip('CUDA bf16 unavailable')
    seed_all()
    cfg = SimpleNamespace(heads=4, depth=2, pos_embed='none', causal=False)
    batched = CompatibleTitan(cfg, 64).to(device)
    sequential = copy.deepcopy(batched)
    x = torch.randn(3, 24, 64, device=device, dtype=input_dtype, requires_grad=True)
    # One invalid padding token forces the actual masked fallback, while keeping
    # exactly the same valid tokens (and independent leaf inputs for backward).
    padded = torch.cat((x.detach(), torch.randn_like(x[:, :1])), dim=1).requires_grad_()
    mask = torch.ones(padded.shape[:2], dtype=torch.bool, device=device)
    mask[:, -1] = False
    calls = []
    hook = batched.layers['0'].register_forward_pre_hook(
        lambda module, args: calls.append(tuple(args[0].shape)))
    context = torch.autocast('cuda', dtype=torch.bfloat16) if device == 'cuda' else nullcontext()
    with context:
        actual = batched(x, torch.ones_like(mask[:, :-1]) if full_mask else None)
        expected_padded = sequential(padded, mask)
        expected = expected_padded[:, :-1]
    hook.remove()
    assert calls == [(3, 24, 64)]  # blocks execute once on the whole batch
    assert actual.dtype == expected.dtype == input_dtype
    assert torch.isfinite(actual).all()
    assert torch.count_nonzero(expected_padded[:, -1]) == 0
    tolerance = dict(rtol=2e-2, atol=2e-2) if device == 'cuda' else dict(rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual, expected, **tolerance)
    gradient = torch.randn_like(actual)
    actual.backward(gradient)
    expected.backward(gradient)
    torch.testing.assert_close(x.grad, padded.grad[:, :-1], **tolerance)
    assert torch.count_nonzero(padded.grad[:, -1]) == 0
    for (name, parameter), (other_name, reference) in zip(batched.named_parameters(), sequential.named_parameters()):
        assert name == other_name
        torch.testing.assert_close(parameter.grad, reference.grad, **tolerance)


def test_compatibility_matches_official_packed_transformer(tmp_path):
    """Execute upstream classes with only their unavailable import plumbing removed.

    Official TorchTitan 0.2.2 classes + neuraltrain._titan's CPU forward are the
    independent reference; no imitation of their forward equations in this test.
    """
    wheel = Path('/data1/llx/BigSmallcollab/cache/upstream/torchtitan-0.2.2/torchtitan-0.2.2-py3-none-any.whl')
    if not wheel.is_file():
        pytest.skip('optional independent TorchTitan 0.2.2 reference wheel unavailable')
    with zipfile.ZipFile(wheel) as archive:
        source = archive.read('torchtitan/models/llama3/model/model.py').decode()
    wanted = {'Attention', 'FeedForward', 'TransformerBlock'}
    classes = [node for node in ast.parse(source).body if isinstance(node, ast.ClassDef) and node.name in wanted]
    namespace = dict(torch=torch, nn=nn, F=nn.functional, TransformerModelArgs=SimpleNamespace,
                     ScaledDotProductAttentionWrapper=nn.Identity, AttentionMasksType=object,
                     trunc_normal_=nn.init.trunc_normal_)
    exec(compile(ast.Module(body=classes, type_ignores=[]), '<torchtitan-0.2.2-reference>', 'exec'), namespace)
    import neuraltrain.models.transformer as transformer
    titan_source = Path(transformer.__file__).with_name('_titan.py').read_text()
    titan_classes = [n for n in ast.parse(titan_source).body if isinstance(n, ast.ClassDef)]
    metadata = namedtuple('VarlenMetadata', 'cu_seq_q cu_seq_k max_q max_k')
    def args(**kwargs):
        return SimpleNamespace(n_kv_heads=None, multiple_of=256, ffn_dim_multiplier=None,
                               norm_eps=1e-5, depth_init=True, attn_type='sdpa', **kwargs)
    env = dict(torch=torch, nn=nn, F=nn.functional, tp=__import__('typing'), math=__import__('math'),
               llama=SimpleNamespace(**{name: namespace[name] for name in wanted}),
               llama_args=SimpleNamespace(TransformerModelArgs=args),
               TitanTransformer=transformer.TitanTransformer, VarlenMetadata=metadata)
    exec(compile(ast.Module(body=titan_classes, type_ignores=[]), '<neuraltrain-_titan-reference>', 'exec'), env)
    cfg = SimpleNamespace(heads=4, depth=2, pos_embed='none', causal=False)
    official = env['Transformer'](cfg, 32)
    ours = CompatibleTitan(cfg, 32)
    ours.load_state_dict(official.state_dict(), strict=True)
    x = torch.randn(3, 7, 32, requires_grad=True)
    mask = torch.tensor([[1,1,1,1,1,1,1], [1,0,1,0,1,0,0], [0,0,0,0,0,0,0]], dtype=torch.bool)
    reference = official(x, mask)
    actual = ours(x, mask)
    torch.testing.assert_close(actual, reference, rtol=1e-6, atol=1e-6)
    reference.square().sum().backward(); expected_gradient = x.grad.clone(); x.grad = None
    actual.square().sum().backward()
    torch.testing.assert_close(x.grad, expected_gradient, rtol=1e-5, atol=1e-5)
    original = transformer.TitanTransformer.build
    with official_encoder_compatibility():
        pass
    assert transformer.TitanTransformer.build is original


def test_real_checkpoint_load_token_grid_and_gradients_when_complete():
    directory = Path('/data1/llx/pre_weight/universal_brain/base')
    if not checkpoint_status(directory)['ready']:
        pytest.skip('canonical checkpoint download still incomplete')
    from neuraltrain.pretrain.encoder import PretrainedEncoder
    from safetensors import safe_open
    model = UniversalBrainClassifier(2, channel_positions('BNCI2014004'), directory)
    assert isinstance(model.encoder, PretrainedEncoder)
    # All 12 encoder blocks and the native EEG tokenizer were loaded exactly.
    with safe_open(directory / 'model.safetensors', framework='pt') as archive:
        for name, tensor in model.encoder.model.encoder.state_dict().items():
            torch.testing.assert_close(tensor, archive.get_tensor('encoder.' + name), rtol=0, atol=0)
    model.eval()
    for length in (600, 800):
        with torch.no_grad():
            x = torch.randn(1, 3, length)
            tokens = model.encoder(x=x, channel_positions=model.channel_positions[None])
            feat, logits = model(x)
        assert tokens.shape == (1, 3 * (length // 100), 768)
        assert feat.shape == (1, 768) and logits.shape == (1, 2)
        assert torch.isfinite(logits).all()
    # One bounded frozen-probe backward and one full-encoder backward, no optimizer run.
    for frozen in (True, False):
        model.zero_grad(set_to_none=True)
        model.freeze_encoder() if frozen else model.unfreeze_encoder()
        model(torch.randn(1, 3, 100))[1].square().sum().backward()
        assert model.head.weight.grad is not None
        grads = [p.grad for p in model.encoder.parameters()]
        assert any(g is not None for g in grads) == (not frozen)
