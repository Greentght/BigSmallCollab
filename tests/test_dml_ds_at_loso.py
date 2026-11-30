"""Exercise the production loop without EEG downloads, GPUs or large weights."""
import json
import importlib.util
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
import torch.nn.functional as F

from experiments.bidir import run_dml_ds_at_loso as runner
from experiments.bidir import summarize_dml_ds_at_loso as report
from experiments.bidir import queue_dml_ds_at_loso as queue
from experiments import storage


class ToyBig(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Module()
        self.embedding.pool = nn.Conv2d(1, 4, (2, 1))
        self.transformer = nn.ModuleList([
            nn.Sequential(nn.Linear(4, 4), nn.Tanh(), nn.Dropout(.3)) for _ in range(4)])
        self.clshead = nn.Linear(4, 4)

    def forward(self, x):
        value = self.embedding.pool(x.unsqueeze(1)).squeeze(2).transpose(1, 2)
        for layer in self.transformer: value = layer(value)
        value = value.mean(1)
        return value, self.clshead(value)


class ToySmall(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 16, (2, 1))
        self.batchnorm1 = nn.BatchNorm2d(16)
        self.pooling2 = nn.AvgPool2d((1, 2))
        self.pooling3 = nn.AvgPool2d((1, 2))
        self.dropout = nn.Dropout(.3)
        self.classifier = nn.Linear(16, 4)

    def forward(self, x):
        value = self.batchnorm1(self.conv(x.unsqueeze(1)))
        value = self.pooling2(F.elu(value))
        value = self.pooling3(self.dropout(value))
        value = value.mean((2, 3))
        return value, self.classifier(value)


class ToyAdapter:
    def __init__(self, name, device): self.name, self.device = name, device
    def build(self, classes):
        assert classes == 4
        return (ToyBig() if self.name == 'mirepnet' else ToySmall()).to(self.device)
    def forward(self, model, x): return model(x)
    def preprocess(self, _x): raise AssertionError('Prepared inputs must not be filtered/EA twice')


@pytest.fixture
def setup(tmp_path, monkeypatch):
    cfg = runner.read_config()
    cfg.update(epochs=2, batch_size=4, checkpoint_interval=1, warmup_epochs=0, ramp_epochs=1,
               expected_trials_per_subject=8,
               artifact_root=str(tmp_path / 'artifacts'), report_root=str(tmp_path / 'reports'))
    spec = {'sha256': 'toy-frozen-spec', 'model_options': [
        {'optimizer': 'adam', 'lr': .01, 'weight_decay': 0.},
        {'optimizer': 'adamw', 'lr': .01, 'weight_decay': 0.}]}
    monkeypatch.setattr(runner, 'require_report_output', lambda p: Path(p))
    monkeypatch.setattr(report, 'require_report_output', lambda p: Path(p))
    monkeypatch.setattr(runner, 'get_adapter', lambda name, device, **kw: ToyAdapter(name, device))
    torch.set_num_threads(1)
    subjects = np.repeat(np.arange(9), 8)
    labels = np.tile(np.arange(4), 18)
    uids = np.asarray([f'trial-{i}' for i in range(len(labels))])
    x = torch.tensor(np.random.RandomState(12).normal(size=(72, 2, 16)), dtype=torch.float32)
    train, test = runner.partition(subjects, uids, labels, 0, 8)
    identity = {'source_manifest_sha256': 'source', 'input_manifest_sha256': ['big', 'small'],
                'input_identity': [{'model': 'big'}, {'model': 'small'}],
                'train_uid_sha256': runner.digest(uids[train].tolist()),
                'test_uid_sha256': runner.digest(uids[test].tolist()),
                'train_label_sha256': runner.digest(labels[train].tolist()),
                'test_label_sha256': runner.digest(labels[test].tolist()),
                'n_train': len(train), 'n_test': len(test), 'train_subjects': list(range(1, 9)), 'test_subject': 0}
    data = {'train_x': [x[train], x[train].clone()], 'train_y': torch.tensor(labels[train]),
            'train_uid': uids[train], 'test_views': (x.numpy(), x.numpy()), 'test_rows': test,
            'test_y': labels[test], 'test_uid': uids[test], 'identity': identity}
    return cfg, spec, data


def run(setup, condition, **kwargs):
    cfg, spec, data = setup
    paths = runner.cell_paths(cfg, condition, 0, 666, kwargs.get('smoke', False),
                              kwargs.get('smoke_tag', 'preflight'))
    return runner.train(cfg, spec, data, condition, 0, 666, 'cpu', *paths, **kwargs)


def test_scope_and_storage_are_explicit():
    cfg = runner.read_config()
    assert cfg['conditions'] == ['none', 'dml_ds', 'dml_ds_at']
    assert len(cfg['folds']) * len(cfg['seeds']) * len(cfg['conditions']) == 81
    assert cfg['epochs'] == 100 and cfg['batch_size'] == 8
    assert cfg['protocol'] == 'transductive_loso'
    assert cfg['teacher_training']['lr'] == .0001
    with pytest.raises(ValueError): storage.require_external_output(storage.PROJECT_ROOT / 'new_model_artifacts/model.pt')
    with pytest.raises(ValueError): storage.require_report_output('/data/llx/summary.csv')
    with pytest.raises(ValueError): runner.cell_paths(cfg, 'dml_ds', 9, 666)


def test_partition_rejects_leakage_missing_subjects_and_classes():
    subjects = np.repeat(np.arange(9), 8)
    labels = np.tile(np.arange(4), 18)
    uids = np.asarray([f'u{i}' for i in range(72)])
    train, test = runner.partition(subjects, uids, labels, 3, 8)
    assert len(train) == 64 and len(test) == 8
    assert set(subjects[train]) == set(range(9)) - {3}
    assert set(subjects[test]) == {3}
    broken = uids.copy(); broken[0] = broken[-1]
    with pytest.raises(ValueError): runner.partition(subjects, broken, labels, 3, 8)
    with pytest.raises(ValueError): runner.partition(subjects[:-8], uids[:-8], labels[:-8], 3, 8)
    broken = labels.copy(); broken[:8] = 0
    with pytest.raises(ValueError): runner.partition(subjects, uids, broken, 3, 8)


def test_loss_matches_existing_definition_and_detaches_peer():
    cfg = runner.read_config()
    y = torch.tensor([0, 1, 2, 3])
    outputs = [[torch.randn(4, 4, requires_grad=True) for _ in range(3)] for _ in range(2)]
    losses = runner.directional_losses(outputs, y, 'dml_ds_at', cfg)
    manual = F.cross_entropy(outputs[0][0], y)
    manual += .5 * torch.stack([F.cross_entropy(z, y) for z in outputs[0][1:]]).mean()
    manual += .25 * 4 * F.kl_div(F.log_softmax(outputs[0][0] / 2, -1),
                                 F.softmax(outputs[1][0].detach() / 2, -1), reduction='batchmean')
    assert torch.equal(losses[0], manual)
    grads = torch.autograd.grad(losses[0], outputs[1], allow_unused=True)
    assert grads == (None, None, None)
    assert runner.at_ramp(5, cfg) == 0.
    assert runner.at_ramp(6, cfg) == .2
    assert runner.at_ramp(10, cfg) == 1.


def test_zero_at_exactly_matches_dml_ds_and_controls_share_rng(setup):
    ce = run(setup, 'none', smoke=True)
    ds = run(setup, 'dml_ds', smoke=True)
    # Diagnostic outputs remain isolated from every formal result.
    cfg, spec, _ = setup
    cfg['artifact_root'] += '_zero'; cfg['report_root'] += '_zero'
    zero = run(setup, 'dml_ds_at', zero_at=True, smoke=True)
    assert ds['initial'] == ce['initial'] == zero['initial']
    assert ds['final'] == zero['final']
    assert ds['big'] == zero['big'] and ds['small'] == zero['small']


def test_exact_resume_and_reading_completed_results_without_models(setup, monkeypatch):
    full = run(setup, 'dml_ds_at')
    cfg, spec, _ = setup
    cfg['artifact_root'] += '_resume'; cfg['report_root'] += '_resume'
    assert run(setup, 'dml_ds_at', stop_after=1) is None
    artifact, report_path = runner.cell_paths(cfg, 'dml_ds_at', 0, 666)
    assert (artifact / 'training_state.pt').is_file()
    resumed = run(setup, 'dml_ds_at')
    assert full['final'] == resumed['final']
    assert full['big'] == resumed['big'] and full['small'] == resumed['small']
    assert not (artifact / 'training_state.pt').exists()
    assert (artifact / 'completed_state.pt').is_file()
    history = json.loads((report_path / 'training.json').read_text())['history']
    assert len(history) == 2 and all(h['at_gradient_checked'] for h in history)
    monkeypatch.setattr(runner, 'build', lambda *a: pytest.fail('Completed cells must never rebuild models'))
    assert run(setup, 'dml_ds_at') == resumed
    (artifact / 'completed_state.pt').unlink()
    with pytest.raises(ValueError, match='completion dependency'):
        run(setup, 'dml_ds_at')


def test_smoke_uses_source_only_and_checks_active_at_gradients(setup):
    cfg, spec, data = setup
    class Forbidden:
        def __getitem__(self, _): pytest.fail('Smoke must not access held-out EEG')
    data['test_views'] = (Forbidden(), Forbidden())
    result = run(setup, 'dml_ds_at', smoke=True)
    assert result['evaluation_split'] == 'source_train_smoke'
    _, path = runner.cell_paths(cfg, 'dml_ds_at', 0, 666, True)
    history = json.loads((path / 'training.json').read_text())['history']
    assert all(h['at_gradient_checked'] for h in history)
    assert all(h['at_weight'] == 1. for h in history)
    assert all(h['examples_seen'] == 8 for h in history)


def test_formal_training_does_not_touch_held_out_eeg(setup):
    cfg, spec, data = setup
    class Forbidden:
        def __getitem__(self, _): pytest.fail('Training must not read held-out EEG')
    data['test_views'] = (Forbidden(), Forbidden())
    assert run(setup, 'dml_ds', stop_after=1) is None


def test_native_model_hooks_and_full_trial_at_gradients():
    # The system pytest environment lacks model-specific einops; use the
    # project's existing model environment without installing dependencies.
    interpreter = (sys.executable if importlib.util.find_spec('einops') else
                   '/home/lixinli/anaconda3/envs/mirepnet/bin/python')
    subprocess.run([interpreter, '-B', '-c', NATIVE_CHECK], check=True,
                   cwd=runner.PROJECT_ROOT, timeout=90)


NATIVE_CHECK = '''
import torch
from experiments.bidir import run_dml_ds_at_loso as runner
from models.mirepnet.mlm import mlm_mask
from models.eegnet.residual_eegnet import ResidualEEGNet
from collab.attention_transfer_all import AttentionTransferAll
from collab.dml_ds_heads import build_heads
torch.set_num_threads(1)
big = mlm_mask(emb_size=256, depth=6, n_classes=4, pretrain=None)
small = ResidualEEGNet(in_channels=22, samples=1000, num_classes=4)
heads = [build_heads(m, name, 4) for m, name in zip((big, small), runner.NAMES)]
feature = AttentionTransferAll(big, small, *runner.NAMES)
try:
    output_big = big(torch.randn(2, 45, 1000))[1]
    output_small = small(torch.randn(2, 22, 1000))
    assert output_big.shape == output_small.shape == (2, 4)
    assert all(z.shape == (2, 4) for head in heads for z in head(2))
    maps = feature.take(2)
    losses = [direction(maps[i], maps[1-i])[0] for i, direction in enumerate(feature.directions)]
    runner.check_at_gradients(maps, losses)
    sum(losses).backward()
    assert not list(feature.parameters())
finally:
    feature.close()
    for head in heads: head.close()
'''


def test_memory_first_ignores_compute_utilization_and_process_count(monkeypatch):
    monkeypatch.setattr(queue, 'process_alive', lambda process: True)
    devices = {0: {'total_mb': 24000, 'used_mb': 6000, 'utilization': 100, 'pids': {1, 2, 3, 4}},
               1: {'total_mb': 24000, 'used_mb': 18000, 'utilization': 0, 'pids': {5}}}
    assert queue.choose_gpu(devices, [], 8192) == 0
    reservation = {'gpu': 0, 'status': 'starting', 'worker': {'pid': 99}}
    assert queue.choose_gpu(devices, [reservation, reservation], 8192) is None


def test_incomplete_seeds_never_receive_final_mean_or_comparison(setup):
    cfg, _, _ = setup
    rows = [{'model': m, 'method': c, 'fold': f, 'seed': s, 'acc': 50. + f,
             'balanced_accuracy_pct': 50., 'kappa': .3}
            for m in runner.NAMES for c in cfg['conditions'] for f in cfg['folds'] for s in cfg['seeds']]
    rows = [r for r in rows if not (r['model'] == 'eegnet' and r['method'] == 'dml_ds_at' and r['seed'] == 668)]
    summary, seed_rows, contrasts = report.aggregate(rows, cfg)
    at = next(r for r in summary if r['student'] == 'eegnet' and r['method'] == 'dml_ds_at')
    assert at['accuracy_pct'] is None and at['status'] == 'pending'
    assert not contrasts
    assert next(r for r in seed_rows if r['model'] == 'eegnet' and r['method'] == 'dml_ds_at' and r['seed'] == 666)['accuracy_pct'] == 54.
    with pytest.raises(ValueError): report.aggregate(rows + rows[:1], cfg)


def test_statistics_pair_subjects_not_seed_replicates(setup):
    cfg, _, _ = setup
    rows = [{'model': m, 'method': c, 'fold': f, 'seed': s,
             'acc': 50. + f + (1. if c == 'dml_ds_at' else 0.) + (s - 666),
             'balanced_accuracy_pct': 50., 'kappa': .3}
            for m in runner.NAMES for c in cfg['conditions'] for f in cfg['folds'] for s in cfg['seeds']]
    summary, _, contrasts = report.aggregate(rows, cfg)
    assert len(contrasts) == 2 and all(r['n'] == 9 for r in contrasts)
    assert all(r['delta'] == 1. for r in contrasts)
    assert all(r['ci_low'] == r['ci_high'] == 1. for r in contrasts)
    assert next(r for r in summary if r['student'] == 'eegnet' and r['method'] == 'none')['accuracy_pct'] == 55.
    assert report.comparison_fill(60, 60, 60) is None
    assert report.comparison_fill(61, 60, 62) == 'C6EFCE'
    assert report.comparison_fill(61, 62, 60) == 'FFF2CC'
    assert report.comparison_fill(61, 60, 60) == 'FFC7CE'


def test_export_validates_predictions_and_preserves_pending_cells(setup):
    cfg, spec, _ = setup
    run(setup, 'none'); run(setup, 'dml_ds'); run(setup, 'dml_ds_at')
    status = report.export(cfg, spec)
    assert status == {'completed_units': 3, 'expected_units': 81, 'missing_units': 78}
    from openpyxl import load_workbook
    book = load_workbook(Path(cfg['report_root']) / 'dml_ds_at_loso.xlsx')
    assert book['Accuracy']['C2'].value is None
    assert book['Accuracy']['A1'].fill.fgColor.rgb.endswith('1F4E78')
    _, output = runner.cell_paths(cfg, 'dml_ds_at', 0, 666)
    with (output / 'predictions.csv').open('a') as stream: stream.write('bad,0,1,2\n')
    with pytest.raises(ValueError, match='completion dependency'): report.collect(cfg, spec)


def test_preparation_never_dispatches_training(setup, monkeypatch):
    cfg, spec, _ = setup
    monkeypatch.setattr(queue.subprocess, 'Popen', lambda *a, **kw: pytest.fail('Preparation launched a worker'))
    full = queue.prepare(cfg, spec)
    assert full['requested_units'] == 81
    phase = queue.prepare(cfg, spec, seeds=[666])
    assert phase['requested_units'] == 27
    with pytest.raises(ValueError): queue.prepare(cfg, spec, seeds=[0])
    different = {**spec, 'sha256': 'changed'}
    with pytest.raises(ValueError): queue.prepare(cfg, different)


def test_dispatch_pins_physical_uuid_and_reaps_owned_worker(setup, monkeypatch):
    cfg, spec, _ = setup
    cfg['scheduling']['workers'] = 1
    job = {'condition': 'dml_ds_at', 'fold': 0, 'seed': 666}
    finished = []
    launched = []
    class Store:
        def lock(self): return nullcontext()
        def states(self): return []
    class Process:
        pid = 12345
        def poll(self):
            finished.append(True)
            return 0
    def popen(command, **kwargs):
        assert command[command.index('--gpu') + 1] == '0'
        assert kwargs['env']['CUDA_VISIBLE_DEVICES'] == 'physical-gpu-3'
        launched.append(command)
        return Process()
    monkeypatch.setattr(queue, 'QueueStore', Store)
    monkeypatch.setattr(queue, 'process_identity', lambda pid=None: {'pid': pid or 1})
    monkeypatch.setattr(queue, 'query_gpus', lambda: {
        3: {'total_mb': 24000, 'used_mb': 5000, 'utilization': 100,
            'uuid': 'physical-gpu-3', 'pids': {10, 11, 12, 13}}})
    monkeypatch.setattr(queue.subprocess, 'Popen', popen)
    monkeypatch.setattr(queue.time, 'sleep', lambda n: None)
    monkeypatch.setattr(runner, 'read_completed', lambda *a, **kw: {} if finished else None)
    assert queue.dispatch(cfg, spec, [job], [3])
    assert len(launched) == 1
    path = runner.cell_paths(cfg, **job)[1] / 'gpu_assignment.json'
    saved = json.loads(path.read_text())
    assert saved['gpu'] == 3 and saved['policy'] == 'memory_first'
    assert saved['existing_compute_pids'] == [10, 11, 12, 13]
    artifact = runner.cell_paths(cfg, **job)[0]
    assert Path(saved['log']) == artifact / 'worker.log'
    assert Path(saved['log']).is_file()
    assert not (path.parent / 'worker.log').exists()


def test_adopted_workers_do_not_trigger_duplicate_training(setup, monkeypatch, tmp_path):
    cfg, spec, _ = setup
    job = {'condition': 'dml_ds_at', 'fold': 0, 'seed': 666}
    stop = tmp_path / 'stop'
    worker = queue.AdoptedWorker({'pid': 12345}, cfg, spec, job, False, stop)
    monkeypatch.setattr(queue, 'process_alive', lambda _identity: True)
    assert worker.poll() is None
    monkeypatch.setattr(queue, 'process_alive', lambda _identity: False)
    monkeypatch.setattr(runner, 'read_completed', lambda *a, **kw: {})
    assert worker.poll() == 0
    monkeypatch.setattr(runner, 'read_completed', lambda *a, **kw: None)
    assert worker.poll() == 1
    stop.touch()
    assert worker.poll() == 75


def test_missing_primary_baseline_defers_the_whole_contrast_family(setup):
    cfg, _, _ = setup
    rows = [{'model': m, 'method': c, 'fold': f, 'seed': s,
             'acc': 50., 'balanced_accuracy_pct': 50., 'kappa': .3}
            for m in runner.NAMES for c in cfg['conditions'] for f in cfg['folds'] for s in cfg['seeds']]
    rows = [r for r in rows if not (r['model'] == 'eegnet' and r['method'] == 'dml_ds' and r['seed'] == 668)]
    assert report.aggregate(rows, cfg)[2] == []
