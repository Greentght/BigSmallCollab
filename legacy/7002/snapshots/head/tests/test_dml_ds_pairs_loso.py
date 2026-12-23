"""Additional LOSO pairs: input transforms, native DS hooks and retained results."""
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch

from experiments.bidir import run_dml_ds_pairs_loso as runner
from experiments.bidir import queue_dml_ds_pairs_loso as queue
from experiments.bidir import summarize_dml_ds_pairs_loso as report
from experiments.bidir import run_dml_ds_at_loso as original
from test_dml_ds_at_loso import ToyAdapter


def test_scope_manifest_never_launches(tmp_path, monkeypatch):
    def no_launch(*args, **kwargs): pytest.fail('Metadata preparation launched a process')
    monkeypatch.setattr(queue.subprocess, 'Popen', no_launch)
    monkeypatch.setattr(queue, 'query_gpus', no_launch)
    monkeypatch.setattr(runner, 'write_json', lambda p, value: None)
    for pair in runner.PAIRS:
        cfg = runner.read_config(pair=pair)
        manifest = queue.prepare(cfg, {'sha256': pair})
        assert manifest['requested_units'] == 54
        assert {j['condition'] for j in manifest['formal_jobs']} == {'none', 'dml_ds'}
        assert Path(cfg['report_root']).name == pair
    assert len(runner.PAIRS) == 8 and 'mirepnet_eegnet' not in runner.PAIRS
    with pytest.raises(ValueError): runner.read_config(pair='mirepnet_eegnet')
    cfg = runner.read_config(pair='cbramod_ifnet')
    with pytest.raises(ValueError): queue.prepare(cfg, {'sha256': 'toy'}, seeds=[666, 666])


def test_load_only_source_trials_preprocess_once(monkeypatch):
    from dataclasses import dataclass
    @dataclass
    class View:
        x: object; y: object; subjects: object; trial_uid: object; sample_uid: object
        class_mapping: object; source_manifest_sha256: str = 'source'
        input_manifest_sha256: object = None; identity: object = None
    subjects = np.repeat(np.arange(9), 8)
    y = np.tile(np.arange(4), 18)
    uids = np.asarray([str(i) for i in range(72)])
    views = {name: View(np.broadcast_to(subjects[:, None, None], (72, 22, 1000)),
                       y, subjects, uids, np.stack([subjects, np.tile(np.arange(8), 9)], 1),
                       {'a': 0}, identity={'model': name}) for name in ('neurogpt', 'ifnet')}
    monkeypatch.setattr(runner.loso_source, 'load_dataset', lambda dataset, model: views[model])
    calls = []
    class Adapter:
        def preprocess(self, x):
            assert np.all(x[:, 0, 0] != 0), 'Held-out trials entered source preprocessing'
            calls.append(x.shape)
            return torch.as_tensor(x.copy(), dtype=torch.float32)
    monkeypatch.setattr(runner, 'get_adapter', lambda *a, **k: Adapter())
    cfg = runner.read_config(pair='neurogpt_ifnet'); cfg['expected_trials_per_subject'] = 8
    spec = {'source_manifest_sha256': 'source', 'model_options': [{}, {}],
            'input_manifests': {n: {'sha256': None} for n in views}}
    data = runner.load_data(cfg, spec, 0)
    assert calls == [(64, 22, 1000)] * 2
    assert data['identity']['n_test'] == 8
    assert set(data['identity']['train_subjects']) == set(range(1, 9))


def test_production_loop_resume_matches_and_complete_does_not_retrain(tmp_path, monkeypatch):
    # Actual multi-pair loop, small hooked networks and deterministic input data.
    cfg = runner.read_config(pair='mirepnet_ifnet')
    cfg.update(epochs=2, batch_size=4, checkpoint_interval=1, expected_trials_per_subject=4,
               artifact_root=str(tmp_path / 'states'), report_root=str(tmp_path / 'reports'))
    spec = {'sha256': 'toy', 'model_options': [
        {'optimizer': 'adam', 'lr': .01, 'weight_decay': 0.},
        {'optimizer': 'adamw', 'lr': .01, 'weight_decay': 0.}]}
    monkeypatch.setattr(runner, 'get_adapter', lambda name, device, **kw: ToyAdapter(
        'mirepnet' if name == 'mirepnet' else 'eegnet', device))
    from collab.dml_ds_heads import build_heads
    monkeypatch.setattr(runner, 'build_heads', lambda model, name, classes: build_heads(
        model, 'mirepnet' if name == 'mirepnet' else 'eegnet', classes))
    monkeypatch.setattr(original, 'require_report_output', lambda p: Path(p))
    monkeypatch.setattr(runner, 'require_report_output', lambda p: Path(p))
    torch.set_num_threads(1)
    x = torch.tensor(np.random.RandomState(3).normal(size=(36, 2, 16)), dtype=torch.float32)
    y = np.tile(np.arange(4), 9); uids = np.asarray([f'uid{i}' for i in range(36)])
    identity = {'source_manifest_sha256': 'src', 'input_manifest_sha256': [None, None],
                'input_identity': [{}, {}], 'train_uid_sha256': runner.digest(uids[:32].tolist()),
                'test_uid_sha256': runner.digest(uids[32:].tolist()),
                'train_label_sha256': runner.digest(y[:32].tolist()),
                'test_label_sha256': runner.digest(y[32:].tolist()), 'n_train': 32, 'n_test': 4,
                'train_subjects': list(range(1, 9)), 'test_subject': 0}
    data = {'identity': identity, 'train_x': [x[:32], x[:32].clone()], 'train_y': torch.tensor(y[:32]),
            'train_uid': uids[:32], 'test_rows': np.arange(32, 36), 'test_views': [x.numpy()] * 2,
            'test_y': y[32:], 'test_uid': uids[32:]}
    # Smoke evaluation must use source inputs, so ToyAdapter.preprocess raises on accidental test use.
    paths = runner.cell_paths(cfg, 'dml_ds', 0, 666, True, 'full')
    full = runner.train(cfg, spec, data, 'dml_ds', 0, 666, 'cpu', *paths, smoke=True, smoke_tag='full')
    paths2 = runner.cell_paths(cfg, 'dml_ds', 0, 666, True, 'resumed')
    assert runner.train(cfg, spec, data, 'dml_ds', 0, 666, 'cpu', *paths2,
                        smoke=True, smoke_tag='resumed', stop_after=1) is None
    resumed = runner.train(cfg, spec, data, 'dml_ds', 0, 666, 'cpu', *paths2,
                           smoke=True, smoke_tag='resumed')
    assert full['final'] == resumed['final'] and full['initial'] == resumed['initial']
    assert not (paths2[0] / 'training_state.pt').exists()
    calls = []
    class EvaluationAdapter(ToyAdapter):
        def preprocess(self, x):
            calls.append(np.asarray(x).copy())
            return torch.as_tensor(x, dtype=torch.float32)
    monkeypatch.setattr(runner, 'get_adapter', lambda name, device, **kw: EvaluationAdapter(
        'mirepnet' if name == 'mirepnet' else 'eegnet', device))
    formal = runner.cell_paths(cfg, 'dml_ds', 0, 666)
    formal_result = runner.train(cfg, spec, data, 'dml_ds', 0, 666, 'cpu', *formal)
    baseline = runner.cell_paths(cfg, 'none', 0, 666)
    baseline_result = runner.train(cfg, spec, data, 'none', 0, 666, 'cpu', *baseline)
    assert formal_result['initial'] == baseline_result['initial']
    assert len(calls) == 4 and all(np.array_equal(c, x[32:].numpy()) for c in calls)
    histories = [json.loads((p[1] / 'training.json').read_text())['history'] for p in (formal, baseline)]
    assert [r['batch_order_sha256'] for r in histories[0]] == [r['batch_order_sha256'] for r in histories[1]]
    monkeypatch.setattr(runner, 'build', lambda *a, **k: pytest.fail('Retrained completed run'))
    assert runner.train(cfg, spec, data, 'dml_ds', 0, 666, 'cpu', *paths2,
                        smoke=True, smoke_tag='resumed')['final'] == full['final']


def test_report_pair_names_and_missing_seed(tmp_path, monkeypatch):
    cfg = runner.read_config(pair='neurogpt_adfcnn')
    rows = [dict(model=m, method=c, seed=s, fold=f, acc=60., balanced_accuracy_pct=61., kappa=.4)
            for m in runner.names(cfg) for c in cfg['conditions'] for s in (666, 667) for f in cfg['folds']]
    summary, seeds, contrasts = report.aggregate(rows, cfg)
    assert all(r['accuracy_pct'] is None for r in summary) and contrasts == []
    monkeypatch.setattr(report, 'require_report_output', lambda p: Path(p))
    path = tmp_path / 'pair_report.xlsx'
    try:
        report.workbook(path, summary, seeds, contrasts, cfg)
        from openpyxl import load_workbook
        book = load_workbook(path)
        assert book.active.cell(2, 1).value == 'neurogpt'
        assert book.active.cell(3, 1).value == 'adfcnn'
    finally:
        path.unlink(missing_ok=True)


def test_queue_launch_propagates_pair_and_shares_busy_gpu(tmp_path, monkeypatch):
    from contextlib import nullcontext
    cfg = runner.read_config(pair='cbramod_adfcnn')
    cfg.update(report_root=str(tmp_path / 'reports'), artifact_root=str(tmp_path / 'states'))
    cfg['scheduling']['workers'] = 1
    monkeypatch.setattr(original, 'require_report_output', lambda p: Path(p))
    done, commands = [], []
    class Store:
        def lock(self): return nullcontext()
        def states(self): return []
    class Process:
        pid = 12345
        def poll(self): done.append(True); return 0
    def popen(cmd, **kw):
        assert cmd[cmd.index('--pair') + 1] == cfg['pair']
        assert kw['env']['CUDA_VISIBLE_DEVICES'] == 'physical-3'
        commands.append(cmd)
        return Process()
    monkeypatch.setattr(queue, 'QueueStore', Store)
    monkeypatch.setattr(queue, 'process_identity', lambda pid=None: {'pid': pid or 1})
    monkeypatch.setattr(queue, 'query_gpus', lambda: {3: dict(total_mb=24000, used_mb=5000,
                         utilization=100, uuid='physical-3', pids={10, 11, 12, 13})})
    monkeypatch.setattr(queue.subprocess, 'Popen', popen)
    monkeypatch.setattr(queue.time, 'sleep', lambda n: None)
    monkeypatch.setattr(runner, 'read_completed', lambda *a, **kw: {} if done else None)
    assert queue.dispatch(cfg, {'sha256': 'toy'}, [dict(condition='dml_ds', fold=0, seed=666)], [3])
    assert len(commands) == 1


def test_all_native_pairs_hooks_and_directional_gradients():
    # Use the existing CUDA-enabled environment's dependencies, on CPU only.
    interpreter = Path('/home/lixinli/anaconda3/envs/mirepnet/bin/python')
    if not interpreter.exists(): pytest.skip('Project model environment not available')
    subprocess.run([str(interpreter), '-B', '-c', NATIVE_CHECK], cwd=runner.PROJECT_ROOT, check=True)


NATIVE_CHECK = r'''
import gc
import numpy as np
import torch
from experiments.bidir import run_dml_ds_pairs_loso as runner

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
for pair in runner.PAIRS:
    cfg = runner.read_config(pair=pair)
    spec = runner.resolved_spec(cfg)
    adapters, models, heads, opts, streams, head_streams = runner.build(cfg, spec, 666, torch.device('cpu'), 'dml_ds')
    outputs = []
    for name, adapter, model, head in zip(runner.names(cfg), adapters, models, heads):
        shape = (2, 45, 1000) if name == 'mirepnet' else (2, 22, 4, 200) if name == 'cbramod' else (2, 22, 1000)
        raw = np.random.RandomState(1).normal(size=shape).astype('float32')
        x = adapter.preprocess(raw)
        if name == 'ifnet': assert tuple(x.shape) == (2, 44, 1000)
        if name == 'neurogpt': assert np.allclose(x.mean(-1), 0, atol=1e-6)
        _, z = adapter.forward(model, x)
        outputs.append([z] + head(2))
        assert all(tuple(z.shape) == (2, 4) for z in outputs[-1])
    losses = runner.mutual_losses(outputs, torch.tensor([0, 1]), 'dml_ds', 2., .5, .25)
    peer = torch.autograd.grad(losses[0], outputs[1], allow_unused=True, retain_graph=True)
    assert all(g is None for g in peer)
    sum(losses).backward()
    for model, head in zip(models, heads):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
        head.close()
    print('native pair passed:', pair, flush=True)
    del adapters, models, heads, opts, outputs, losses, streams, head_streams, model, head, z, x
    gc.collect()
'''
