"""Exercise selection, resumption and evaluation with inexpensive toy models."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from experiments.bidir import run_dml_cross_mcc as runner


class Adapter:
    def forward(self, model, x):
        return x, model(x)


def test_fold_lifecycle_and_idempotent_resume(tmp_path, monkeypatch):
    cfg = {
        'experiment_id': 'test', 'dataset': 'BNCI2014004', 'folds': list(range(9)),
        'seeds': [666, 667, 668], 'selection_seed': 666,
        'conditions': ['dml_cross_mcc'], 'temperature': 2.0,
        'lambdas': [0.25, 0.5], 'pair': 'toy',
        'pairs': {'toy': {'epochs': 2, 'batch_size': 4}},
        'output_root': str(tmp_path / 'outputs'),
    }
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(yaml.safe_dump(cfg))
    subjects = np.repeat(np.arange(9), 2)
    y = torch.tensor([0, 1] * 9)
    x = torch.tensor(np.tile([[1., 0.], [0., 1.]], (9, 1)), dtype=torch.float32)
    uids = np.array([f'trial_{i}' for i in range(18)])
    identity = {'config_sha256': runner.sha256_file(config_path), 'source_manifest_sha256': 'source',
                'big_input_manifest_sha256': 'big', 'small_input_manifest_sha256': 'small',
                'pretrained_sha256': 'pretrained'}
    monkeypatch.setattr(runner, 'load_data', lambda cfg: (x, x.clone(), y, subjects, uids, identity))
    monkeypatch.setattr(runner, 'require_external_output', lambda path: Path(path))
    monkeypatch.setattr(runner.torch, 'set_num_threads', lambda n: None)
    monkeypatch.setattr(runner.torch, 'set_num_interop_threads', lambda n: None)

    def build(cfg, seed, device):
        torch.manual_seed(seed)
        models = [torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)]
        opts = [torch.optim.Adam(m.parameters(), lr=0.01) for m in models]
        schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=2) for o in opts]
        return [Adapter(), Adapter()], models, opts, schedulers

    monkeypatch.setattr(runner, 'build', build)

    def run(stage, seed=666, value=0.25, stop_file=None):
        argv = ['runner', '--config', str(config_path), '--stage', stage,
                                         '--fold', '0', '--seed', str(seed), '--cpu',
                                         '--condition', 'dml_cross_mcc', '--lambda-value', str(value)]
        if stop_file:
            argv.extend(['--stop-file', str(stop_file)])
        monkeypatch.setattr(sys, 'argv', argv)
        runner.main()

    stop = tmp_path / 'stop'
    stop.touch()
    with pytest.raises(SystemExit) as interrupted:
        run('tune', value=0.25, stop_file=stop)
    assert interrupted.value.code == 75
    checkpoint = tmp_path / 'outputs/candidates/dml_cross_mcc/fold_0/lambda_0.25/state.pt'
    assert torch.load(checkpoint, map_location='cpu', weights_only=False)['epoch'] == 1
    stop.unlink()
    for value in cfg['lambdas']:
        run('tune', value=value)
    run('select')
    selection_path = tmp_path / 'outputs/selection/dml_cross_mcc/fold_0.json'
    selected = json.loads(selection_path.read_text())['lambda']
    assert selected in cfg['lambdas']
    for seed in (667, 668):
        run('replicate', seed=seed)
    for seed in cfg['seeds']:
        run('evaluate', seed=seed)
        output = tmp_path / f'outputs/dml_cross_mcc/fold_0/seed_{seed}'
        result = json.loads((output / 'evaluation.json').read_text())
        assert result['seed'] == seed and result['lambda'] == selected
        assert (output / 'predictions.npz').exists()
    # A completed experiment must skip training/evaluation even after models are pruned.
    for value in cfg['lambdas']:
        run('tune', value=value)
    run('select')
    for seed in (667, 668):
        run('replicate', seed=seed)
    for seed in cfg['seeds']:
        run('evaluate', seed=seed)
    assert not list((tmp_path / 'outputs').rglob('state.pt'))
    assert not list((tmp_path / 'outputs').rglob('best.pt'))
