"""Calibration CV wrapper around the retained, unchanged DML-DS numerical worker."""
from __future__ import annotations

import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
            'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[key] = '1'

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import torch

from experiments.bidir import repair_cv_protocol as p
from experiments.storage import require_external_output


def cross_entropy(logits, y):
    logits = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    if logits.ndim != 2 or len(logits) != len(y) or not np.isfinite(logits).all():
        raise ValueError('Invalid retained evaluation logits')
    maximum = logits.max(axis=1)
    values = maximum + np.log(np.exp(logits - maximum[:, None]).sum(axis=1)) - logits[np.arange(len(y)), y]
    return dict(sum=float(values.sum()), count=len(y), mean=float(values.mean()))


class LogitCapture:
    """Capture the actual final forward; no extra forwards or RNG operations."""
    def __init__(self, names):
        self.parts = {name: [] for name in names}

    def wrap(self, adapter, name):
        original = adapter.forward

        def forward(model, x, *args, **kwargs):
            result = original(model, x, *args, **kwargs)
            if not model.training and not torch.is_grad_enabled():
                self.parts[name].append(result[1].detach().cpu().numpy().copy())
            return result

        adapter.forward = forward
        return adapter

    def enrich(self, values):
        count = len(values['y'])
        for name, parts in self.parts.items():
            if not parts:
                raise ValueError('Final evaluation logits were not captured')
            logits = np.concatenate(parts)[-count:]
            if len(logits) != count or not np.array_equal(logits.argmax(1), values[name]):
                raise ValueError('Captured logits do not match the actual saved predictions')
            values['logits__' + name] = logits
        return values


def finish(out, s, runtime_spec, smoke):
    path = out / 'evaluation.json'
    doc = json.loads(path.read_text())
    if doc.get('runtime_job', doc['job']) != runtime_spec:
        raise ValueError('Retained numerical specification changed')
    if doc['predictions_sha256'] != p.sha(out / 'predictions.npz'):
        raise ValueError('Retained prediction bytes changed')
    losses = {}
    with np.load(out / 'predictions.npz', allow_pickle=False) as pred:
        for name in s['pair'].split('_'):
            logits = pred['logits__' + name]
            if not np.array_equal(logits.argmax(1), pred[name]):
                raise ValueError('Retained logits and argmax disagree')
            losses[name] = cross_entropy(logits, pred['y'])
    doc.update(job=s, runtime_job=runtime_spec, validation_cross_entropy=losses,
               predictions_sha256=p.sha(out / 'predictions.npz'))
    if s['phase'] == 'final':
        doc['test_cross_entropy'] = doc.pop('validation_cross_entropy')
    else:
        doc['inner_folds'] = 3; doc['inner_fold'] = s['inner_fold']
    p.write_json(path, doc)
    if not smoke:
        p.write_json(out / 'completion.json', dict(job_id=s['id'],
            evaluation_sha256=p.sha(path), predictions_sha256=p.sha(out / 'predictions.npz')))


def run(s, c, frozen, gpu, out, smoke=False, stop_after=None):
    from experiments.bidir import run_repair_eight as worker
    cfg, spec = worker.runtime(s, frozen)
    cfg.update(inner_folds=3, inner_validation_fraction=1 / 3)
    if (out / 'evaluation.json').exists():
        finish(out, s, spec, smoke)
        return
    original_split = worker.inner_split

    def split(outer, seed, ignored_cfg, phase):
        result = p.split_calibration(outer, seed, c, s.get('inner_fold'), phase)
        if phase == 'search':
            record = frozen['inner_splits'][f"{s['dataset']}:{s['subject']}:{seed}"]['folds'][s['inner_fold']]
            if (p.uid_hash(result['trial_uid_cal'].tolist()) != record['train_uid_sha256'] or
                p.uid_hash(result['trial_uid_test'].tolist()) != record['validation_uid_sha256']):
                raise ValueError('Actual fold differs from its immutable manifest')
        return result

    worker.inner_split = split
    capture = LogitCapture(s['pair'].split('_'))
    original_adapter = worker.make_adapter

    def adapter(name, *args, **kwargs):
        return capture.wrap(original_adapter(name, *args, **kwargs), name)

    worker.make_adapter = adapter
    legacy_module = None; original_models = None
    if s['parameters']['training_implementation'] in ('pair', 'attention_all', 'repair_legacy'):
        from experiments.bidir import run_dml_ds_cross_hfd_all as legacy_module
        original_models = legacy_module.make_models

        def make_models(*args, **kwargs):
            result = original_models(*args, **kwargs)
            for name, model_adapter in zip(s['pair'].split('_'), result[0]):
                capture.wrap(model_adapter, name)
            return result

        legacy_module.make_models = make_models
    original_save = np.savez_compressed

    def save(file, *args, **values):
        if Path(file).name == 'predictions.tmp.npz':
            values = capture.enrich(values)
        return original_save(file, *args, **values)

    np.savez_compressed = save
    try:
        worker.run(spec, cfg, frozen, gpu, out, smoke, stop_after)
    finally:
        np.savez_compressed = original_save
        worker.inner_split = original_split
        worker.make_adapter = original_adapter
        if legacy_module is not None:
            legacy_module.make_models = original_models
    if stop_after is None:
        finish(out, s, spec, smoke)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--resource-marker', default='')
    args = parser.parse_args()
    c = p.settings(); root, report = p.roots(c)
    out = require_external_output(args.folder)
    s = json.loads((out / 'job.json').read_text())
    frozen = json.loads((root / 'frozen.json').read_text())
    if p.fingerprint()[0] != frozen['runtime_sha256'] or s['frozen_hash'] != p.digest(frozen):
        raise ValueError('Frozen CV numerical identity changed')
    if p.digest({k: v for k, v in s.items() if k != 'id'}) != s['id']:
        raise ValueError('CV job digest changed')
    if args.stop_after and not args.smoke:
        parser.error('Interrupted diagnostics are calibration-only')
    if not args.smoke:
        manifest = root / 'final_manifest.json' if s['phase'] == 'final' else report / f"manifest_{s['stage']}.json"
        if s not in json.loads(manifest.read_text())['jobs']:
            raise ValueError('Outside the immutable authorized manifest')
        if p.complete(root, s):
            return
    with (out / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(s, c, frozen, args.gpu, out, args.smoke, args.stop_after)


if __name__ == '__main__':
    main()
