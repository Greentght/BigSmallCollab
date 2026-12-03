"""Reuse the unchanged CV training core, retaining each setting's RNG path."""
from __future__ import annotations

import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
            'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[key] = '1'

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.bidir import dml_four_protocol as p
from experiments.storage import require_external_output


@contextmanager
def numerical_core(s):
    from experiments.bidir import run_repair_cv as cvworker, run_repair_eight as kernel
    old_protocol, old_check = cvworker.p, kernel.check_initial
    cvworker.p = p

    def check(identity, context, legacy):
        if s['pair'] != 'mirepnet_ifnet': return old_check(identity, context, legacy)
        ref = context['baseline']; path = Path(ref['evaluation'])
        if p.sha(path) != ref['evaluation_sha256']: raise ValueError('MI initialization evidence changed')
        original = json.loads(path.read_text())['identity']
        expected = [original['initial_hashes'][name] for name in s['pair'].split('_')]
        if identity['initial_model_sha256'] != expected:
            raise ValueError('MI or IFNet initialization differs from the retained DML-DS')
        relative = 'collab/dml_ds_heads.py'
        if p.sha(p.ROOT / relative) != original['code_sha256'][relative]:
            raise ValueError('MI auxiliary-head implementation differs from its original run')
        # Old MI records retain model hashes only. Do not invent historical head hashes.
        identity['initial_head_evidence'] = 'recorded_this_run; original seeded-head algorithm verified by preflight'

    kernel.check_initial = check
    try: yield cvworker, kernel
    finally: cvworker.p, kernel.check_initial = old_protocol, old_check


def state_digest(state, legacy):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        value = value.detach().cpu().contiguous(); array = value.numpy()
        h.update(name.encode()); h.update(str(array.dtype if legacy else value.dtype).encode())
        h.update(str(array.shape).encode()); h.update(array.tobytes())
    return h.hexdigest()


def original_parity(s, c, frozen, gpu, out, kernel):
    """Two calibration-only epochs against the original MI/pair implementations."""
    base = frozen['recipes'][s['pair'] + ':' + s['dataset']]
    if base['training_implementation'] not in ('mirepnet', 'pair'):
        return
    import importlib
    from experiments.bidir.final_dml_reproduce import single_interop_request
    legacy = base['training_implementation'] == 'pair'
    old = importlib.import_module('experiments.bidir.' +
        ('run_dml_ds_fewshot_pairs' if legacy else 'run_mirepnet_fewshot_8_30'))
    cfg, spec = kernel.runtime(s, frozen)
    cfg.update(batch_size=s['parameters']['batch_size'],
               gradient_probe_epochs=[1, 10, 50, 100])
    reference = out / 'original_reference'; reference.mkdir(exist_ok=True)
    captured = {}; save_name = 'atomic_save' if legacy else 'atomic_torch'
    original_save = getattr(old, save_name); original_randperm = torch.randperm
    split_name = '_split_subject' if legacy else 'data_for'; original_split = getattr(old, split_name)

    def save(path, value):
        if value['epoch'] == 2:
            captured.update(models=[state_digest(m, legacy) for m in value['models']],
                            heads=[state_digest(h, legacy) for h in value['heads']])
        original_save(path, value)

    def split(*args, **kwargs):
        if legacy:
            return p.split_calibration(original_split(*args, **kwargs), s['seed'], c, s['inner_fold'], 'search')
        source, outer, _, _ = original_split(*args, **kwargs)
        value = p.split_calibration(outer, s['seed'], c, s['inner_fold'], 'search')
        return source, value, value['trial_uid_cal'].tolist(), value['trial_uid_test'].tolist()

    # The existing smoke core intentionally updates at most two batches/epoch.
    def randperm(*args, **kwargs):
        return original_randperm(*args, **kwargs)[:2 * s['parameters']['batch_size']]

    args = SimpleNamespace(dataset=s['dataset'], pair=s['pair'], subject=s['subject'], seed=s['seed'],
        gpu=gpu, smoke=True, cpu=False, stop_after=None, condition='dml_ds', kind='dml_ds',
        student=s['pair'].split('_')[1])
    setattr(old, save_name, save); setattr(old, split_name, split); torch.randperm = randperm
    try:
        if not legacy: cfg['teacher_training'] = cfg['teacher_training']['mirepnet']
        with single_interop_request(torch): old.run(args, cfg, reference)
    finally:
        setattr(old, save_name, original_save); setattr(old, split_name, original_split)
        torch.randperm = original_randperm
    actual = json.loads((out / 'evaluation.json').read_text())
    if actual['final_model_sha256'] != captured.get('models') or actual['final_head_sha256'] != captured.get('heads'):
        raise ValueError('D0 numerical weights differ from the original implementation')
    with np.load(out / 'predictions.npz', allow_pickle=False) as a, np.load(reference / 'predictions.npz', allow_pickle=False) as b:
        for name in ('uids', 'y'): np.testing.assert_array_equal(a[name], b[name])
        for name, role in zip(s['pair'].split('_'), ('big', 'small')):
            np.testing.assert_array_equal(a[name], b[role] if legacy else b[name])
    p.write_json(out / 'baseline_parity.json', dict(status='passed', method='dml_ds',
        original_kernel=base['training_implementation'], calibration_only=True,
        checks=['same initialization and RNG', 'identical two-epoch model/head weights', 'identical predictions']))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, required=True); parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--smoke', action='store_true'); parser.add_argument('--stop-after', type=int)
    parser.add_argument('--reference-parity', action='store_true'); parser.add_argument('--resource-marker', default='')
    args = parser.parse_args(); c = p.settings(); root, report = p.roots()
    out = require_external_output(args.folder); s = json.loads((out / 'job.json').read_text())
    frozen = json.loads((root / 'frozen.json').read_text())
    if p.fingerprint()[0] != frozen['runtime_sha256'] or s['frozen_hash'] != p.digest(frozen):
        raise ValueError('Frozen DML-DS numerical identity changed')
    if p.digest({k: v for k, v in s.items() if k != 'id'}) != s['id'] or s['method'] != 'dml_ds':
        raise ValueError('Job identity or authorized method changed')
    if (args.stop_after or args.reference_parity) and not args.smoke: parser.error('Diagnostics are calibration-only')
    if not args.smoke:
        path = root / 'final_manifest.json' if s['phase'] == 'final' else report / 'manifest_D.json'
        if s not in json.loads(path.read_text())['jobs']: raise ValueError('Outside the immutable DML-DS plan')
        if p.complete(root, s): return
    with (out / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with numerical_core(s) as (cvworker, kernel):
            cvworker.run(s, c, frozen, args.gpu, out, args.smoke, args.stop_after)
            if args.reference_parity and args.stop_after is None:
                original_parity(s, c, frozen, args.gpu, out, kernel)


if __name__ == '__main__': main()
