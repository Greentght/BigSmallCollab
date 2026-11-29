"""Audit isolated historical EA identities without changing frozen training code.

No test metric is used in this review. New results must exactly match a fresh
calibration-only EA and independently completed, matched 100-epoch controls.
Original records are retained, including the historical identity discrepancy.
"""
from __future__ import annotations

import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '1'

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from experiments.bidir.budget100 import (
    ARTIFACT, CONFIGS, REPORT, epoch_count, runtime_fingerprint, sha,
    verify_completion, write_json,
)

OLD_EA = 'ffb415ef18d696eb695d719f020fb1409b5470b3eb904fadce8434f2edd19105'
CANONICAL_EA = 'e078d230343eb85db4734ce6cce97dbd4025dae4f993184d0ee6ea82a537c5f0'
# Exactly two historical records share this inconsistent identity. These are
# explicit exceptions, not a relaxation of the general replay verifier.
REVIEWABLE = {
    '8c38cec2c96e241e058e45835ca50798e6ce8462783a6a439d71ef2dbb5003f5',
    'eac77f87770aa97a621a55083396380eb3881e56e28d0c0d0bc6e0658d2aaba6',
}


def validate_identity(original, current, original_ea, canonical_ea):
    for key in ('dataset', 'pair', 'subject', 'seed', 'source_manifest_sha256',
                'train_uid_sha256', 'test_uid_sha256'):
        if key not in original or key not in current or original[key] != current[key]:
            raise ValueError(f'Review identity differs at {key}')
    for key in ('initial_model_sha256', 'initial_head_sha256', 'initial_hashes',
                'pretrained_sha256', 'normalization'):
        if key in original and original[key] != current.get(key):
            raise ValueError(f'Review identity differs at {key}')
    if original.get('mirepnet_ea_sha256') != original_ea:
        raise ValueError('Unexpected historical EA; requires a separate audit')
    if current.get('mirepnet_ea_sha256') != canonical_ea:
        raise ValueError('Current EA differs from canonical calibration EA')


def verify_predictions(path, source):
    with np.load(path.parent / 'predictions.npz', allow_pickle=False) as p:
        y, uids = p['y'], p['uids'].tolist()
        if len(set(uids)) != len(y): raise ValueError('Invalid trial identities')
        if any(p[k].shape != y.shape for k in p.files if k not in ('uids', 'y')):
            raise ValueError('Invalid standalone prediction shape')
        with np.load(source.parent / 'predictions.npz', allow_pickle=False) as old:
            if uids != old['uids'].tolist() or not np.array_equal(y, old['y']):
                raise ValueError('Historical evaluation trials or labels differ')


def context(manifest, identity):
    from experiments.bidir.run_dml_ds_cross_hfd_all import source_and_split
    from experiments.bidir.run_dml_ds_cross_hfd_fewshot import uid_hash
    from experiments.distill.run_fewshot_structure_kd import _fit_ea, _sha256_array

    cfg = yaml.safe_load((CONFIGS / 'fewshot_dml_ds_pairs.yaml').read_text())
    source, split = source_and_split(identity['dataset'], identity['subject'], identity['seed'], cfg)
    if (source.source_manifest_sha256 != identity['source_manifest_sha256'] or
            uid_hash(split['trial_uid_cal'].tolist()) != identity['train_uid_sha256'] or
            uid_hash(split['trial_uid_test'].tolist()) != identity['test_uid_sha256']):
        raise ValueError('Fresh calibration source or UID order differs')
    matrices = [_fit_ea(split['x_cal_raw']) for _ in range(2)]
    canonical = _sha256_array(matrices[0])
    if _sha256_array(matrices[1]) != canonical: raise ValueError('EA recomputation is unstable')
    references = []
    for job in manifest['jobs']:
        if (job['family'] != 'dml_ds_fewshot_pairs_v1' or
                not job['pair'].startswith('mirepnet_') or
                any(job[k] != identity[k] for k in ('dataset', 'subject', 'seed')) or
                not verify_completion(job)):
            continue
        path = Path(job['output']) / 'evaluation.json'
        d = json.loads(path.read_text())['identity']
        if all(d.get(k) == identity[k] for k in
               ('source_manifest_sha256', 'train_uid_sha256', 'test_uid_sha256')):
            if d.get('mirepnet_ea_sha256') != canonical:
                raise ValueError('A matched completed 100-epoch control disagrees with canonical EA')
            references.append({'path': str(path), 'sha256': sha(path),
                               'condition': job['condition'], 'pair': job['pair']})
    if (len(references) < 2 or
            {r['condition'] for r in references} != {'none', 'dml_ds'}):
        raise ValueError('Need independent completed CE and DML-DS reference results')
    return {'canonical_ea_sha256': canonical,
            'calibration_array_sha256': _sha256_array(split['x_cal_raw']),
            'calibration_count': len(split['y_cal']), 'references': references,
            'fitting_scope': 'calibration_only', 'test_scores_used_for_selection': False}


def frozen_manifest():
    controller = json.loads((REPORT / 'controller.json').read_text())
    path = REPORT / 'manifest.json'
    frozen = runtime_fingerprint()[0]
    if (frozen != controller['identity']['runtime_sha256'] or
            sha(path) != controller['identity']['manifest_sha256']):
        raise ValueError('Frozen implementation or manifest changed')
    return json.loads(path.read_text()), frozen


def audit_job(job_id):
    if job_id not in REVIEWABLE: raise ValueError('No reviewed historical EA exception for this job')
    manifest, frozen = frozen_manifest()
    job = next(j for j in manifest['jobs'] if j['id'] == job_id)
    if (job['dataset'], job['pair'], job['subject'], job['seed']) != (
            'BNCI2014001-4', 'mirepnet_eegnet', 8, 667):
        raise ValueError('Unexpected exception identity')
    source = Path(job['source_evaluation']); path = Path(job['output']) / 'evaluation.json'
    if sha(source) != job['source_sha256']: raise ValueError('Historical source changed')
    old, current = json.loads(source.read_text()), json.loads(path.read_text())
    if epoch_count(current) != 100 or current['identity'].get('smoke'):
        raise ValueError('Review requires an actual formal 100-epoch result')
    validate_identity(old['identity'], current['identity'], OLD_EA, CANONICAL_EA)
    verify_predictions(path, source)
    evidence = context(manifest, current['identity'])
    if evidence['canonical_ea_sha256'] != CANONICAL_EA: raise ValueError('Canonical EA changed')
    review = {'job_id': job_id, 'historical_source': str(source),
              'historical_source_sha256': sha(source), 'historical_ea_sha256': OLD_EA,
              'evaluation_sha256': sha(path), 'predictions_sha256': sha(path.parent / 'predictions.npz'),
              'runtime_sha256': frozen, 'reviewer_sha256': sha(Path(__file__)), **evidence,
              'interpretation': '100-epoch method comparisons use matched canonical calibration EA; '
                                'this record is not a strict epoch-only comparison with its historical 20-epoch source.'}
    certificate = path.parent / 'budget100_ea_review.json'; write_json(certificate, review)
    write_json(REPORT / 'ea_identity_reviews' / (job_id + '.json'), review)
    write_json(path.parent / 'budget100_completion.json', {
        'job_id': job_id, 'epochs': 100, 'source_epochs': 20, 'runtime_sha256': frozen,
        'source_evaluation': str(source), 'evaluation_sha256': sha(path),
        'predictions_sha256': sha(path.parent / 'predictions.npz'), 'complete': True,
        'ea_review_sha256': sha(certificate),
    })
    print('Audited canonical-EA completion:', job_id, flush=True)


def replace_control():
    manifest, frozen = frozen_manifest()
    recovery = json.loads((REPORT / 'ea_identity_recovery.json').read_text())['position_ce100']
    source = Path(recovery['source']); path = Path(recovery['output']) / 'evaluation.json'
    old, new = json.loads(source.read_text()), json.loads(path.read_text())
    if epoch_count(old) != 100 or epoch_count(new) != 100: raise ValueError('Expected CE100 controls')
    expected = '23540563a701b876ca5c6daf447ba8686072ec834642f8b27f0c9d49b162efb1'
    validate_identity(old['identity'], new['identity'],
        'db0d431e7a85b18cb03150d97435577128bb5413763d101f199f6e157d7f5218', expected)
    verify_predictions(path, source)
    evidence = context(manifest, new['identity'])
    if evidence['canonical_ea_sha256'] != expected: raise ValueError('Incorrect repaired CE100 EA')
    record = {'replacement': str(path), 'source_sha256': sha(source), 'replacement_sha256': sha(path),
              'runtime_sha256': frozen, 'reviewer_sha256': sha(Path(__file__)), **evidence}
    write_json(REPORT / 'reused_100epoch_overrides.json', {str(source): record})
    print('Replayed CE100 control uses the matched calibration EA.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--job-id')
    group.add_argument('--replace-control', action='store_true')
    args = parser.parse_args()
    if args.replace_control: replace_control()
    else: audit_job(args.job_id)


if __name__ == '__main__': main()
