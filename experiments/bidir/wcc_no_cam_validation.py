"""Versioned completion reader for replay and isolated CE RNG schemas.

The frozen protocol and numerical runner remain byte-for-byte unchanged. This
reader corrects their completion-only parity field assumption, retaining every
training identity and validating MIRepNet against its actual isolated CE hash.
"""
from pathlib import Path
import numpy as np
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import wcc_no_cam_protocol as p
from experiments.bidir.wcc_no_cam_protocol import (
    read, folder, expected_module, ref_key, prediction, metrics, verify_folding)


def validate_initial_trace(trace, name, reference):
    recipe = reference['parameters']['randomness']
    if trace['source_protocol'] != recipe:
        raise ValueError('CE initialization/dropout protocol differs')
    if recipe['implementation'] == 'model_isolated_streams_v1':
        expected = reference['identity']['initial_hashes'][name]
        if trace['runtime'] != 'isolated_reference_stream' or trace['initial_model_sha256'] != expected:
            raise ValueError('Isolated CE initialization hash differs')
    elif recipe['implementation'] == 'legacy_pair_global_stream_v1':
        parity = trace.get('native_forward_parity', [])
        if trace['runtime'] != 'independent_replay_of_retained_pair_rng' or not parity or not all(r['exact_logits'] for r in parity):
            raise ValueError('Native forward parity failed')
    else:
        raise ValueError('Unknown retained RNG schema')


def validate_result(frozen, spec):
    path = folder(spec) / 'evaluation.json'
    doc = read(path)
    ident = doc['identity']
    if (doc['job'] != spec or doc['epochs'] != 100 or doc['evaluation_scope'] != 'test'
            or doc['module'] != expected_module(frozen, spec) or ident['module'] != doc['module']
            or ident['frozen_sha256'] != f.digest(frozen) or ident['protocol'] != frozen['protocol']
            or ident['runner_sha256'] != frozen['code_sha256']['experiments/bidir/run_window_class_cam_kd.py']
            or (ident['CPU_threads'], ident['interop_threads'], ident['dataloader_workers']) != (1, 1, 0)
            or ident['environment'] != dict(torch='2.1.0+cu118', cuda='11.8')):
        raise ValueError('No-CAM identity differs')
    refs = frozen['references'][ref_key(spec['pair'], spec['dataset'], spec['subject'], spec['seed'])]
    for i, name in enumerate(spec['pair'].split('_')):
        ref = refs['ce'][name]
        if ident['parameters'][name] != ref['parameters']:
            raise ValueError('Native recipe differs from CE')
        for field in ('source_manifest_sha256', 'train_uid_sha256', 'test_uid_sha256'):
            if ident[field] != ref['identity'][field]:
                raise ValueError('Broadband source/split differs')
        u, y, pred = prediction(path, name)
        a, b, baseline = prediction(ref['path'], name)
        if not np.array_equal(u, a) or not np.array_equal(y, b):
            raise ValueError('Trials differ')
        if metrics(y, pred) != {k: doc['models'][name][k] for k in ('accuracy', 'balanced_accuracy')}:
            raise ValueError('Native metrics disagree with predictions')
        if i == 0 and not np.array_equal(pred, baseline):
            raise ValueError('Teacher left frozen CE trajectory')
        validate_initial_trace(ident['initial'][name], name, ref)
    verify_folding(doc, path)
    if [d['epoch'] for d in doc['diagnostics']] != [1, 10, 20, 50, 100]:
        raise ValueError('Missing calibration diagnostics')
    return doc


POLICY_FILES = ('experiments/bidir/wcc_no_cam_validation.py',
                'experiments/bidir/run_wcc_no_cam_validated.py',
                'experiments/bidir/queue_wcc_no_cam.py',
                'experiments/bidir/report_wcc_no_cam.py')


def install():
    p.validate_result = validate_result


def policy(frozen):
    return dict(schema='completion_reader_v2_isolated_and_replay_rng',
        frozen_sha256=f.digest(frozen), numerical_training_identity_changed=False,
        original_protocol_sha256=frozen['code_sha256']['experiments/bidir/wcc_no_cam_protocol.py'],
        code_sha256={name:f.sha(f.ROOT/name) for name in POLICY_FILES},
        reason='MIRepNet isolated CE records prove initialization by retained initial_hashes, rather than the legacy pair-replay native_forward_parity field. All teacher predictions must still exactly match CE.')


def prepare_policy(frozen):
    path=p.ROOT/'validation_policy.json'
    current=policy(frozen)
    if path.exists() and read(path) != current:
        raise ValueError('Completion validation policy changed')
    f.write_json(path,current)
    return current


def verify_policy(frozen):
    if read(p.ROOT/'validation_policy.json') != policy(frozen):
        raise ValueError('Completion validation policy differs')
