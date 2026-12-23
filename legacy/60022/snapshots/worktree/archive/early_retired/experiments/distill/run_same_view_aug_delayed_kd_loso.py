"""Same-view online augmentation and delayed logits KD for BNCI2014004 LOSO."""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.linalg import fractional_matrix_power
from scipy.stats import wilcoxon
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             cohen_kappa_score, confusion_matrix, log_loss)
from torch.nn import functional as F

from collab.sample_utility import student_loss
from collab.same_view_augmentation import (AUGMENTATION_VERSION,
                                           array_uid_sha256,
                                           augment_batch_by_uid)
from data.preproc import bandpass
from experiments.distill import sample_utility_protocol as prior_protocol
from experiments.distill import run_sample_utility_adaptive_rl_loso as prior_runner
from experiments.storage import (DATA_CACHE_ROOT, RESULTS_ROOT, WEIGHTS_ROOT,
                                 require_external_output, resolve_local_file)
from models import get_adapter


DEFAULT_CONFIG = ROOT / 'configs/experiments/loso/same_view_aug_delayed_kd_loso_seed666.yaml'
PROTOCOL_ID = 'same_view_aug_delayed_kd_loso_seed666'
CONDITIONS = ('BASE_CE', 'DELAYED_KD_ALL', 'AUG_CE', 'DELAYED_KD_SAME_AUG')
NEW_CONDITIONS = ('AUG_CE', 'DELAYED_KD_SAME_AUG')
EPOCHS = 100
WARMUP_EPOCHS = 10


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(DEFAULT_CONFIG))
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--diagnostics-only', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--folds', nargs='+', type=int, default=None,
                        help='zero-based target indices; default is all nine')
    parser.add_argument('--epochs', type=int, default=None,
                        help='smoke total epoch count; formal training is fixed at 100')
    parser.add_argument('--conditions', nargs='+', choices=NEW_CONDITIONS, default=None)
    parser.add_argument('--gpu', type=int, default=None,
                        help='logical CUDA index; omit to run on CPU')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--output-root', default=None,
                        help='external output root; use /tmp for smoke runs')
    parser.add_argument('--cpu-threads', type=int, default=1)
    parser.add_argument('--no-report', action='store_true')
    return parser.parse_args()


def device_for(gpu):
    if gpu is None:
        return torch.device('cpu')
    if not torch.cuda.is_available():
        raise RuntimeError('--gpu requested but CUDA is unavailable')
    if gpu < 0 or gpu >= torch.cuda.device_count():
        raise ValueError(f'invalid logical GPU index {gpu}')
    torch.cuda.set_device(gpu)
    return torch.device(f'cuda:{gpu}')


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    return value


def _sha256_json(value):
    blob = json.dumps(_jsonable(value), sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(blob).hexdigest()


def _write_json(path, value):
    prior_protocol.atomic_json(path, _jsonable(value))


def _write_yaml(path, value):
    path = require_external_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    safe = _jsonable(value)
    temp = path.with_name(f'.{path.name}.tmp-{os.getpid()}')
    temp.write_text(yaml.safe_dump(safe, sort_keys=False, allow_unicode=True))
    os.replace(temp, path)


def _output_roots(config, output_override=None):
    if output_override:
        root = require_external_output(Path(output_override))
        return {
            'results': root,
            'cache': require_external_output(root / 'cache'),
            'weights': require_external_output(root / 'weights'),
        }
    return {
        'results': require_external_output(RESULTS_ROOT / 'distill' / PROTOCOL_ID),
        'cache': require_external_output(DATA_CACHE_ROOT / PROTOCOL_ID / 'BNCI2014004'),
        'weights': require_external_output(WEIGHTS_ROOT / PROTOCOL_ID),
    }


def _fold_output_paths(roots, key):
    paths = {'key': key,
             'results': roots['results'] / 'folds' / key,
             'cache': roots['cache'] / key,
             'weights': roots['weights'] / key}
    for name in ('results', 'cache', 'weights'):
        paths[name] = require_external_output(paths[name])
    return paths


def _load_config(path):
    raw = yaml.safe_load(Path(path).read_text())
    if raw.get('protocol_id') != PROTOCOL_ID:
        raise ValueError('config protocol_id does not match the runner')
    if raw.get('conditions') != list(CONDITIONS):
        raise ValueError(f'conditions must be {list(CONDITIONS)}')
    if raw.get('augmentation', {}).get('version') != AUGMENTATION_VERSION:
        raise ValueError('augmentation version does not match the implementation')
    if float(raw.get('augmentation', {}).get('alpha', -1)) != 0.05:
        raise ValueError('pilot augmentation alpha is fixed at 0.05')
    return raw


def _load_prior(raw_config):
    device = torch.device('cpu')
    prior_resolved, spec, snapshot = prior_protocol.load_resolved_config(
        prior_protocol.CONFIG_PATH, device)
    if prior_resolved['resolved_config_sha256'] != raw_config['loss']['prior_config_sha256']:
        raise RuntimeError('prior resolved config hash differs from the locked pilot hash')
    recorded_path = resolve_local_file(raw_config['reuse']['resolved_config'])
    recorded = yaml.safe_load(recorded_path.read_text())
    if recorded.get('resolved_config_sha256') != prior_resolved['resolved_config_sha256']:
        raise RuntimeError('recomputed prior config identity differs from its resolved.yaml')
    actual = {'lam_kd': float(prior_resolved['loss']['lam_kd']),
              'temperature': float(prior_resolved['loss']['temperature']),
              'ce_weight': float(prior_resolved['loss']['ce_weight']),
              'batch_size': int(prior_resolved['student_config']['batch_size']),
              'student_config': prior_resolved['student_config'],
              'student_optimizer_defaults': prior_resolved['optimizer_defaults']['student'],
              'teacher_config': prior_resolved['teacher_config'],
              'prior_resolved_config_sha256': prior_resolved['resolved_config_sha256']}
    if actual['lam_kd'] != float(raw_config['loss']['expected_lam_kd']) or \
            actual['temperature'] != float(raw_config['loss']['expected_temperature']):
        raise RuntimeError(f'pilot KD values differ from config expectations: {actual}')
    source = prior_protocol.load_data(spec, snapshot, prior_resolved['source_hashes'])
    return prior_resolved, spec, snapshot, source, actual


def _load_schedule(path, expected_uids, expected_sha):
    with np.load(resolve_local_file(path), allow_pickle=False) as archive:
        flat = np.asarray(archive['indices'], dtype=np.int64)
        batch_offsets = np.asarray(archive['batch_offsets'], dtype=np.int64)
        epoch_offsets = np.asarray(archive['epoch_offsets'], dtype=np.int64)
        logged_uid_order_hash = str(archive['uid_schedule_sha256'].item())
    if epoch_offsets.shape != (EPOCHS + 1,):
        raise RuntimeError(f'train schedule must have {EPOCHS} epochs: {path}')
    schedule = []
    uid_digest = hashlib.sha256()
    for epoch in range(EPOCHS):
        batches = []
        for batch_id in range(epoch_offsets[epoch], epoch_offsets[epoch + 1]):
            start, stop = batch_offsets[batch_id:batch_id + 2]
            batch = flat[start:stop]
            batches.append(batch)
            uid_digest.update(np.asarray(expected_uids[batch], dtype=np.int64).tobytes())
        schedule.append(batches)
    schedule_sha = prior_runner._schedule_hash(schedule, expected_uids)
    if schedule_sha != expected_sha:
        raise RuntimeError(f'train schedule hash mismatch: {path}')
    if not schedule or len(schedule) != EPOCHS:
        raise RuntimeError('invalid schedule epoch count')
    if logged_uid_order_hash != uid_digest.hexdigest():
        raise RuntimeError(f'train schedule UID order hash mismatch: {path}')
    for epoch, batches in enumerate(schedule, start=1):
        flat_epoch = np.concatenate(batches)
        if len(flat_epoch) != len(expected_uids) or not np.array_equal(
                np.sort(flat_epoch), np.arange(len(expected_uids))):
            raise RuntimeError(f'epoch {epoch} is not an exact train UID permutation')
    return schedule, schedule_sha


def _validate_prior_prediction(cell, split, condition, feedback, fold):
    pred_path, metrics_path = cell / 'predictions.npz', cell / 'metrics.json'
    if not pred_path.is_file() or not metrics_path.is_file():
        raise FileNotFoundError(f'{condition} is missing target predictions or metrics: {cell}')
    with np.load(resolve_local_file(pred_path), allow_pickle=False) as prediction:
        if (not np.array_equal(prediction['uids'], split['test']['uids'])
                or not np.array_equal(prediction['y'], split['test']['y'])):
            raise RuntimeError(f'{condition} target UID/label mismatch: {pred_path}')
        for key in ('logits', 'probabilities', 'predictions'):
            if len(prediction[key]) != len(split['test']['y']):
                raise RuntimeError(f'{condition} prediction row count mismatch: {pred_path}')
    metrics = json.loads(metrics_path.read_text())
    expected = {'condition': condition, 'target_subject': fold + 1,
                'feedback_subject': feedback + 1, 'n_test': len(split['test']['y']),
                'test_uid_sha256': prior_protocol.hash_uids(split['test']['uids'])}
    if any(metrics.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f'{condition} metric provenance mismatch: {metrics_path}')
    return metrics


def _audit_fold(fold, source, prior_resolved, roots):
    x, y, subjects, uids, local_uids, records, _meta, _raw, source_hashes = source
    feedback, split = prior_protocol.split_fold(x, y, subjects, uids,
                                                local_uids, records, fold)
    split_manifest = prior_protocol.split_manifest(
        fold, feedback, split, source_hashes, prior_resolved)
    prior_paths = prior_protocol.fold_paths(fold, feedback,
                                            split_manifest['split_sha256'])
    new_paths = _fold_output_paths(roots, prior_paths['key'])
    split_path = prior_paths['cache'] / 'split_manifest.json'
    saved_split = json.loads(resolve_local_file(split_path).read_text())
    if saved_split.get('split_sha256') != split_manifest['split_sha256']:
        raise RuntimeError(f'prior split manifest differs from current canonical split: {split_path}')
    if saved_split.get('split_uid_sha256') != split_manifest['split_uid_sha256']:
        raise RuntimeError(f'prior split UIDs differ from current canonical split: {split_path}')
    if set(split_manifest['train_subject_ids']) & {
            int(split_manifest['feedback_subject_id']) - 1,
            int(split_manifest['target_subject_id']) - 1}:
        raise RuntimeError('feedback or target subject entered D_train')

    teacher_found = prior_protocol.validate_teacher(
        prior_paths['weights'], split['train']['uids'], split['train']['y'])
    if teacher_found is None:
        raise FileNotFoundError(f'missing seven-source Teacher in {prior_paths["weights"]}')
    teacher_cache, teacher_provenance, teacher_checkpoint = teacher_found
    expected_teacher = {
        'target_subject_id': fold + 1,
        'feedback_subject_id': feedback + 1,
        'train_uid_sha256': prior_protocol.hash_uids(split['train']['uids']),
        'train_subject_ids': sorted(np.unique(split['train']['subjects']).astype(int).tolist()),
        'epochs': int(prior_resolved['teacher_config']['epochs']),
        'initial_checkpoint_sha256': prior_resolved['pretrained_checkpoint']['sha256'],
    }
    if any(teacher_provenance.get(k) != v for k, v in expected_teacher.items()):
        raise RuntimeError(f'Teacher provenance mismatch for fold {fold}: {teacher_provenance}')
    teacher_model_hash = prior_runner.state_hash(teacher_checkpoint['model'])

    warmup_path = prior_paths['weights'] / 'warmup_epoch10.pt'
    warmup = torch.load(resolve_local_file(warmup_path), map_location='cpu',
                        weights_only=False)
    required_warmup = ('model', 'optimizer', 'scheduler', 'rng', 'history',
                       'schedule_sha256', 'warmup_state_sha256', 'train_uid_sha256')
    if any(key not in warmup for key in required_warmup):
        raise RuntimeError(f'warm-up checkpoint lacks continuation state: {warmup_path}')
    if (warmup.get('epoch') != WARMUP_EPOCHS
            or warmup.get('train_uid_sha256') != prior_protocol.hash_uids(split['train']['uids'])
            or warmup.get('resolved_config_sha256') != prior_resolved['resolved_config_sha256']
            or warmup.get('warmup_state_sha256') != prior_runner.state_hash(warmup['model'])):
        raise RuntimeError(f'warm-up identity/state mismatch: {warmup_path}')
    schedule_path = prior_paths['cache'] / 'train_schedule.npz'
    schedule, schedule_sha = _load_schedule(
        schedule_path, split['train']['uids'], warmup['schedule_sha256'])

    control_records = {}
    for condition in ('BASE_CE', 'DELAYED_KD_ALL'):
        cell = prior_paths['results'] / condition
        manifest_path = cell / 'manifest.json'
        checkpoint_path = cell / 'checkpoint_final.pt'
        history_path = cell / 'history.json'
        for required in (manifest_path, checkpoint_path, history_path):
            if not required.is_file():
                raise FileNotFoundError(f'incomplete reusable control {condition}: {required}')
        manifest = json.loads(manifest_path.read_text())
        if (manifest.get('status') != 'complete'
                or manifest.get('condition') != condition
                or manifest.get('final_epoch') != EPOCHS
                or manifest.get('target_subject_id') != fold + 1
                or manifest.get('feedback_subject_id') != feedback + 1
                or manifest.get('train_uid_sha256') != prior_protocol.hash_uids(split['train']['uids'])
                or manifest.get('warmup_state_sha256') != warmup['warmup_state_sha256']
                or manifest.get('schedule_sha256') != schedule_sha
                or manifest.get('resolved_config_sha256') != prior_resolved['resolved_config_sha256']):
            raise RuntimeError(f'reusable control provenance mismatch: {manifest_path}')
        checkpoint = torch.load(resolve_local_file(checkpoint_path), map_location='cpu',
                                weights_only=False)
        model_hash = prior_runner.state_hash(checkpoint['model'])
        if (checkpoint.get('run_fingerprint') != manifest.get('run_fingerprint')
                or checkpoint.get('final_epoch') != EPOCHS
                or checkpoint.get('final_model_sha256') != model_hash
                or manifest.get('final_model_sha256') != model_hash):
            raise RuntimeError(f'reusable control checkpoint identity mismatch: {checkpoint_path}')
        history = json.loads(history_path.read_text())
        if [row.get('epoch') for row in history] != list(range(WARMUP_EPOCHS + 1, EPOCHS + 1)):
            raise RuntimeError(f'reusable control history is incomplete: {history_path}')
        metrics = _validate_prior_prediction(cell, split, condition, feedback, fold)
        control_records[condition] = {
            'manifest': manifest, 'metrics': metrics,
            'checkpoint_path': str(checkpoint_path),
            'checkpoint_sha256': prior_protocol.sha256_file(checkpoint_path),
            'history_path': str(history_path),
            'prediction_path': str(cell / 'predictions.npz'),
        }

    if (control_records['BASE_CE']['manifest']['run_fingerprint']
            == control_records['DELAYED_KD_ALL']['manifest']['run_fingerprint']):
        raise RuntimeError('the two prior controls unexpectedly share a run fingerprint')
    source_counts = {name: len(split[name]['y']) for name in ('train', 'feedback', 'test')}
    return {
        'fold': fold, 'key': prior_paths['key'],
        'target_subject_id': fold + 1, 'feedback_subject_id': feedback + 1,
        'train_subject_ids': sorted(np.unique(split['train']['subjects']).astype(int).tolist()),
        'split_sha256': split_manifest['split_sha256'],
        'split_uid_sha256': split_manifest['split_uid_sha256'],
        'split_counts': source_counts,
        'teacher_checkpoint': str(prior_paths['weights'] / 'teacher_final.pt'),
        'teacher_checkpoint_model_sha256': teacher_model_hash,
        'teacher_provenance': teacher_provenance,
        'teacher_train_cache_sha256': prior_protocol.sha256_file(
            prior_paths['weights'] / 'teacher_train.npz'),
        'warmup_checkpoint': str(warmup_path),
        'warmup_state_sha256': warmup['warmup_state_sha256'],
        'schedule_sha256': schedule_sha,
        'controls': control_records,
        'prior_paths': {k: str(v) for k, v in prior_paths.items()
                        if isinstance(v, Path)},
        'new_paths': {k: str(v) for k, v in new_paths.items()
                      if isinstance(v, Path)},
    }


def audit_reuse(config, roots, *, training_device='cpu', write=True):
    prior_resolved, spec, snapshot, source, effective = _load_prior(config)
    if prior_resolved['resolved_config_sha256'] != config['loss']['prior_config_sha256']:
        raise RuntimeError('resolved KD config hash changed after load')
    fold_audits = [_audit_fold(fold, source, prior_resolved, roots)
                   for fold in range(9)]
    if len({item['split_sha256'] for item in fold_audits}) != 9:
        raise RuntimeError('expected nine distinct LOSO split manifests')
    prior_root = Path(config['reuse']['resolved_config']).parent
    prior_environment_path = prior_root / 'environment.json'
    prior_execution_path = prior_root / 'execution_snapshot.json'
    prior_environment = (json.loads(prior_environment_path.read_text())
                         if prior_environment_path.is_file() else None)
    prior_execution = (json.loads(prior_execution_path.read_text())
                       if prior_execution_path.is_file() else None)
    model_source_paths = [
        'models/ifnet', 'models/mirepnet', 'models/base.py',
        'collab/sample_utility.py', 'experiments/finetune/run_loso_small_baselines.py',
        'experiments/finetune/run_loso_five_datasets.py',
    ]
    source_diff = []
    if prior_execution and prior_execution.get('commit'):
        result = subprocess.run(
            ['git', 'diff', '--name-only',
             f'{prior_execution["commit"]}..HEAD', '--', *model_source_paths],
            cwd=ROOT, check=True, text=True, capture_output=True)
        source_diff = [line for line in result.stdout.splitlines() if line]
        if source_diff:
            raise RuntimeError(f'model/preprocessing/KD source changed since controls: {source_diff}')
    # Smoke runs use /tmp for their checkpoints, but the expensive clean-input
    # Teacher equivalence probe is shared provenance for this fixed source setup.
    # Keep its cache at the canonical external result root so smoke does not
    # needlessly repeat nine Teacher forward probes.
    canonical_results = _output_roots(config)['results']
    clean_audit_path = require_external_output(
        canonical_results / 'teacher_clean_input_audit.json')
    expected_model_hashes = [item['teacher_checkpoint_model_sha256']
                             for item in fold_audits]
    current_runner_hash = prior_protocol.sha256_file(Path(__file__))
    clean_audit = None
    if clean_audit_path.is_file():
        saved_clean = json.loads(clean_audit_path.read_text())
        if (saved_clean.get('prior_config_sha256') == prior_resolved['resolved_config_sha256']
                and saved_clean.get('teacher_model_hashes') == expected_model_hashes
                and saved_clean.get('runner_sha256') == current_runner_hash
                and len(saved_clean.get('folds', [])) == 9
                and all(item.get('pass') for item in saved_clean['folds'])):
            clean_audit = saved_clean
    if clean_audit is None:
        clean_checks = _audit_clean_teacher_logits(
            source, fold_audits, prior_resolved, torch.device('cpu'))
        clean_audit = {
            'pass': len(clean_checks) == 9 and all(row['pass'] for row in clean_checks),
            'prior_config_sha256': prior_resolved['resolved_config_sha256'],
            'teacher_model_hashes': expected_model_hashes,
            'runner_sha256': current_runner_hash,
            'folds': clean_checks,
        }
    if not clean_audit.get('pass'):
        raise RuntimeError('online clean-input Teacher logit audit did not pass')
    resolved = {
        'protocol_id': PROTOCOL_ID,
        'source_config': str(DEFAULT_CONFIG),
        'source_config_fields': config,
        'dataset': config['dataset'], 'session': config['session'],
        'seed': int(config['seed']), 'conditions': list(CONDITIONS),
        'training': config['training'], 'augmentation': config['augmentation'],
        'input_view': config['input_view'],
        'feedback_diagnostics': config['feedback_diagnostics'],
        'effective_hyperparameters': effective,
        'prior_protocol_id': prior_resolved['protocol_id'],
        'prior_config_sha256': prior_resolved['resolved_config_sha256'],
        'canonical_spec_sha256': prior_resolved['canonical_spec_sha256'],
        'canonical_manifest_spec_hash_matches': prior_resolved['canonical_manifest_spec_hash_matches'],
        'trial_manifest_sha256': prior_resolved['trial_manifest_sha256'],
        'source_hashes': prior_resolved['source_hashes'],
        'pretrained_checkpoint': prior_resolved['pretrained_checkpoint'],
        'prior_environment': prior_environment,
        'prior_execution_snapshot': prior_execution,
        'model_preprocessing_kd_sources_unchanged_since_prior_commit': not source_diff,
        'teacher_clean_input_audit': clean_audit,
        'folds': fold_audits,
        'reuse_audit': {'valid': True, 'reused_control_runs': 18,
                        'new_student_runs': 18, 'all_folds': 9,
                        'teacher_finetunes_required': 0},
        'output_roots': {key: str(value) for key, value in roots.items()},
        'runtime': {'python': sys.version.split()[0],
                    'torch': str(torch.__version__),
                    'device_for_audit': 'cpu',
                    'training_device': str(training_device),
                    'torch_cpu_threads': torch.get_num_threads()},
    }
    resolved['resolved_config_sha256'] = _sha256_json(resolved)
    if write:
        roots['results'].mkdir(parents=True, exist_ok=True)
        _write_yaml(roots['results'] / 'resolved.yaml', resolved)
        _write_json(roots['results'] / 'environment.json', {
            'python': sys.version.split()[0], 'torch': str(torch.__version__),
            'numpy': np.__version__, 'device_for_audit': 'cpu',
            'training_device': str(training_device),
            'cpu_threads': torch.get_num_threads(),
            'prior_environment': prior_environment,
        })
        _write_json(clean_audit_path, clean_audit)
        if roots['results'] != canonical_results:
            _write_json(roots['results'] / 'teacher_clean_input_audit.json', clean_audit)
        _write_json(roots['results'] / 'reuse_audit.json', {
            'valid': True, 'resolved_config_sha256': resolved['resolved_config_sha256'],
            'prior_config_sha256': prior_resolved['resolved_config_sha256'],
            'teacher_clean_input_audit': clean_audit,
            'folds': fold_audits,
        })
    return resolved, prior_resolved, spec, snapshot, source, fold_audits


class TeacherInputTransform:
    """Apply the frozen MIRepNet signal path with train-fitted EA matrices."""

    def __init__(self, adapter, fit_x, fit_subjects):
        self.adapter = adapter
        self.dataset = adapter.cfg['dataset_name']
        fit_band = bandpass(np.asarray(fit_x, dtype=np.float64), 250, 8.0, 30.0)
        fit_band = np.asarray(fit_band, dtype=np.float32)
        subject_rows = np.asarray(fit_subjects, dtype=np.int64)
        self.whitening = {}
        for subject in np.unique(subject_rows):
            x_subject = fit_band[subject_rows == subject]
            covariances = np.empty((len(x_subject), x_subject.shape[1], x_subject.shape[1]),
                                   dtype=np.float64)
            for index, trial in enumerate(x_subject):
                covariances[index] = np.cov(trial)
            reference = np.mean(covariances, axis=0)
            matrix = fractional_matrix_power(reference, -0.5)
            if np.iscomplexobj(matrix):
                matrix = np.real_if_close(matrix, tol=1000)
            if np.iscomplexobj(matrix) or not np.isfinite(matrix).all():
                raise FloatingPointError(f'non-real/non-finite EA transform for source {subject}')
            self.whitening[int(subject)] = np.asarray(matrix, dtype=np.float64)

    def transform_array(self, raw_x, subjects):
        raw = np.asarray(raw_x, dtype=np.float64)
        subject_rows = np.asarray(subjects, dtype=np.int64)
        if raw.ndim != 3 or len(raw) != len(subject_rows):
            raise ValueError('Teacher preprocessing expects matching (B,C,T) EEG and subjects')
        banded = np.asarray(bandpass(raw, 250, 8.0, 30.0), dtype=np.float32)
        aligned = np.empty_like(banded, dtype=np.float32)
        for subject in np.unique(subject_rows):
            if int(subject) not in self.whitening:
                raise KeyError(f'no D_train EA matrix for source subject {int(subject)}')
            mask = subject_rows == subject
            matrix = self.whitening[int(subject)]
            for index in np.flatnonzero(mask):
                aligned[index] = (matrix @ banded[index]).astype(np.float32)
        padded = self.adapter._pad(
            aligned, self.adapter._template,
            self.adapter._src_channels[self.dataset])
        return padded

    def preprocess(self, raw_x, subjects):
        return self.adapter.preprocess(self.transform_array(raw_x, subjects))


def _make_teacher_model(checkpoint_path, cfg, device):
    adapter = get_adapter('mirepnet', device=device, **dict(cfg['teacher_config']))
    checkpoint = torch.load(resolve_local_file(checkpoint_path), map_location='cpu',
                            weights_only=False)
    model = adapter.build(2)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    return adapter, model, checkpoint


def _teacher_logits(teacher_adapter, teacher_model, preprocessor,
                    raw_x, subjects, device, batch_size=8):
    pieces = []
    teacher_model.eval()
    with torch.no_grad(), prior_runner.preserve_torch_rng(device):
        for start in range(0, len(raw_x), batch_size):
            stop = min(start + batch_size, len(raw_x))
            xb = preprocessor.preprocess(raw_x[start:stop], subjects[start:stop]).to(device)
            logits = teacher_adapter.forward(teacher_model, xb)[1]
            pieces.append(logits.detach().cpu().numpy())
    result = np.concatenate(pieces).astype(np.float32)
    if not np.isfinite(result).all():
        raise FloatingPointError('Teacher generated non-finite logits')
    return result


def _audit_clean_teacher_logits(source, fold_audits, prior_resolved, device,
                                *, n_probe_uids=32, atol=1e-4, rtol=1e-4):
    x, y, subjects, uids, local_uids, records, _meta, _raw, _hashes = source
    results = []
    for audit in fold_audits:
        fold = int(audit['fold'])
        _feedback, split = prior_protocol.split_fold(x, y, subjects, uids,
                                                     local_uids, records, fold)
        teacher_cache_record = prior_protocol.validate_teacher(
            Path(audit['prior_paths']['weights']), split['train']['uids'], split['train']['y'])
        teacher_cache = teacher_cache_record[0]
        probe_indices = np.unique(np.linspace(
            0, len(split['train']['uids']) - 1,
            num=min(int(n_probe_uids), len(split['train']['uids'])),
            dtype=np.int64))
        adapter, model, _checkpoint = _make_teacher_model(
            audit['teacher_checkpoint'], prior_resolved, device)
        preprocessor = TeacherInputTransform(adapter, split['train']['x'],
                                             split['train']['subjects'])
        logits = _teacher_logits(adapter, model, preprocessor,
                                 split['train']['x'][probe_indices],
                                 split['train']['subjects'][probe_indices], device,
                                 batch_size=int(prior_resolved['teacher_config']['batch_size']))
        cached = np.asarray(teacher_cache['logits'][probe_indices], dtype=np.float32)
        max_error = float(np.max(np.abs(logits - cached)))
        rms_error = float(np.sqrt(np.mean(np.square(logits - cached))))
        if not np.allclose(logits, cached, atol=atol, rtol=rtol):
            raise RuntimeError(
                f'fold {fold} clean online Teacher logits differ from cache: '
                f'max_abs={max_error:.8g}, rms={rms_error:.8g}')
        results.append({'fold': fold, 'target_subject_id': fold + 1,
                        'max_abs_error': max_error, 'rms_error': rms_error,
                        'n_probe_uids': int(len(probe_indices)),
                        'probe_uid_sha256': prior_protocol.hash_uids(
                            split['train']['uids'][probe_indices]),
                        'atol': atol, 'rtol': rtol,
                        'train_uid_sha256': prior_protocol.hash_uids(split['train']['uids']),
                        'pass': True})
        del adapter, model, preprocessor
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    return results


def _prob_entropy(probabilities):
    p = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def _metrics(labels, logits):
    labels = np.asarray(labels, dtype=np.int64)
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=1, keepdims=True)
    prediction = probs.argmax(axis=1)
    return {
        'accuracy': float(accuracy_score(labels, prediction)),
        'balanced_accuracy': float(balanced_accuracy_score(labels, prediction)),
        'nll': float(log_loss(labels, probs, labels=[0, 1])),
        'prediction_counts': np.bincount(prediction, minlength=2).astype(int).tolist(),
        'confusion_matrix': confusion_matrix(labels, prediction, labels=[0, 1]).tolist(),
        'predictions': prediction,
        'probabilities': probs.astype(np.float32),
    }


def _student_logits(adapter, model, raw_x, device, batch_size=64):
    view = prior_runner.FunctionalIFNet(model)
    state = view.snapshot(model)
    logits_parts = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(raw_x), batch_size):
            xb = adapter.preprocess(raw_x[start:start + batch_size]).to(device)
            _feature, logits = view.forward(
                state, xb, training=False, differentiable_projection=True)
            logits_parts.append(logits.detach().cpu().numpy())
    return np.concatenate(logits_parts).astype(np.float32)


def _student_from_state(cfg, model_state, device):
    adapter = prior_runner._student_adapter(device, cfg)
    model = adapter.build(2)
    model.load_state_dict(model_state, strict=True)
    model.eval()
    return adapter, model


def run_feedback_diagnostics(config, roots, prior_resolved, source,
                             fold_audits, device, selected_folds=None):
    x, y, subjects, uids, local_uids, records, _meta, _raw, _hashes = source
    output = roots['results'] / 'source_feedback_diagnostics'
    output.mkdir(parents=True, exist_ok=True)
    summary = []
    selected = set(range(9) if selected_folds is None else selected_folds)
    for audit in fold_audits:
        if int(audit['fold']) not in selected:
            continue
        fold = int(audit['fold'])
        feedback, split = prior_protocol.split_fold(x, y, subjects, uids,
                                                    local_uids, records, fold)
        teacher_adapter, teacher_model, teacher_checkpoint = _make_teacher_model(
            audit['teacher_checkpoint'], prior_resolved, device)
        # Preserve MIRepNet's established per-subject EA in this read-only
        # source-feedback diagnostic; no feedback labels or weights enter fitting.
        feedback_transform = TeacherInputTransform(
            teacher_adapter, split['feedback']['x'], split['feedback']['subjects'])
        teacher_raw = _teacher_logits(
            teacher_adapter, teacher_model, feedback_transform,
            split['feedback']['x'], split['feedback']['subjects'], device,
            batch_size=int(prior_resolved['teacher_config']['batch_size']))
        diagnostic_uids = split['feedback']['uids']
        aug_x, noise = augment_batch_by_uid(
            split['feedback']['x'], diagnostic_uids,
            np.zeros(len(diagnostic_uids), dtype=np.int64),
            outer_fold=fold, epoch=11, seed=666, alpha=0.05,
            version='feedback_diagnostic_fixed_v1')
        teacher_aug = _teacher_logits(
            teacher_adapter, teacher_model, feedback_transform,
            aug_x, split['feedback']['subjects'], device,
            batch_size=int(prior_resolved['teacher_config']['batch_size']))
        teacher_raw_metrics = _metrics(split['feedback']['y'], teacher_raw)
        teacher_aug_metrics = _metrics(split['feedback']['y'], teacher_aug)

        student_adapter, warmup_model = _student_from_state(
            prior_resolved, torch.load(resolve_local_file(audit['warmup_checkpoint']),
                                       map_location='cpu', weights_only=False)['model'], device)
        warmup_logits = _student_logits(student_adapter, warmup_model,
                                        split['feedback']['x'], device)
        warmup_metrics = _metrics(split['feedback']['y'], warmup_logits)
        base_cell = Path(audit['prior_paths']['results']) / 'BASE_CE'
        base_checkpoint = torch.load(resolve_local_file(base_cell / 'checkpoint_final.pt'),
                                     map_location='cpu', weights_only=False)
        student_adapter, base_model = _student_from_state(
            prior_resolved, base_checkpoint['model'], device)
        base_logits = _student_logits(student_adapter, base_model,
                                      split['feedback']['x'], device)
        base_metrics = _metrics(split['feedback']['y'], base_logits)

        teacher_pred = teacher_raw_metrics['predictions']
        warm_pred = warmup_metrics['predictions']
        base_pred = base_metrics['predictions']
        feedback_labels = np.asarray(split['feedback']['y'], dtype=np.int64)
        result = {
            'fold': fold, 'target_subject_id': fold + 1,
            'feedback_subject_id': feedback + 1,
            'feedback_uid_sha256': prior_protocol.hash_uids(diagnostic_uids),
            'preprocessing_note': 'MIRepNet baseline per-subject EA fitted on unlabeled D_feedback for read-only diagnostics; no model update',
            'teacher_raw': {key: value for key, value in teacher_raw_metrics.items()
                            if key not in ('predictions', 'probabilities')},
            'teacher_augmented': {key: value for key, value in teacher_aug_metrics.items()
                                  if key not in ('predictions', 'probabilities')},
            'teacher_ba_delta_aug_minus_raw': (
                teacher_aug_metrics['balanced_accuracy']
                - teacher_raw_metrics['balanced_accuracy']),
            'teacher_argmax_flip_rate': float(np.mean(
                teacher_raw_metrics['predictions'] != teacher_aug_metrics['predictions'])),
            'teacher_probability_mean_l1_change': float(np.mean(np.abs(
                teacher_raw_metrics['probabilities'] - teacher_aug_metrics['probabilities']))),
            'teacher_prediction_entropy_raw_mean': float(np.mean(_prob_entropy(
                teacher_raw_metrics['probabilities']))),
            'teacher_prediction_entropy_augmented_mean': float(np.mean(_prob_entropy(
                teacher_aug_metrics['probabilities']))),
            'student_ce_epoch10_raw': {key: value for key, value in warmup_metrics.items()
                                       if key not in ('predictions', 'probabilities')},
            'student_ce_epoch100_raw': {key: value for key, value in base_metrics.items()
                                        if key not in ('predictions', 'probabilities')},
            'teacher_correct_student_wrong_epoch10': int(np.sum(
                (teacher_pred == feedback_labels) & (warm_pred != feedback_labels))),
            'teacher_wrong_student_correct_epoch10': int(np.sum(
                (teacher_pred != feedback_labels) & (warm_pred == feedback_labels))),
            'teacher_correct_student_wrong_epoch100': int(np.sum(
                (teacher_pred == feedback_labels) & (base_pred != feedback_labels))),
            'teacher_wrong_student_correct_epoch100': int(np.sum(
                (teacher_pred != feedback_labels) & (base_pred == feedback_labels))),
            'augmentation_mean_realized_noise_to_signal_rms': float(np.mean(
                np.sqrt(np.mean(noise.astype(np.float64) ** 2, axis=-1))
                / np.maximum(np.std(split['feedback']['x'], axis=-1, ddof=0), 1e-12))),
        }
        _write_json(output / f'target_{fold + 1:02d}.json', result)
        summary.append(result)
        print(f'[diagnostic] target=S{fold+1:02d} feedback=S{feedback+1:02d} '
              f'Teacher BA raw/aug={teacher_raw_metrics["balanced_accuracy"]:.4f}/'
              f'{teacher_aug_metrics["balanced_accuracy"]:.4f} '
              f'flip={result["teacher_argmax_flip_rate"]:.4f}', flush=True)
        del teacher_adapter, teacher_model, teacher_checkpoint
        del student_adapter, warmup_model, base_model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    _write_json(output / 'summary.json', {
        'complete': len(summary) == 9,
        'fold_indices': [int(row['fold']) for row in summary],
        'diagnostics': summary,
    })
    return summary


def _noise_signal_ratio(noise, signal):
    noise = np.asarray(noise, dtype=np.float64)
    signal = np.asarray(signal, dtype=np.float64)
    signal_std = np.std(signal, axis=-1, ddof=0)
    noise_rms = np.sqrt(np.mean(noise ** 2, axis=-1))
    valid = signal_std > 0
    return float(np.mean(noise_rms[valid] / signal_std[valid])) if valid.any() else 0.0


def _write_jsonl_gzip(path, rows):
    path = require_external_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.tmp-{os.getpid()}')
    with gzip.open(temp, 'wt', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(_jsonable(row), sort_keys=True,
                                    separators=(',', ':'), allow_nan=False) + '\n')
    os.replace(temp, path)


def _model_state_hash(state):
    return prior_runner.state_hash(state)


def _load_warmup_and_schedule(audit, split):
    warmup = torch.load(resolve_local_file(audit['warmup_checkpoint']),
                        map_location='cpu', weights_only=False)
    schedule, schedule_sha = _load_schedule(
        Path(audit['prior_paths']['cache']) / 'train_schedule.npz',
        split['train']['uids'], warmup['schedule_sha256'])
    if schedule_sha != audit['schedule_sha256']:
        raise RuntimeError('reloaded schedule differs from reuse audit')
    return warmup, schedule


def _make_training_state(prior_resolved, warmup, device):
    adapter, model, optimizer, scheduler = prior_runner._new_student(device, prior_resolved)
    model.load_state_dict(warmup['model'], strict=True)
    optimizer.load_state_dict(warmup['optimizer'])
    scheduler.load_state_dict(warmup['scheduler'])
    model.train()
    return adapter, model, optimizer, scheduler


def _load_base_rnngrid_split(source, fold):
    x, y, subjects, uids, local_uids, records, _meta, _raw, _hashes = source
    feedback, split = prior_protocol.split_fold(x, y, subjects, uids,
                                                local_uids, records, fold)
    return feedback, split


def _train_condition(condition, audit, config, resolved, prior_resolved,
                     source, device, *, total_epochs, resume):
    fold = int(audit['fold'])
    feedback, split = _load_base_rnngrid_split(source, fold)
    paths = _fold_output_paths(
        {'results': Path(resolved['output_roots']['results']),
         'cache': Path(resolved['output_roots']['cache']),
         'weights': Path(resolved['output_roots']['weights'])}, audit['key'])
    cell = require_external_output(paths['results'] / condition)
    cell.mkdir(parents=True, exist_ok=True)
    weight_dir = paths['weights']
    weight_dir.mkdir(parents=True, exist_ok=True)
    warmup, schedule = _load_warmup_and_schedule(audit, split)
    adapter, model, optimizer, scheduler = _make_training_state(
        prior_resolved, warmup, device)
    teacher_adapter = get_adapter('mirepnet', device=device,
                                  **dict(prior_resolved['teacher_config']))
    teacher_checkpoint = torch.load(resolve_local_file(audit['teacher_checkpoint']),
                                    map_location='cpu', weights_only=False)
    teacher_model = teacher_adapter.build(2)
    teacher_model.load_state_dict(teacher_checkpoint['model'], strict=True)
    teacher_model.eval()
    for parameter in teacher_model.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    teacher_preprocessor = TeacherInputTransform(
        teacher_adapter, split['train']['x'], split['train']['subjects'])

    warmup_copy = weight_dir / 'warmup_epoch10_reused.pt'
    if not warmup_copy.is_file():
        prior_protocol.atomic_torch(warmup_copy, warmup)
    warmup_ref = {
        'source_path': audit['warmup_checkpoint'],
        'copied_path': str(warmup_copy),
        'warmup_state_sha256': warmup['warmup_state_sha256'],
        'train_uid_sha256': warmup['train_uid_sha256'],
        'schedule_sha256': warmup['schedule_sha256'],
        'optimizer_and_scheduler_restored': True,
        'rng_restored_at_epoch10_boundary': True,
    }
    _write_json(cell / 'checkpoint_epoch010.ref.json', warmup_ref)

    hyperparams = resolved['effective_hyperparameters']
    lam_kd = float(hyperparams['lam_kd'])
    temperature = float(hyperparams['temperature'])
    if total_epochs < WARMUP_EPOCHS or total_epochs > EPOCHS:
        raise ValueError('total_epochs must be in [10, 100]')
    run_fingerprint = _sha256_json({
        'protocol_id': PROTOCOL_ID, 'condition': condition,
        'resolved_config_sha256': resolved['resolved_config_sha256'],
        'prior_config_sha256': prior_resolved['resolved_config_sha256'],
        'fold': fold, 'split_sha256': audit['split_sha256'],
        'teacher_model_sha256': audit['teacher_checkpoint_model_sha256'],
        'warmup_state_sha256': warmup['warmup_state_sha256'],
        'schedule_sha256': audit['schedule_sha256'],
        'augmentation': config['augmentation'],
        'lambda_kd': lam_kd, 'temperature': temperature,
        'total_epochs': total_epochs, 'device': str(device),
    })
    manifest_path = cell / 'manifest.json'
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text())
        if (existing.get('status') == 'complete'
                and existing.get('run_fingerprint') == run_fingerprint):
            print(f'[skip-complete] {audit["key"]} {condition}', flush=True)
            return existing
        if not resume:
            raise RuntimeError(f'partial/foreign run exists; pass --resume: {cell}')

    resume_path = cell / 'checkpoint_resume.pt'
    history_path = cell / 'history.json'
    if resume_path.is_file():
        if not resume:
            raise RuntimeError(f'partial run exists; pass --resume: {resume_path}')
        checkpoint = torch.load(resolve_local_file(resume_path), map_location='cpu',
                                weights_only=False)
        if checkpoint.get('run_fingerprint') != run_fingerprint:
            raise RuntimeError(f'resume fingerprint mismatch: {resume_path}')
        model.load_state_dict(checkpoint['model'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        prior_runner.restore_rng(checkpoint['rng'], device)
        start_epoch = int(checkpoint['completed_epoch'])
        history = checkpoint['history']
    else:
        if resume:
            raise FileNotFoundError(f'--resume requested but no checkpoint exists: {resume_path}')
        prior_runner.restore_rng(warmup['rng'], device)
        start_epoch = WARMUP_EPOCHS
        history = [dict(row, condition=condition, shared_warmup=True,
                        shared_warmup_source=audit['warmup_checkpoint'])
                   for row in warmup['history']]
        # Keep the existing source-subject warm-up as a linked epoch-10 state.
        # All trainable continuation state remains in the external checkpoint.
        _write_json(history_path, history)

    started = time.monotonic()
    train_x = np.asarray(split['train']['x'], dtype=np.float32)
    train_y = np.asarray(split['train']['y'], dtype=np.int64)
    train_uid = np.asarray(split['train']['uids'], dtype=np.int64)
    train_subjects = np.asarray(split['train']['subjects'], dtype=np.int64)
    steps_per_epoch = len(schedule[0])
    if any(len(epoch) != steps_per_epoch for epoch in schedule):
        raise RuntimeError('fixed train schedule has unequal steps per epoch')
    model.train()
    teacher_model.eval()
    teacher_buffers = {name: value.detach().cpu().clone()
                       for name, value in teacher_model.named_buffers()}
    for epoch_index in range(start_epoch, total_epochs):
        epoch = epoch_index + 1
        epoch_started = time.monotonic()
        loss_sum = ce_sum = kd_sum = correct = seen = 0.0
        agreement_sum = agreement_seen = 0
        grad_norms, noise_ratios = [], []
        step_rows = []
        view_digest = hashlib.sha256()
        occurrence_by_uid = {}
        lr_used = float(optimizer.param_groups[0]['lr'])
        for step_index, batch_ids in enumerate(schedule[epoch_index]):
            batch_ids = np.asarray(batch_ids, dtype=np.int64)
            raw_clean = train_x[batch_ids]
            batch_uids = train_uid[batch_ids]
            occurrences = []
            for uid in batch_uids:
                key = tuple(int(value) for value in uid.tolist())
                occurrences.append(occurrence_by_uid.get(key, 0))
                occurrence_by_uid[key] = occurrence_by_uid.get(key, 0) + 1
            augmented, noise = augment_batch_by_uid(
                raw_clean, batch_uids, occurrences,
                dataset=config['dataset'], session=config['session'],
                outer_fold=fold, seed=int(config['seed']), epoch=epoch,
                alpha=float(config['augmentation']['alpha']),
                version=config['augmentation']['version'])
            view_hash = array_uid_sha256(batch_uids, [augmented])
            view_digest.update(view_hash.encode('ascii'))
            noise_ratios.append(_noise_signal_ratio(noise, raw_clean))
            uid_hash = prior_protocol.hash_uids(batch_uids)

            # Augmentation and scipy filtering use local NumPy operations. The
            # Teacher is eval/no-grad and wrapped in fork_rng so Student dropout
            # consumes exactly the restored real-step RNG stream.
            batch_rng = prior_runner.rng_state(device)
            student_x = adapter.preprocess(augmented).to(device)
            yb = torch.as_tensor(train_y[batch_ids], dtype=torch.long, device=device)
            teacher_logits = None
            teacher_logits_hash = None
            if condition == 'DELAYED_KD_SAME_AUG':
                teacher_x = teacher_preprocessor.preprocess(
                    augmented, train_subjects[batch_ids]).to(device)
                with torch.no_grad(), prior_runner.preserve_torch_rng(device):
                    teacher_logits = teacher_adapter.forward(teacher_model, teacher_x)[1]
                teacher_logits = teacher_logits.detach()
                teacher_logits_hash = array_uid_sha256(
                    batch_uids, [augmented, teacher_logits.cpu().numpy()])
            prior_runner.restore_rng(batch_rng, device)
            optimizer.zero_grad(set_to_none=True)
            _feature, logits = adapter.forward(model, student_x)
            if condition == 'AUG_CE':
                ce_loss = F.cross_entropy(logits, yb)
                kd_loss = logits.new_zeros(())
                loss = ce_loss
                kd_rows = logits.new_zeros(len(batch_ids))
            else:
                loss, parts = student_loss(
                    logits, yb, teacher_logits,
                    torch.ones(len(batch_ids), device=device),
                    lam_kd=lam_kd, temperature=temperature)
                ce_loss, kd_loss = parts['ce'], parts['kd']
                kd_rows = parts['kd_rows']
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite {condition} loss at fold={fold} epoch={epoch}')
            loss.backward()
            grad_norm = torch.linalg.vector_norm(torch.stack([
                parameter.grad.detach().norm()
                for parameter in model.parameters() if parameter.grad is not None]))
            if not torch.isfinite(grad_norm) or float(grad_norm.detach()) <= 0:
                raise FloatingPointError(f'CE/KD gradients missing for {condition} at epoch={epoch}')
            grad_norms.append(float(grad_norm.detach().cpu()))
            optimizer.step()
            count = len(batch_ids)
            prediction = logits.detach().argmax(dim=1)
            loss_sum += float(loss.detach()) * count
            ce_sum += float(ce_loss.detach()) * count
            kd_sum += float(kd_loss.detach()) * count
            correct += int((prediction == yb).sum())
            seen += count
            if teacher_logits is not None:
                agreement_sum += int((prediction == teacher_logits.argmax(dim=1)).sum())
                agreement_seen += count
            step_rows.append({
                'epoch': epoch, 'step_in_epoch': step_index,
                'train_uids': batch_uids.tolist(),
                'uid_batch_sha256': uid_hash,
                'augmented_raw_sha256': view_hash,
                'noise_to_signal_rms': noise_ratios[-1],
                'teacher_logit_source': ('online_same_augmented_view'
                                         if teacher_logits is not None else None),
                'teacher_input_raw_sha256': view_hash if teacher_logits is not None else None,
                'teacher_logits_sha256': teacher_logits_hash,
                'ce_loss': float(ce_loss.detach()),
                'kd_loss': float(kd_loss.detach()),
                'total_loss': float(loss.detach()),
                'train_accuracy': float((prediction == yb).float().mean().detach()),
                'teacher_student_agreement': (
                    float((prediction == teacher_logits.argmax(dim=1)).float().mean().detach())
                    if teacher_logits is not None else None),
                'gradient_norm': grad_norms[-1], 'lr': lr_used,
            })
        scheduler.step()
        if seen != len(train_y):
            raise RuntimeError(f'epoch {epoch} visited {seen}/{len(train_y)} D_train trials')
        if any(value != 1 for value in occurrence_by_uid.values()) or \
                len(occurrence_by_uid) != len(train_uid):
            raise RuntimeError(f'epoch {epoch} did not visit every train UID exactly once')
        history.append({
            'epoch': epoch, 'condition': condition, 'shared_warmup': False,
            'ce_loss': ce_sum / seen, 'kd_loss': kd_sum / seen,
            'weighted_kd_loss': lam_kd * kd_sum / seen,
            'total_loss': loss_sum / seen, 'train_accuracy': correct / seen,
            'teacher_student_agreement': (agreement_sum / agreement_seen
                                          if agreement_seen else None),
            'noise_to_signal_rms_mean': float(np.mean(noise_ratios)),
            'augmentation_view_sha256': view_digest.hexdigest(),
            'augmentation_views_identical_across_conditions': True,
            'n_train': int(seen), 'n_steps': len(step_rows),
            'gradient_norm_mean': float(np.mean(grad_norms)),
            'lr_used': lr_used, 'lr_next': float(scheduler.get_last_lr()[0]),
            'epoch_elapsed_sec': time.monotonic() - epoch_started,
            'teacher_forward_steps': (len(step_rows)
                                      if condition == 'DELAYED_KD_SAME_AUG' else 0),
        })
        _write_jsonl_gzip(cell / f'step_metrics_epoch_{epoch:03d}.jsonl.gz', step_rows)
        prior_protocol.atomic_json(history_path, history)
        prior_protocol.atomic_csv(cell / 'history.csv', history)
        checkpoint_payload = {
            'run_fingerprint': run_fingerprint, 'condition': condition,
            'completed_epoch': epoch, 'model': prior_runner._to_cpu(model.state_dict()),
            'optimizer': prior_runner._to_cpu(optimizer.state_dict()),
            'scheduler': prior_runner._to_cpu(scheduler.state_dict()),
            'rng': prior_runner.rng_state(device), 'history': history,
            'resolved_config_sha256': resolved['resolved_config_sha256'],
            'prior_config_sha256': prior_resolved['resolved_config_sha256'],
            'train_uid_sha256': prior_protocol.hash_uids(train_uid),
            'warmup_state_sha256': warmup['warmup_state_sha256'],
            'schedule_sha256': audit['schedule_sha256'],
            'augmentation_version': config['augmentation']['version'],
            'augmentation_alpha': float(config['augmentation']['alpha']),
            'device': str(device),
        }
        prior_protocol.atomic_torch(resume_path, checkpoint_payload)
        print(f'[{condition}] {audit["key"]} epoch={epoch:03d}/{total_epochs} '
              f'ce={ce_sum / seen:.5f} kd={kd_sum / seen:.5f} '
              f'sec={history[-1]["epoch_elapsed_sec"]:.1f}', flush=True)

    current_teacher_buffers = {name: value.detach().cpu()
                               for name, value in teacher_model.named_buffers()}
    if set(current_teacher_buffers) != set(teacher_buffers) or any(
            not torch.equal(current_teacher_buffers[name], teacher_buffers[name])
            for name in teacher_buffers):
        raise RuntimeError('frozen Teacher buffers changed during augmented training')
    final_model_hash = _model_state_hash(model.state_dict())
    final_payload = {
        'condition': condition, 'final_epoch': total_epochs,
        'run_fingerprint': run_fingerprint,
        'resolved_config_sha256': resolved['resolved_config_sha256'],
        'prior_config_sha256': prior_resolved['resolved_config_sha256'],
        'model': prior_runner._to_cpu(model.state_dict()),
        'optimizer': prior_runner._to_cpu(optimizer.state_dict()),
        'scheduler': prior_runner._to_cpu(scheduler.state_dict()),
        'final_model_sha256': final_model_hash,
        'warmup_state_sha256': warmup['warmup_state_sha256'],
        'schedule_sha256': audit['schedule_sha256'],
    }
    prior_protocol.atomic_torch(cell / 'checkpoint_final.pt', final_payload)
    manifest = {
        'status': 'complete', 'condition': condition,
        'run_fingerprint': run_fingerprint,
        'target_subject_id': fold + 1, 'feedback_subject_id': feedback + 1,
        'train_subject_ids': audit['train_subject_ids'],
        'train_uid_sha256': prior_protocol.hash_uids(train_uid),
        'split_sha256': audit['split_sha256'],
        'warmup_state_sha256': warmup['warmup_state_sha256'],
        'schedule_sha256': audit['schedule_sha256'],
        'teacher_checkpoint_model_sha256': audit['teacher_checkpoint_model_sha256'],
        'teacher_logits': ('recomputed online from the current augmented EEG view'
                           if condition == 'DELAYED_KD_SAME_AUG' else 'not used'),
        'augmentation_version': config['augmentation']['version'],
        'augmentation_alpha': float(config['augmentation']['alpha']),
        'augmentation_start_epoch': int(config['augmentation']['start_epoch']),
        'final_epoch': total_epochs,
        'final_model_sha256': final_model_hash,
        'elapsed_seconds': time.monotonic() - started,
        'resolved_config_sha256': resolved['resolved_config_sha256'],
        'prior_config_sha256': prior_resolved['resolved_config_sha256'],
        'teacher_buffers_unchanged': True,
        'target_data_used_for_training': False,
        'feedback_data_used_for_training': False,
        'warmup_checkpoint_epoch10_reference': warmup_ref,
    }
    _write_json(manifest_path, manifest)
    del teacher_model, teacher_adapter, teacher_checkpoint, teacher_preprocessor
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return manifest


def _validate_new_training(fold_audits, roots, resolved):
    checks = []
    for audit in fold_audits:
        for condition in NEW_CONDITIONS:
            cell = _fold_output_paths(roots, audit['key'])['results'] / condition
            manifest_path = cell / 'manifest.json'
            checkpoint_path = cell / 'checkpoint_final.pt'
            history_path = cell / 'history.json'
            if not all(path.is_file() for path in (manifest_path, checkpoint_path, history_path)):
                raise FileNotFoundError(f'incomplete formal condition: {cell}')
            manifest = json.loads(manifest_path.read_text())
            if (manifest.get('status') != 'complete'
                    or manifest.get('condition') != condition
                    or manifest.get('final_epoch') != EPOCHS
                    or manifest.get('resolved_config_sha256') != resolved['resolved_config_sha256']
                    or manifest.get('split_sha256') != audit['split_sha256']
                    or manifest.get('warmup_state_sha256') != audit['warmup_state_sha256']
                    or manifest.get('schedule_sha256') != audit['schedule_sha256']
                    or manifest.get('target_data_used_for_training') is not False
                    or manifest.get('feedback_data_used_for_training') is not False):
                raise RuntimeError(f'new condition manifest identity mismatch: {manifest_path}')
            checkpoint = torch.load(resolve_local_file(checkpoint_path), map_location='cpu',
                                    weights_only=False)
            if (checkpoint.get('run_fingerprint') != manifest.get('run_fingerprint')
                    or checkpoint.get('final_epoch') != EPOCHS
                    or checkpoint.get('final_model_sha256')
                    != _model_state_hash(checkpoint['model'])):
                raise RuntimeError(f'new condition checkpoint identity mismatch: {checkpoint_path}')
            history = json.loads(history_path.read_text())
            if len(history) != EPOCHS or [row.get('epoch') for row in history] != list(
                    range(1, EPOCHS + 1)):
                raise RuntimeError(f'new condition history is incomplete: {history_path}')
            checks.append({'fold': audit['fold'], 'condition': condition,
                           'run_fingerprint': manifest['run_fingerprint'],
                           'final_model_sha256': manifest['final_model_sha256']})
    if len(checks) != 18:
        raise RuntimeError(f'expected 18 complete new Student runs, found {len(checks)}')
    return checks


def _audit_identical_augmented_views(fold_audits, roots):
    comparisons = []
    for audit in fold_audits:
        paths = _fold_output_paths(roots, audit['key'])
        ce_cell = paths['results'] / 'AUG_CE'
        kd_cell = paths['results'] / 'DELAYED_KD_SAME_AUG'
        for epoch in range(WARMUP_EPOCHS + 1, EPOCHS + 1):
            ce_path = ce_cell / f'step_metrics_epoch_{epoch:03d}.jsonl.gz'
            kd_path = kd_cell / f'step_metrics_epoch_{epoch:03d}.jsonl.gz'
            with gzip.open(ce_path, 'rt', encoding='utf-8') as ce_stream, \
                    gzip.open(kd_path, 'rt', encoding='utf-8') as kd_stream:
                step_count = 0
                while True:
                    ce_line, kd_line = ce_stream.readline(), kd_stream.readline()
                    if not ce_line and not kd_line:
                        break
                    if not ce_line or not kd_line:
                        raise RuntimeError(f'augmented-view step count mismatch at {audit["key"]} e{epoch}')
                    ce_row, kd_row = json.loads(ce_line), json.loads(kd_line)
                    for field in ('train_uids', 'uid_batch_sha256', 'augmented_raw_sha256'):
                        if ce_row.get(field) != kd_row.get(field):
                            raise RuntimeError(
                                f'AUG_CE and SAME_AUG KD differ in {field}: {audit["key"]} e{epoch}')
                    if kd_row.get('teacher_logit_source') != 'online_same_augmented_view':
                        raise RuntimeError('same-view KD did not log fresh Teacher logits')
                    step_count += 1
            comparisons.append({'fold': audit['fold'], 'epoch': epoch,
                                'matched_minibatches': step_count})
    warmup = torch.load(resolve_local_file(fold_audits[0]['warmup_checkpoint']),
                        map_location='cpu', weights_only=False)
    batch_size = int(warmup['student_config']['batch_size'])
    expected = sum(math.ceil(item['split_counts']['train'] / batch_size)
                   for item in fold_audits) * (EPOCHS - WARMUP_EPOCHS)
    actual = sum(row['matched_minibatches'] for row in comparisons)
    if actual != expected:
        raise RuntimeError(f'augmentation view audit minibatch count {actual} != {expected}')
    return comparisons


def _evaluate_new_conditions(fold_audits, roots, resolved, prior_resolved,
                             source, device):
    training_checks = _validate_new_training(fold_audits, roots, resolved)
    view_checks = _audit_identical_augmented_views(fold_audits, roots)
    x, y, subjects, uids, local_uids, records, _meta, _raw, _hashes = source
    rows = []
    for audit in fold_audits:
        fold = int(audit['fold'])
        _feedback, split = prior_protocol.split_fold(
            x, y, subjects, uids, local_uids, records, fold)
        for condition in NEW_CONDITIONS:
            cell = _fold_output_paths(roots, audit['key'])['results'] / condition
            checkpoint = torch.load(resolve_local_file(cell / 'checkpoint_final.pt'),
                                    map_location='cpu', weights_only=False)
            adapter = prior_runner._student_adapter(device, prior_resolved)
            model = adapter.build(2)
            model.load_state_dict(checkpoint['model'], strict=True)
            model.eval()
            logits = _student_logits(adapter, model, split['test']['x'], device)
            metric = _metrics(split['test']['y'], logits)
            counts = metric['prediction_counts']
            row = {
                'dataset': 'BNCI2014004', 'session': 'session_3',
                'target_subject': fold + 1,
                'feedback_subject': int(np.unique(split['feedback']['subjects'])[0]) + 1,
                'seed': 666, 'condition': condition,
                'n_test': len(split['test']['y']),
                'test_uid_sha256': prior_protocol.hash_uids(split['test']['uids']),
                'accuracy': metric['accuracy'],
                'balanced_accuracy': metric['balanced_accuracy'],
                'kappa': float(cohen_kappa_score(split['test']['y'], metric['predictions'])),
                'nll': metric['nll'],
                'confusion_matrix': metric['confusion_matrix'],
                'prediction_count_class_0': counts[0],
                'prediction_count_class_1': counts[1],
                'collapse': bool(sum(value > 0 for value in counts) == 1),
                'final_epoch': EPOCHS,
                'run_fingerprint': checkpoint['run_fingerprint'],
            }
            prior_protocol.atomic_npz(
                cell / 'predictions.npz', y=np.asarray(split['test']['y'], dtype=np.int64),
                logits=logits, probabilities=metric['probabilities'],
                predictions=metric['predictions'],
                uids=np.asarray(split['test']['uids'], dtype=np.int64))
            _write_json(cell / 'metrics.json', row)
            rows.append(row)
            print(f'[evaluated] target=S{fold+1:02d} condition={condition} '
                  f'BA={row["balanced_accuracy"]:.4f} Acc={row["accuracy"]:.4f}', flush=True)
            del adapter, model, checkpoint
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    for audit in fold_audits:
        _feedback, split = _load_base_rnngrid_split(source, int(audit['fold']))
        for condition in ('BASE_CE', 'DELAYED_KD_ALL'):
            cell = Path(audit['prior_paths']['results']) / condition
            metrics = _validate_prior_prediction(cell, split, condition,
                                                  int(audit['feedback_subject_id']) - 1,
                                                  int(audit['fold']))
            rows.append(metrics)
    expected_keys = {(fold + 1, condition)
                     for fold in range(9) for condition in CONDITIONS}
    actual_keys = {(int(row['target_subject']), row['condition']) for row in rows}
    if len(rows) != 36 or actual_keys != expected_keys:
        raise RuntimeError('combined target evaluation is not exactly 36 fold-condition rows')
    rows.sort(key=lambda row: (int(row['target_subject']), CONDITIONS.index(row['condition'])))
    prior_protocol.atomic_csv(roots['results'] / 'metrics_by_subject.csv', rows)
    _write_json(roots['results'] / 'training_and_view_audit.json', {
        'training_checks': training_checks, 'same_augmented_view_checks': view_checks,
        'new_runs': 18, 'reused_control_runs': 18,
        'target_evaluation_rows': len(rows),
    })
    return rows


def _bootstrap_paired(delta_pp, *, draws=10000, seed=666):
    values = np.asarray(delta_pp, dtype=np.float64)
    if values.shape != (9,):
        raise ValueError('subject-paired bootstrap requires exactly nine fold deltas')
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[indices].mean(axis=1)
    tie = np.isclose(values, 0.0, rtol=0.0, atol=1e-12)
    return {
        'mean_delta_pp': float(values.mean()),
        'ci95_low_pp': float(np.percentile(means, 2.5)),
        'ci95_high_pp': float(np.percentile(means, 97.5)),
        'win': int(np.sum(values > 1e-12)),
        'tie': int(tie.sum()),
        'loss': int(np.sum(values < -1e-12)),
        'fold_deltas_pp': values.tolist(),
    }


def build_report(rows, roots, config, resolved):
    frame = pd.DataFrame(rows)
    if len(frame) != 36 or frame.groupby('condition')['target_subject'].nunique().to_dict() != {
            condition: 9 for condition in CONDITIONS}:
        raise RuntimeError('report requires 36 rows with all nine target subjects per condition')
    summary = frame.groupby('condition')[['accuracy', 'balanced_accuracy', 'kappa']].mean()
    keyed = {(int(row['target_subject']), row['condition']): row
             for row in rows}
    target_ids = list(range(1, 10))
    ba = {condition: np.asarray([
        float(keyed[(target, condition)]['balanced_accuracy']) for target in target_ids])
        for condition in CONDITIONS}
    comparisons = [
        ('primary', 'DELAYED_KD_SAME_AUG - AUG_CE',
         ba['DELAYED_KD_SAME_AUG'] - ba['AUG_CE']),
        ('secondary', 'DELAYED_KD_SAME_AUG - DELAYED_KD_ALL',
         ba['DELAYED_KD_SAME_AUG'] - ba['DELAYED_KD_ALL']),
        ('secondary', 'AUG_CE - BASE_CE', ba['AUG_CE'] - ba['BASE_CE']),
        ('secondary', '(SAME_AUG_KD-AUG_CE)-(KD_ALL-BASE_CE)',
         (ba['DELAYED_KD_SAME_AUG'] - ba['AUG_CE'])
         - (ba['DELAYED_KD_ALL'] - ba['BASE_CE'])),
    ]
    paired_rows = []
    for index, (family, label, delta) in enumerate(comparisons):
        # Balanced accuracy is stored as a fraction; report deltas in percentage
        # points as specified by the protocol.
        stats = _bootstrap_paired(delta * 100.0, seed=666 + index)
        paired_rows.append({'family': family, 'metric': 'balanced_accuracy',
                            'comparison': label, **stats})
    prior_protocol.atomic_csv(roots['results'] / 'paired_comparisons.csv', paired_rows)
    collapse_count = int(frame['collapse'].sum())
    diag_path = roots['results'] / 'source_feedback_diagnostics' / 'summary.json'
    if not diag_path.is_file():
        raise FileNotFoundError(f'missing full source feedback diagnostics: {diag_path}')
    diagnostics = json.loads(diag_path.read_text())
    if not diagnostics.get('complete') or len(diagnostics.get('diagnostics', [])) != 9:
        raise RuntimeError('source feedback diagnostics are incomplete')
    diag_rows = diagnostics['diagnostics']

    lines = [
        '# BNCI2014004 same-view augmentation and delayed KD report', '',
        'Protocol: session_3; nine LOSO target folds; seed=666; epoch100 is the fixed final checkpoint.',
        'BASE_CE and DELAYED_KD_ALL are reused only after per-fold split, checkpoint, history, prediction and UID provenance audits. New runs are AUG_CE and DELAYED_KD_SAME_AUG.',
        f'New resolved config SHA256: `{resolved["resolved_config_sha256"]}`.',
        f'Prior control config SHA256: `{resolved["prior_config_sha256"]}`.',
        f'Effective KD values read from prior resolved config: lambda_KD={resolved["effective_hyperparameters"]["lam_kd"]}, tau={resolved["effective_hyperparameters"]["temperature"]}, batch size={resolved["effective_hyperparameters"]["batch_size"]}.',
        f'All 18 new runs complete; 18 control runs reused; combined target rows={len(frame)}.', '',
        '## Mean target metrics', '',
        summary.to_markdown(floatfmt='.4f'), '',
        f'Prediction collapse: {collapse_count}/36.',
        'The primary practical reference is +0.5 percentage points (pp); subject bootstrap intervals are descriptive for nine overlapping LOSO folds and one seed.', '',
        '## Paired BA comparisons', '',
        '| Family | Comparison | Mean delta (pp) | Subject bootstrap 95% CI (pp) | Win/Tie/Loss |',
        '|---|---|---:|---:|---:|',
    ]
    for row in paired_rows:
        lines.append(
            f'| {row["family"]} | {row["comparison"]} | {row["mean_delta_pp"]:+.3f} | '
            f'[{row["ci95_low_pp"]:+.3f}, {row["ci95_high_pp"]:+.3f}] | '
            f'{row["win"]}/{row["tie"]}/{row["loss"]} |')
    primary = paired_rows[0]
    view_audit_path = roots['results'] / 'training_and_view_audit.json'
    view_audit = json.loads(view_audit_path.read_text())
    matched_minibatches = sum(
        int(row['matched_minibatches'])
        for row in view_audit['same_augmented_view_checks'])
    lines += [
        '',
        f'Primary result: same-view KD minus augmented CE is {primary["mean_delta_pp"]:+.3f} pp, with 95% CI [{primary["ci95_low_pp"]:+.3f}, {primary["ci95_high_pp"]:+.3f}] pp. The interval is compared with zero and the pre-set +0.5 pp practical reference; this pilot does not establish a stable effect if the interval is broad or crosses both.',
        'No p-values are reported, so no multiple-comparison correction is applied. Secondary comparisons are descriptive.', '',
        '## Source-feedback diagnostics', '',
        'The frozen Teacher and CE Student diagnostics do not update model parameters. MIRepNet baseline subject-wise EA is applied to the held-out source feedback subject using its unlabeled signal, matching the existing preprocessing path.', '',
        '| Target | Feedback | Teacher BA raw | Teacher BA augmented | Flip rate | Probability mean L1 change | Student CE BA epoch10 | Student CE BA epoch100 |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in diag_rows:
        lines.append(
            f'| {row["target_subject_id"]} | {row["feedback_subject_id"]} | '
            f'{row["teacher_raw"]["balanced_accuracy"]:.4f} | '
            f'{row["teacher_augmented"]["balanced_accuracy"]:.4f} | '
            f'{row["teacher_argmax_flip_rate"]:.4f} | '
            f'{row["teacher_probability_mean_l1_change"]:.4f} | '
            f'{row["student_ce_epoch10_raw"]["balanced_accuracy"]:.4f} | '
            f'{row["student_ce_epoch100_raw"]["balanced_accuracy"]:.4f} |')
    lines += [
        '',
        '## Protocol and limits', '',
        f'- AUG_CE and DELAYED_KD_SAME_AUG use identical deterministic raw augmented views per UID, epoch and occurrence. The per-minibatch UID order and augmented-array hashes were checked across all {matched_minibatches:,} new-condition minibatches.',
        '- In DELAYED_KD_SAME_AUG, Teacher logits are recomputed online from that exact augmented EEG view; original-trial Teacher logits are never substituted.',
        '- Teacher is eval/frozen/no-grad; Student receives CE on every row. Target data is used only after all 18 new runs complete.',
        '- The protocol tests a single weak Gaussian-noise augmentation (alpha=0.05); it does not test the proposed segment-reorder augmentation.',
        '- This is one seed and nine overlapping LOSO folds. The bootstrap interval is not a cross-seed or independent-subject generalization guarantee.',
        '',
        f'Machine-readable files: `metrics_by_subject.csv`, `paired_comparisons.csv`, `reuse_audit.json`, `teacher_clean_input_audit.json`, `training_and_view_audit.json`.',
    ]
    report_path = roots['results'] / 'report.md'
    require_external_output(report_path).write_text('\n'.join(lines) + '\n')
    return paired_rows


def main():
    args = parse_args()
    if args.audit_only and (args.diagnostics_only or args.smoke or args.conditions):
        raise ValueError('--audit-only cannot be combined with a run stage')
    if args.diagnostics_only and (args.smoke or args.conditions):
        raise ValueError('--diagnostics-only cannot be combined with training')
    if args.cpu_threads < 1:
        raise ValueError('--cpu-threads must be positive')
    torch.set_num_threads(args.cpu_threads)
    device = device_for(args.gpu)
    config = _load_config(args.config)
    roots = _output_roots(config, args.output_root)
    resolved, prior_resolved, spec, snapshot, source, fold_audits = audit_reuse(
        config, roots, training_device=str(device), write=True)

    if args.audit_only or (not args.diagnostics_only and not args.smoke
                           and args.conditions is None):
        print('[audit-complete] nine folds, reusable controls, warm-up, schedule, '
              'Teacher provenance and clean-input Teacher logits verified', flush=True)
        return

    if args.diagnostics_only:
        diagnostics = run_feedback_diagnostics(
            config, roots, prior_resolved, source, fold_audits, device)
        print(f'[diagnostics-complete] folds={len(diagnostics)}', flush=True)
        return

    if args.smoke:
        selected_folds = [0] if args.folds is None else args.folds
        if selected_folds != [0]:
            raise ValueError('smoke is locked to zero-based target fold 0')
        total_epochs = 12 if args.epochs is None else int(args.epochs)
        if total_epochs != 12:
            raise ValueError('the smoke transition check is fixed at 12 total epochs')
        if not args.output_root or not str(args.output_root).startswith('/tmp/'):
            raise ValueError('smoke output must be isolated under /tmp')
        run_feedback_diagnostics(config, roots, prior_resolved, source,
                                 fold_audits, device, selected_folds=[0])
        audit = fold_audits[0]
        for condition in NEW_CONDITIONS:
            _train_condition(condition, audit, config, resolved, prior_resolved,
                             source, device, total_epochs=total_epochs,
                             resume=args.resume)
        for condition in NEW_CONDITIONS:
            cell = _fold_output_paths(roots, audit['key'])['results'] / condition
            history = json.loads((cell / 'history.json').read_text())
            if [row.get('epoch') for row in history] != list(range(1, 13)):
                raise RuntimeError(f'smoke history misses the epoch10->11 boundary: {cell}')
        _audit_smoke_views(fold_audits[0], roots)
        print('[smoke-complete] fold0, epoch10 warm-up reuse and epoch11 augmentation/KD switch verified; no target evaluation', flush=True)
        return

    if args.epochs is not None and args.epochs != EPOCHS:
        raise ValueError('formal training is fixed at 100 epochs')
    selected_folds = list(range(9)) if args.folds is None else args.folds
    if len(selected_folds) != 9 or set(selected_folds) != set(range(9)):
        raise ValueError('formal training requires the complete nine-fold matrix')
    selected_conditions = list(NEW_CONDITIONS if args.conditions is None else args.conditions)
    if set(selected_conditions) != set(NEW_CONDITIONS):
        raise ValueError('formal training requires both new conditions together')

    diagnostics_path = roots['results'] / 'source_feedback_diagnostics' / 'summary.json'
    diagnostics_valid = False
    if diagnostics_path.is_file():
        existing = json.loads(diagnostics_path.read_text())
        diagnostics_valid = existing.get('complete') and len(existing.get('diagnostics', [])) == 9
    if not diagnostics_valid:
        run_feedback_diagnostics(config, roots, prior_resolved, source,
                                 fold_audits, torch.device('cpu'))
    for audit in fold_audits:
        for condition in selected_conditions:
            _train_condition(condition, audit, config, resolved, prior_resolved,
                             source, device, total_epochs=EPOCHS,
                             resume=args.resume)
    _validate_new_training(fold_audits, roots, resolved)
    rows = _evaluate_new_conditions(fold_audits, roots, resolved,
                                    prior_resolved, source, device)
    if not args.no_report:
        comparisons = build_report(rows, roots, config, resolved)
        print(f'[report-complete] {roots["results"] / "report.md"}', flush=True)
        for row in comparisons:
            print(f'[paired] {row["comparison"]} '
                  f'{row["mean_delta_pp"]:+.3f} pp '
                  f'CI[{row["ci95_low_pp"]:+.3f},{row["ci95_high_pp"]:+.3f}]', flush=True)


def _audit_smoke_views(audit, roots):
    paths = _fold_output_paths(roots, audit['key'])
    ce_cell, kd_cell = (paths['results'] / 'AUG_CE',
                        paths['results'] / 'DELAYED_KD_SAME_AUG')
    for epoch in (11, 12):
        ce_path = ce_cell / f'step_metrics_epoch_{epoch:03d}.jsonl.gz'
        kd_path = kd_cell / f'step_metrics_epoch_{epoch:03d}.jsonl.gz'
        with gzip.open(ce_path, 'rt', encoding='utf-8') as ce_stream, \
                gzip.open(kd_path, 'rt', encoding='utf-8') as kd_stream:
            for ce_line, kd_line in zip(ce_stream, kd_stream):
                ce_row, kd_row = json.loads(ce_line), json.loads(kd_line)
                if (ce_row['train_uids'] != kd_row['train_uids']
                        or ce_row['augmented_raw_sha256'] != kd_row['augmented_raw_sha256']
                        or kd_row['teacher_logit_source'] != 'online_same_augmented_view'):
                    raise RuntimeError(f'smoke same-view audit failed at epoch {epoch}')
    return True


if __name__ == '__main__':
    main()
