"""NeuroGPT teacher adaptation (CE/MCC) and IFNet feature/DiffKD LOSO.

The experiment reuses the audited MCC-DiffKD 7/1/1 split and IFNet training
recipe, but fine-tunes a fresh NeuroGPT teacher on D_train for each fold. The
existing ordinary-LOSO NeuroGPT logits cache is deliberately not reused as a
teacher checkpoint or as a feature target.
"""
from __future__ import annotations

import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
              'BIGSMALLCOLLAB_CPU_THREADS', 'TORCH_NUM_THREADS',
              'TORCH_NUM_INTEROP_THREADS'):
    os.environ[_name] = '1'

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch
import yaml
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

torch.set_num_threads(1)
# The reused MCC-DiffKD and NeuroGPT helpers both configure PyTorch's global
# inter-op pool at import time. Make that configuration idempotent while still
# applying it once, before either helper imports/initializes model code.
_torch_set_interop_threads = torch.set_num_interop_threads
_interop_threads_configured = False


def _set_interop_threads_once(count: int) -> None:
    global _interop_threads_configured
    if not _interop_threads_configured:
        _torch_set_interop_threads(int(count))
        _interop_threads_configured = True


torch.set_num_interop_threads = _set_interop_threads_once

from data import loso_source
import config as project_config
from experiments.distill import run_mcc_diffkd_loso as mcc
from experiments.distill import run_student_aware_diffusion_loso as reference
from experiments.distill import run_neurogpt_ifnet_kd_loso as neurogpt_kd
from experiments.finetune import run_neurogpt_loso as neurogpt_loso
from experiments.storage import (
    DATA_CACHE_ROOT, REPORTS_ROOT, RESULTS_ROOT, WEIGHTS_ROOT,
    require_external_output, require_report_output, resolve_local_file,
)

DEFAULT_CONFIG = PROJECT_ROOT / 'configs/experiments/loso/neurogpt_ifnet_mcc_diffkd_loso_v1.yaml'
METHODS = ('CE_FEATURE', 'MCC_FEATURE', 'CE_DIFFKD', 'MCC_DIFFKD')
TEACHER_METHODS = ('TEACHER_T0', 'TEACHER_T_CE', 'TEACHER_T_MCC')


def _sha(path: str | Path) -> str:
    return mcc._sha256(path)


def _json_sha(value) -> str:
    return mcc._json_hash(value)


def _yaml(path: Path) -> dict:
    value = yaml.safe_load(Path(resolve_local_file(path)).read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'expected YAML mapping: {path}')
    return value


def _atomic_report_json(path: Path, value: dict) -> None:
    target = require_report_output(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                               indent=2, default=str, allow_nan=False) + '\n',
                     encoding='utf-8')
    os.replace(temp, target)


def _device(gpu: int) -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError('formal NeuroGPT MCC-DiffKD training requires CUDA')
    device = torch.device('cuda', int(gpu))
    torch.cuda.set_device(device)
    return device


def _base_config(config: dict, seed: int) -> tuple[Path, dict]:
    mapping = {int(key): value for key, value in config['base_protocol_configs'].items()}
    if seed not in mapping:
        raise ValueError(f'unsupported seed {seed}; expected one of {sorted(mapping)}')
    path = (PROJECT_ROOT / mapping[seed]).resolve()
    base_config = _yaml(path)
    if int(base_config.get('seed', -1)) != seed:
        raise RuntimeError(f'{path}: seed does not match requested seed {seed}')
    mcc._validate_config(base_config)
    if base_config.get('conditions') != list(METHODS):
        raise RuntimeError(f'{path}: MCC-DiffKD condition set changed')
    return path, base_config


def _check_config(config: dict) -> None:
    expected = {
        'experiment_id': 'NEUROGPT_IFNET_MCC_DIFFKD_LOSO_V1',
        'dataset': 'BNCI2014004', 'selected_session': 'session_3',
        'source_variant': 'wide_fre_band', 'teacher': 'neurogpt', 'student': 'ifnet',
        'conditions': list(METHODS), 'seeds': [666, 667, 668], 'folds': 9,
        'neurogpt_feature_dimension': 2160,
        'teacher_pretraining': {'source_subjects': 'D_train_only',
                               'steps': 'inherit_from_neurogpt_loso_config',
                               'checkpoint': 'final_optimizer_step',
                               'target_data_use': 'final_evaluation_only'},
        'protocol': {'train_subjects': 7, 'feedback_subjects': 1,
                     'target_subjects': 1, 'feedback_is_diagnostic_only': True,
                     'student_and_teacher_share_trial_uid_pairs': True,
                     'target_evaluation_after_fold_training_is_complete': True},
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f'fixed NeuroGPT MCC-DiffKD setting {key} must be {value!r}')
    for seed in expected['seeds']:
        _base_config(config, seed)


def _run_roots(run_id: str, seed: int, fold: int) -> dict[str, Path]:
    roots = mcc._run_roots(run_id, seed, fold)
    for name in ('run_result', 'run_cache', 'run_weights', 'run_seed_weights'):
        roots[name] = require_external_output(roots[name])
        roots[name].mkdir(parents=True, exist_ok=True)
    return roots


def _partition_identity(base_config: dict, fold: int, roots: dict,
                        resolved_cfg: dict, *, test_labels: bool = False) -> dict:
    return reference._load_fold_identity(
        base_config, fold, roots, resolved_cfg['resolved_config_sha256'],
        include_test_labels=test_labels)


def _source_uids_from_cache(data: dict, split_uids: np.ndarray) -> list[str]:
    trials = pd.read_csv(
        resolve_local_file(data['student_input_root'] / 'trials.csv'),
        usecols=['subject_zero_based', 'legacy_raw_row', 'trial_uid'])
    pairs = list(zip(trials.subject_zero_based.astype(int),
                     trials.legacy_raw_row.astype(int)))
    if len(set(pairs)) != len(pairs):
        raise RuntimeError('IFNet model-input trial table has duplicate local UIDs')
    pair_to_uid = {pair: str(uid) for pair, uid in zip(pairs, trials.trial_uid)}
    try:
        values = [pair_to_uid[tuple(map(int, pair))] for pair in np.asarray(split_uids)]
    except KeyError as exc:
        raise RuntimeError(f'IFNet input cache is missing split UID {exc.args[0]}') from exc
    if len(set(values)) != len(values):
        raise RuntimeError('split UID mapping produced duplicate physical trial UIDs')
    return values


def _load_neurogpt_source(identity: dict, data: dict, device: torch.device,
                           exp: dict, model_spec: dict):
    """Load D_train + D_feedback only; never materialize the target here."""
    train_subjects = sorted(set(identity['uids']['train'][:, 0].astype(int).tolist()))
    feedback_subjects = sorted(set(identity['uids']['feedback'][:, 0].astype(int).tolist()))
    requested = sorted(set(train_subjects + feedback_subjects))
    if len(train_subjects) != 7 or len(feedback_subjects) != 1 or len(requested) != 8:
        raise RuntimeError('split is not exactly 7 train / 1 feedback / 1 held-out target')
    source = loso_source.load_dataset_subjects('BNCI2014004', requested)
    source_by_uid = {str(uid): row for row, uid in enumerate(source.trial_uid.tolist())}
    if len(source_by_uid) != len(source.trial_uid):
        raise RuntimeError('canonical wide source returned duplicate NeuroGPT trial UIDs')
    physical = {part: _source_uids_from_cache(data, identity['uids'][part])
                for part in ('train', 'feedback')}
    for part in physical:
        if not set(physical[part]).issubset(source_by_uid):
            missing = sorted(set(physical[part]) - set(source_by_uid))[:3]
            raise RuntimeError(f'NeuroGPT source is missing {part} trial UIDs: {missing}')
        rows = np.asarray([source_by_uid[uid] for uid in physical[part]], dtype=np.int64)
        if not np.array_equal(source.y[rows], identity['labels'][part]):
            raise RuntimeError(f'NeuroGPT source labels differ from split for {part}')
        if not np.array_equal(source.subjects[rows], identity['uids'][part][:, 0]):
            raise RuntimeError(f'NeuroGPT source subjects differ from split for {part}')

    raw_train_subject = np.isin(source.subjects, np.asarray(train_subjects, dtype=np.int64))
    train_source = replace(
        source,
        x=np.asarray(source.x[raw_train_subject], dtype=np.float32),
        y=np.asarray(source.y[raw_train_subject], dtype=np.int64),
        subjects=np.asarray(source.subjects[raw_train_subject], dtype=np.int64),
        trial_uid=np.asarray(source.trial_uid[raw_train_subject], dtype=str),
        sample_uid=np.asarray(source.sample_uid[raw_train_subject], dtype=np.int64),
        identity={**source.identity, 'selected_subjects_zero_based': train_subjects})
    expected_train = set(physical['train'])
    if set(train_source.trial_uid.tolist()) != expected_train:
        raise RuntimeError('NeuroGPT fine-tuning source is not the exact D_train UID set')
    if set(train_source.subjects.tolist()) != set(train_subjects):
        raise RuntimeError('NeuroGPT T0 includes a non-training subject')

    adapter, adapter_cfg = neurogpt_loso._adapter_for(
        'BNCI2014004', int(source.x.shape[1]), device, exp, model_spec)
    teacher_x = {}
    for part, uid_list in physical.items():
        rows = np.asarray([source_by_uid[uid] for uid in uid_list], dtype=np.int64)
        raw = np.asarray(source.x[rows], dtype=np.float32)
        normalized = adapter.preprocess(raw).cpu().numpy().astype(np.float32, copy=False)
        if normalized.shape[1:] != (int(source.x.shape[1]), 1000):
            raise RuntimeError(f'NeuroGPT {part} input shape changed: {normalized.shape}')
        teacher_x[part] = normalized
    data['teacher_x'] = teacher_x
    data['neurogpt_source_manifest_sha256'] = source.source_manifest_sha256
    data['neurogpt_source_variant'] = source.identity.get('source_variant')
    return source, train_source, adapter, adapter_cfg


def _teacher_training_identity(seed: int, fold: int, train_source,
                               adapter_cfg: dict, exp: dict, model_spec: dict,
                               base_identity: dict, exp_path: Path, model_path: Path,
                               official_hash: str, training_steps: int) -> dict:
    return {
        'dataset': 'BNCI2014004', 'session': '3test', 'seed': int(seed),
        'target_subject_zero_based': int(fold),
        'train_subject_ids_zero_based': sorted(set(map(int, train_source.subjects.tolist()))),
        'train_trial_uid_sha256': neurogpt_kd._array_sha(
            np.asarray(train_source.trial_uid, dtype=str)),
        'train_sample_uid_sha256': neurogpt_kd._array_sha(
            np.asarray(train_source.sample_uid, dtype=np.int64)),
        'train_labels_sha256': neurogpt_kd._array_sha(
            np.asarray(train_source.y, dtype=np.int64)),
        'source_manifest_sha256': train_source.source_manifest_sha256,
        'split_manifest_sha256': base_identity['sha256'],
        'source_subject_policy': 'D_train only; feedback and target excluded from gradients',
        'training_steps': int(training_steps),
        'neurogpt_config_sha256': _sha(exp_path),
        'neurogpt_model_config_sha256': _sha(model_path),
        'official_pretrained_encoder_sha256': official_hash,
        'training': dict(exp['training']), 'adapter_config': adapter_cfg,
        'feature_tap': '2160-D concatenated NeuroGPT encoder tokens before classifier head',
        'normalization': 'per-trial per-channel z-score over 1000 timepoints',
    }


def _load_or_train_t0(config: dict, base_config: dict, identity: dict,
                      roots: dict, data: dict, source, train_source,
                      teacher_adapter, adapter_cfg: dict, ng_exp: dict,
                      ng_model_spec: dict, ng_config_path: Path,
                      ng_model_path: Path, seed: int, fold: int,
                      device: torch.device, progress_path: str | None,
                      stop_file: str | None, smoke: bool) -> tuple[torch.nn.Module, dict]:
    pretrained = Path(project_config.weight_path('neurogpt'))
    official_hash = neurogpt_loso._sha256_file(pretrained)
    expected_hash = ng_exp['official_reference']['weight_sha256']
    if official_hash != expected_hash:
        raise RuntimeError('official NeuroGPT encoder checkpoint SHA-256 mismatch')
    step_count = 20 if smoke else int(ng_exp['training']['max_steps'])
    teacher_identity = _teacher_training_identity(
        seed, fold, train_source, adapter_cfg, ng_exp, ng_model_spec,
        identity, ng_config_path, ng_model_path, official_hash, step_count)
    identity_sha = _json_sha(teacher_identity)
    final_path = roots['run_weights'] / 'teacher_T0_neurogpt.pt'
    manifest_path = roots['run_result'] / 'teacher_T0_neurogpt.json'
    training_state_path = roots['run_result'] / 'neurogpt_T0_training_state.pt'
    if final_path.exists() or manifest_path.exists():
        if not (final_path.is_file() and manifest_path.is_file()):
            raise RuntimeError('incomplete NeuroGPT T0 terminal checkpoint/manifest')
        manifest = mcc._read_json(manifest_path)
        if (manifest.get('teacher_identity_sha256') != identity_sha
                or manifest.get('checkpoint_sha256') != _sha(final_path)):
            raise RuntimeError('NeuroGPT T0 terminal artifact identity/hash mismatch')
        model = teacher_adapter.build(2).to(device)
        mcc._load_model_state(model, final_path, identity_sha)
        return model, manifest

    t0_model, model_hash, elapsed, last_loss = neurogpt_kd._train_teacher(
        'BNCI2014004', fold, seed + 1009 * fold, train_source, ng_exp, ng_exp,
        ng_model_spec, teacher_adapter, adapter_cfg, teacher_identity,
        step_count, device, training_state_path, progress_path, stop_file,
        smoke=smoke, resume=True)
    if _stop_requested(stop_file) and not smoke:
        raise InterruptedError('queue stop requested during NeuroGPT T0 fine-tuning')
    t0_model.eval()
    for parameter in t0_model.parameters():
        parameter.grad = None
    actual_hash = mcc._state_hash(t0_model.state_dict())
    if actual_hash != model_hash:
        raise RuntimeError('NeuroGPT T0 state hash changed after source training')
    checkpoint_sha = mcc._atomic_checkpoint(
        final_path, identity_sha, t0_model, teacher='NeuroGPT_T0',
        final_step=step_count, source_subject_policy='D_train only',
        teacher_identity_sha256=identity_sha)
    manifest = {
        'status': 'complete', 'teacher': 'NeuroGPT_T0',
        'teacher_identity_sha256': identity_sha,
        'teacher_identity': teacher_identity,
        'checkpoint': str(final_path), 'checkpoint_sha256': checkpoint_sha,
        'model_sha256': actual_hash, 'training_steps': int(step_count),
        'elapsed_sec': float(elapsed), 'last_train_loss': float(last_loss),
        'train_uid_sha256': teacher_identity['train_trial_uid_sha256'],
        'fit_partition': 'D_train only; D_feedback is diagnostic; D_test is evaluation only',
        'official_pretrained_encoder_sha256': official_hash,
    }
    mcc._atomic_json(manifest_path, manifest)
    training_state_path.unlink(missing_ok=True)
    return t0_model, manifest


def _fit_neurogpt_pca(features: np.ndarray, roots: dict, config: dict,
                      fingerprint: str) -> dict:
    path = roots['run_cache'] / 'fixed_T0_pca.npz'
    manifest_path = roots['run_cache'] / 'fixed_T0_pca.json'
    if path.exists() or manifest_path.exists():
        if not (path.is_file() and manifest_path.is_file()):
            raise RuntimeError('incomplete NeuroGPT T0 PCA artifact')
        manifest = mcc._read_json(manifest_path)
        if (manifest.get('run_fingerprint') != fingerprint
                or manifest.get('file_sha256') != _sha(path)):
            raise RuntimeError('NeuroGPT PCA identity/hash mismatch')
        with np.load(resolve_local_file(path), allow_pickle=False) as saved:
            transform = {key: np.asarray(saved[key]) for key in
                         ('mean', 'components', 'eigenvalues', 'scales')}
        transform.update(manifest['pca'])
        return {'pca': transform, 'manifest': manifest}
    cfg = config['feature_space']
    transform = mcc.fit_pca_whitener(
        features, max_dimensions=int(cfg['pca_max_dimensions']),
        rank_relative_threshold=float(cfg['rank_relative_threshold']),
        eigenvalue_floor_relative=float(cfg['whitening_eigenvalue_floor_relative']))
    if int(transform['dimension']) < 1:
        raise RuntimeError('NeuroGPT D_train PCA has zero effective dimension')
    mcc._atomic_npz(path, **{key: transform[key] for key in
                             ('mean', 'components', 'eigenvalues', 'scales')})
    record = {key: (int(value) if key in ('effective_rank', 'dimension') else float(value))
              for key, value in transform.items()
              if key not in ('mean', 'components', 'eigenvalues', 'scales')}
    manifest = {
        'run_fingerprint': fingerprint, 'file_sha256': _sha(path),
        'fit_partition': 'D_train only',
        'source_features': 'NeuroGPT concatenated encoder-token feature [N,2160]',
        'feature_tap': config['neurogpt_feature_tap'],
        'train_feature_count': int(len(features)), 'pca': record,
    }
    mcc._atomic_json(manifest_path, manifest)
    return {'pca': transform, 'manifest': manifest}


def _teacher_feature_targets(config: dict, identity: dict, roots: dict,
                             models: dict, data: dict, pca: dict,
                             fingerprint: str, teachers: dict,
                             teacher_manifests: dict, device: torch.device) -> tuple[dict, dict]:
    path = roots['run_cache'] / 'teacher_features_train_feedback.npz'
    manifest_path = roots['run_cache'] / 'teacher_features_train_feedback.json'
    if path.exists() or manifest_path.exists():
        if not (path.is_file() and manifest_path.is_file()):
            raise RuntimeError('incomplete NeuroGPT teacher feature cache')
        manifest = mcc._read_json(manifest_path)
        if (manifest.get('run_fingerprint') != fingerprint
                or manifest.get('file_sha256') != _sha(path)
                or manifest.get('train_uid_sha256') != identity['uid_sha256']['train']
                or manifest.get('feedback_uid_sha256') != identity['uid_sha256']['feedback']):
            raise RuntimeError('NeuroGPT teacher feature cache identity/hash mismatch')
        with np.load(resolve_local_file(path), allow_pickle=False) as saved:
            arrays = {key: np.asarray(saved[key]) for key in saved.files}
        return arrays, manifest
    arrays = {
        'train_uids': identity['uids']['train'],
        'train_y': identity['labels']['train'],
        'feedback_uids': identity['uids']['feedback'],
        'feedback_y': identity['labels']['feedback'],
    }
    for name, model in teachers.items():
        for part in ('train', 'feedback'):
            _, native, logits = mcc._teacher_metrics(
                models['teacher_adapter'], model, data['teacher_x'][part],
                identity['labels'][part], device)
            if native.shape != (len(identity['uids'][part]), 2160):
                raise RuntimeError(f'{name}/{part}: NeuroGPT feature tap must be [N,2160], got {native.shape}')
            arrays[f'{name}_{part}_features_native'] = native
            arrays[f'{name}_{part}_features_whitened'] = mcc.apply_pca_whitener(native, pca)
            arrays[f'{name}_{part}_logits'] = logits
    mcc._atomic_npz(path, **arrays)
    manifest = {
        'run_fingerprint': fingerprint, 'file_sha256': _sha(path),
        'train_uid_sha256': identity['uid_sha256']['train'],
        'feedback_uid_sha256': identity['uid_sha256']['feedback'],
        'teacher_checkpoint_sha256': {
            name: teacher_manifests[name]['checkpoint_sha256'] for name in teachers},
        'fit_partition': 'D_train; D_feedback targets are diagnostic only',
        'feature_tap': config['neurogpt_feature_tap'],
        'native_dimension': 2160, 'whitened_dimension': int(pca['dimension']),
        'pca_file_sha256': _sha(roots['run_cache'] / 'fixed_T0_pca.npz'),
    }
    mcc._atomic_json(manifest_path, manifest)
    return arrays, manifest


def _run_fingerprint(config_path: Path, config: dict, base_path: Path,
                     base_config: dict, reference_cfg: dict, identity: dict,
                     data: dict, models: dict, initial: dict,
                     teacher_manifest: dict, run_id: str, seed: int,
                     fold: int) -> str:
    neurogpt_config_path = PROJECT_ROOT / config['neurogpt_config']
    model_config_path = PROJECT_ROOT / config['neurogpt_model_config']
    return _json_sha({
        'experiment_id': config['experiment_id'], 'run_id': run_id,
        'config_sha256': _sha(config_path), 'seed': int(seed), 'fold': int(fold),
        'base_protocol_config_sha256': _sha(base_path),
        'base_protocol_id': base_config['reference_run']['protocol_id'],
        'base_resolved_config_sha256': reference_cfg['resolved_config_sha256'],
        'split_manifest_sha256': identity['sha256'],
        'source_manifest_sha256': identity['source_manifest_sha256'],
        'source_trial_manifest_sha256': identity['source_trial_manifest_sha256'],
        'student_input_manifest_sha256': _sha(data['student_input_root'] / 'manifest.json'),
        'neurogpt_config_sha256': _sha(neurogpt_config_path),
        'neurogpt_model_config_sha256': _sha(model_config_path),
        'teacher_T0_identity_sha256': teacher_manifest['teacher_identity_sha256'],
        'teacher_T0_checkpoint_sha256': teacher_manifest['checkpoint_sha256'],
        'initial_IFNet_model_sha256': initial['model_sha256'],
        'student_config': models['student_cfg'],
        'student_schedule_sha256': models['student_schedule_sha256'],
        'train_uid_sha256': identity['uid_sha256']['train'],
        'feedback_uid_sha256': identity['uid_sha256']['feedback'],
        'implementation_sha256': _json_sha({
            str(path.relative_to(PROJECT_ROOT)): _sha(path) for path in (
                Path(__file__).resolve(), Path(mcc.__file__),
                PROJECT_ROOT / 'collab/mcc_diffkd.py',
                PROJECT_ROOT / 'collab/student_feature_prior.py',
                PROJECT_ROOT / 'experiments/finetune/run_neurogpt_loso.py',
                PROJECT_ROOT / 'models/neurogpt/adapter.py',
                PROJECT_ROOT / 'models/neurogpt/neurogpt.py',
                PROJECT_ROOT / 'data/loso_source.py',
            )}),
    })


def _save_resolved(roots: dict, config_path: Path, config: dict,
                   base_path: Path, base_config: dict, resolved_cfg: dict,
                   identity: dict, models: dict, initial: dict,
                   teacher_manifest: dict, fingerprint: str,
                   run_id: str, seed: int, fold: int) -> None:
    path = roots['run_result'] / 'resolved_run.json'
    record = {
        'status': 'running', 'experiment_id': config['experiment_id'],
        'run_id': run_id, 'run_fingerprint': fingerprint,
        'config_path': str(config_path), 'config_sha256': _sha(config_path),
        'base_protocol_config': str(base_path), 'base_protocol_config_sha256': _sha(base_path),
        'base_resolved_config_sha256': resolved_cfg['resolved_config_sha256'],
        'seed': int(seed), 'fold_zero_based': int(fold),
        'target_subject_id': int(identity['manifest']['target_subject_id']),
        'feedback_subject_id': int(identity['manifest']['feedback_subject_id']),
        'train_uid_sha256': identity['uid_sha256']['train'],
        'feedback_uid_sha256': identity['uid_sha256']['feedback'],
        'test_uid_sha256': identity['uid_sha256']['test'],
        'split_manifest': identity['path'], 'split_manifest_sha256': identity['sha256'],
        'source_manifest_sha256': identity['source_manifest_sha256'],
        'student_input_manifest_sha256': _sha(roots['input_root'] / 'ifnet' / 'manifest.json'),
        'teacher_model': 'NeuroGPT', 'teacher_feature_dimension': 2160,
        'teacher_T0_checkpoint': teacher_manifest['checkpoint'],
        'teacher_T0_checkpoint_sha256': teacher_manifest['checkpoint_sha256'],
        'teacher_T0_identity_sha256': teacher_manifest['teacher_identity_sha256'],
        'initial_IFNet': initial['path'], 'initial_IFNet_file_sha256': initial['file_sha256'],
        'initial_IFNet_model_sha256': initial['model_sha256'],
        'student_schedule_sha256': models['student_schedule_sha256'],
        'student_config': models['student_cfg'],
        'optimizer_defaults': models['optimizer_defaults'],
        'conditions': list(METHODS),
        'mcc_diffkd_config': {key: base_config[key] for key in
                              ('teacher_adaptation', 'feature_space', 'diffusion', 'student',
                               'randomness', 'conditions')},
        'target_policy': 'target input/labels loaded only after all four student arms complete',
        'created_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    if path.is_file():
        old = mcc._read_json(path)
        if old.get('run_fingerprint') != fingerprint:
            raise RuntimeError(f'fold run identity changed: {path}')
        return
    mcc._atomic_json(path, record)


def _write_feature_diagnostics(config: dict, roots: dict, identity: dict,
                               models: dict, data: dict, teacher: torch.nn.Module,
                               device: torch.device, part: str) -> tuple[np.ndarray, np.ndarray]:
    metrics, features, logits = mcc._teacher_metrics(
        models['teacher_adapter'], teacher, data['teacher_x'][part],
        identity['labels'][part], device)
    if features.shape != (len(identity['uids'][part]), 2160):
        raise RuntimeError(f'NeuroGPT T0 feature tap must be [N,2160], got {features.shape}')
    return features, logits


def _load_old_ifnet_ce(seed: int, fold: int, identity: dict,
                       roots: dict, initial: dict,
                       models: dict) -> tuple[np.ndarray | None, str]:
    """Reuse the matched IFNet CE reference from the completed MIRepNet MCC run."""
    old_run = f"{models['base_mcc_run_prefix']}_seed{seed}"
    old_roots = reference._run_roots(old_run, seed, fold)
    result_root = old_roots['run_result']
    completion_path = result_root / 'fold_complete.json'
    resolved_path = result_root / 'resolved_run.json'
    evaluation_path = result_root / 'test_evaluation.json'
    predictions_path = result_root / 'test_predictions.npz'
    required = (completion_path, resolved_path, evaluation_path, predictions_path)
    if not all(Path(resolve_local_file(path)).is_file() for path in required):
        return None, 'prior MCC-DiffKD CE prediction artifacts are incomplete'
    completion = mcc._read_json(completion_path)
    old_resolved = mcc._read_json(resolved_path)
    evaluation = mcc._read_json(evaluation_path)
    if (completion.get('status') != 'complete'
            or evaluation.get('status') != 'complete'
            or evaluation.get('prediction_file_sha256') != _sha(predictions_path)
            or old_resolved.get('initial_IFNet_model_sha256') != initial['model_sha256']
            or old_resolved.get('student_schedule_sha256') != models['student_schedule_sha256']
            or old_resolved.get('student_config') != models['student_cfg']
            or old_resolved.get('train_uid_sha256') != identity['uid_sha256']['train']):
        return None, 'prior IFNet CE reference failed init/schedule/config/split identity checks'
    with np.load(resolve_local_file(predictions_path), allow_pickle=False) as saved:
        for key, expected in (('uids', identity['uids']['test']),
                              ('y', identity['labels']['test'])):
            if key not in saved or not np.array_equal(saved[key], expected):
                return None, f'prior IFNet CE reference {key} differs from target split'
        key = 'IFNET_CE_REFERENCE_logits'
        if key not in saved:
            return None, 'prior MCC-DiffKD prediction file lacks IFNET_CE_REFERENCE_logits'
        return np.asarray(saved[key], dtype=np.float32), 'strictly matched existing IFNet CE reference'


def _evaluate_target(config: dict, base_config: dict, roots: dict,
                     identity: dict, models: dict, data: dict,
                     teachers: dict, teacher_manifests: dict,
                     student_manifests: dict, T0: torch.nn.Module,
                     device: torch.device, seed: int, fold: int) -> list[dict]:
    # This is the first point at which target labels or signals are materialized.
    test_identity = _partition_identity(base_config, fold, roots,
                                        models['reference_cfg'], test_labels=True)
    if test_identity['sha256'] != identity['sha256']:
        raise RuntimeError('target-evaluation split manifest changed after training')
    target = loso_source.load_dataset_subjects('BNCI2014004', [int(fold)])
    physical = _source_uids_from_cache(data, test_identity['uids']['test'])
    source_by_uid = {str(uid): row for row, uid in enumerate(target.trial_uid.tolist())}
    if set(physical) != set(source_by_uid):
        raise RuntimeError('target NeuroGPT input UID set differs from held-out split')
    teacher_rows = np.asarray([source_by_uid[uid] for uid in physical], dtype=np.int64)
    if not np.array_equal(target.y[teacher_rows], test_identity['labels']['test']):
        raise RuntimeError('target NeuroGPT labels differ from held-out split manifest')
    target_teacher_x = models['teacher_adapter'].preprocess(
        np.asarray(target.x[teacher_rows], dtype=np.float32)).cpu().numpy().astype(np.float32)

    student_rows, _ = reference._input_rows(
        data['student_input_root'], {'test': test_identity['uids']['test']},
        {'test': test_identity['labels']['test']}, 'ifnet')
    student_raw = np.asarray(data['student_raw_mmap'][student_rows['test']], dtype=np.float32)
    target_student_x = reference._preprocess_student(
        data['student_adapter'], student_raw)

    logits_by_name = {}
    metrics_by_name = {}
    model_items = [('TEACHER_T0', models['teacher_adapter'], T0, 'teacher', target_teacher_x)]
    for name in ('T_CE', 'T_MCC'):
        manifest = mcc._read_json(roots['run_result'] / f'teacher_{name}.json')
        if manifest.get('checkpoint_sha256') != teacher_manifests[name]['checkpoint_sha256']:
            raise RuntimeError(f'{name} teacher checkpoint manifest changed before evaluation')
        model = mcc._load_new_checkpoint(
            models['teacher_adapter'], roots['run_weights'] / f'teacher_{name}.pt',
            manifest, device)
        model_items.append((f'TEACHER_{name}', models['teacher_adapter'], model,
                            'teacher', target_teacher_x))
    for condition in METHODS:
        manifest = mcc._read_json(roots['run_result'] / f'student_{condition}.json')
        if manifest.get('checkpoint_sha256') != student_manifests[condition]['checkpoint_sha256']:
            raise RuntimeError(f'{condition} IFNet checkpoint manifest changed before evaluation')
        model = mcc._load_new_checkpoint(
            models['student_adapter'], roots['run_weights'] / f'student_{condition}.pt',
            manifest, device)
        model_items.append((condition, models['student_adapter'], model,
                            'student', target_student_x))
    for name, adapter, model, role, values in model_items:
        _, logits = reference._infer(
            adapter, model, values, device,
            batch_size=32 if role == 'teacher' else 64,
            return_features=False)
        logits_by_name[name] = logits.astype(np.float32, copy=False)
        metrics_by_name[name] = reference._metric_values(
            test_identity['labels']['test'], logits)

    ce_logits, ce_status = _load_old_ifnet_ce(
        seed, fold, test_identity, roots, models['initial_student'], models)
    if ce_logits is not None:
        logits_by_name['IFNET_CE_REFERENCE'] = ce_logits
        metrics_by_name['IFNET_CE_REFERENCE'] = reference._metric_values(
            test_identity['labels']['test'], ce_logits)
    rows = []
    for name, metrics in metrics_by_name.items():
        role = 'teacher' if name.startswith('TEACHER_') else 'student'
        model_name = 'NeuroGPT' if role == 'teacher' else 'IFNet'
        rows.append({
            'condition': name, 'model_role': role, 'model': model_name,
            'seed': int(seed), 'target_subject_id': int(fold + 1),
            'n_trials': int(metrics['n']),
            'balanced_accuracy': float(metrics['balanced_accuracy']),
            'accuracy': float(metrics['accuracy']), 'kappa': float(metrics['kappa']),
            'cross_entropy': float(metrics['cross_entropy']),
            'prediction_count_0': int(metrics['prediction_counts'][0]),
            'prediction_count_1': int(metrics['prediction_counts'][1]),
            'collapse': bool(metrics['collapse']),
            'test_uid_sha256': test_identity['uid_sha256']['test'],
        })
    prediction_path = roots['run_result'] / 'test_predictions.npz'
    predictions = {'uids': test_identity['uids']['test'],
                   'y': test_identity['labels']['test']}
    predictions.update({f'{key}_logits': value for key, value in logits_by_name.items()})
    mcc._atomic_npz(prediction_path, **predictions)
    mcc._atomic_csv(roots['run_result'] / 'fold_metrics.csv', rows)
    mcc._atomic_json(roots['run_result'] / 'test_evaluation.json', {
        'status': 'complete', 'seed': int(seed), 'target_subject_id': int(fold + 1),
        'split_manifest_sha256': test_identity['sha256'],
        'test_uid_sha256': test_identity['uid_sha256']['test'],
        'prediction_file': str(prediction_path),
        'prediction_file_sha256': _sha(prediction_path),
        'ifnet_ce_reference': ce_status,
        'target_policy': 'read only after all four methods in this fold completed',
    })
    return rows


def _train_fold(config_path: Path, config: dict, run_id: str, seed: int,
                fold: int, device: torch.device, progress_path: str | None,
                stop_file: str | None, smoke: bool = False) -> dict:
    base_path, base_config = _base_config(config, seed)
    reference._seed_everything(seed + 1009 * fold, device)
    roots = _run_roots(run_id, seed, fold)
    resolved, reference_cfg = reference._load_resolved_reference(base_config)
    identity = _partition_identity(base_config, fold, roots, reference_cfg)
    data = reference._load_fold_data(identity, roots, resolved['student_config'], device)

    ng_config_path = PROJECT_ROOT / config['neurogpt_config']
    ng_model_path = PROJECT_ROOT / config['neurogpt_model_config']
    ng_exp, ng_model_spec = _yaml(ng_config_path), _yaml(ng_model_path)
    source_all, train_source, teacher_adapter, adapter_cfg = _load_neurogpt_source(
        identity, data, device, ng_exp, ng_model_spec)
    T0, T0_manifest = _load_or_train_t0(
        config, base_config, identity, roots, data, source_all, train_source,
        teacher_adapter, adapter_cfg, ng_exp, ng_model_spec, ng_config_path,
        ng_model_path, seed, fold, device, progress_path, stop_file, smoke)
    T0.eval()
    if _stop_requested(stop_file) and not smoke:
        return {'status': 'paused', 'stage': 'after_neurogpt_T0'}

    initial = reference._ensure_student_initial_state(roots, resolved, reference_cfg, seed)
    student_adapter = reference.get_adapter('ifnet', device=device,
                                             **resolved['student_config'])
    student_schedule = reference._epoch_schedule(
        len(identity['uids']['train']), int(resolved['student_config']['batch_size']),
        int(resolved['student_config']['epochs']), seed)
    models = {
        'teacher_adapter': teacher_adapter, 'teacher_model': T0,
        'teacher_checkpoint': str(roots['run_weights'] / 'teacher_T0_neurogpt.pt'),
        'teacher_checkpoint_sha256': T0_manifest['checkpoint_sha256'],
        'teacher_provenance': T0_manifest,
        'student_adapter': student_adapter,
        'student_cfg': resolved['student_config'],
        'optimizer_defaults': resolved['optimizer_defaults'],
        'student_schedule': student_schedule,
        'student_schedule_sha256': reference._schedule_sha(
            student_schedule, identity['uids']['train']),
        'initial_student': initial,
        'base_mcc_run_prefix': config['student_reference_run_prefix'],
        'reference_cfg': reference_cfg,
    }
    models['initial_student'] = initial
    data['student_x'] = data['student_x']
    fingerprint = _run_fingerprint(
        config_path, config, base_path, base_config, reference_cfg, identity,
        data, models, initial, T0_manifest, run_id, seed, fold)
    _save_resolved(roots, config_path, config, base_path, base_config,
                   reference_cfg, identity, models, initial, T0_manifest,
                   fingerprint, run_id, seed, fold)
    complete_path = roots['run_result'] / 'fold_complete.json'
    if complete_path.is_file():
        complete = mcc._read_json(complete_path)
        evaluation = roots['run_result'] / 'test_evaluation.json'
        prediction = roots['run_result'] / 'test_predictions.npz'
        if (complete.get('run_fingerprint') != fingerprint
                or complete.get('status') != 'complete'
                or not evaluation.is_file() or not prediction.is_file()
                or mcc._read_json(evaluation).get('prediction_file_sha256') != _sha(prediction)):
            raise RuntimeError('existing fold completion/result identity is invalid')
        return {'status': 'complete', 'seed': seed, 'target_subject_id': fold + 1,
                'run_fingerprint': fingerprint, 'resumed_existing': True}

    t0_train, t0_train_logits = _write_feature_diagnostics(
        config, roots, identity, models, data, T0, device, 'train')
    t0_feedback, t0_feedback_logits = _write_feature_diagnostics(
        config, roots, identity, models, data, T0, device, 'feedback')
    pca_record = _fit_neurogpt_pca(t0_train, roots, base_config, fingerprint)
    mcc._atomic_npz(
        roots['run_cache'] / 'T0_features_train_feedback.npz',
        train_uids=identity['uids']['train'], train_y=identity['labels']['train'],
        train_features=t0_train, train_logits=t0_train_logits,
        feedback_uids=identity['uids']['feedback'],
        feedback_y=identity['labels']['feedback'],
        feedback_features=t0_feedback, feedback_logits=t0_feedback_logits)
    mcc._atomic_csv(roots['run_result'] / 'teacher_T0_source_diagnostics.csv',
                    mcc._teacher_diagnostic_rows(
                        'T0', T0, teacher_adapter, data, identity, device, 0))
    if _stop_requested(stop_file) and not smoke:
        return {'status': 'paused', 'stage': 'after_T0_feature_audit'}

    max_teacher_epochs = 2 if smoke else None
    teachers, teacher_manifests = {}, {}
    for name in mcc.TEACHER_NAMES:
        model, manifest = mcc._adapt_teacher(
            name, base_config, identity, roots, models, data, fingerprint,
            device, stop_file, max_epochs=max_teacher_epochs)
        if model is None:
            return {'status': 'paused', 'stage': f'teacher_{name}', **manifest}
        teachers[name], teacher_manifests[name] = model, manifest

    teacher_features, feature_manifest = _teacher_feature_targets(
        config, identity, roots, models, data, pca_record['pca'], fingerprint,
        teachers, teacher_manifests, device)
    dimension = int(pca_record['pca']['dimension'])
    projection_np, projection_manifest = mcc._make_fixed_q(
        dimension, fold, base_config, roots, fingerprint)
    prior_seed = int(base_config['randomness']['diffusion_seed_base']) + 31 * fold
    prior_init, prior_init_hash = mcc._prior_init_state(dimension, prior_seed, base_config)
    prior_init_path = roots['run_weights'] / 'prior_initial_state.pt'
    mcc._atomic_torch(prior_init_path, {
        'run_fingerprint': fingerprint, 'model_sha256': prior_init_hash,
        'model': prior_init})
    priors, prior_manifests = {}, {}
    for name in mcc.TEACHER_NAMES:
        prior, manifest = mcc._fit_denoiser(
            name, base_config, identity, roots, teacher_features, fingerprint,
            prior_init, prior_init_hash, device, stop_file,
            max_updates=4 if smoke else None)
        if prior is None:
            return {'status': 'paused', 'stage': f'prior_{name}', **manifest}
        priors[name], prior_manifests[name] = prior, manifest

    student_manifests = {}
    for condition in METHODS:
        teacher_name = mcc.CONDITION_TEACHER[condition]
        use_diffusion = mcc.CONDITION_DIFFUSION[condition]
        status, manifest = mcc._fit_student(
            condition, base_config, identity, roots, models, initial, data,
            teacher_features, feature_manifest, projection_np, projection_manifest,
            priors[teacher_name] if use_diffusion else None,
            prior_manifests[teacher_name] if use_diffusion else None,
            fingerprint, device, stop_file, max_epochs=2 if smoke else None)
        if status is not None:
            return {'status': 'paused', 'stage': f'student_{condition}', **status}
        student_manifests[condition] = manifest

    if smoke:
        mcc._atomic_json(roots['run_result'] / 'smoke_result.json', {
            'status': 'passed', 'run_fingerprint': fingerprint,
            'teacher': 'NeuroGPT', 'teacher_feature_dimension': 2160,
            'pca_dimension': dimension,
            'teacher_adaptation_epochs': {key: value['epochs']
                                          for key, value in teacher_manifests.items()},
            'prior_updates': {key: value['final_update']
                              for key, value in prior_manifests.items()},
            'student_epochs': {key: value['final_epoch']
                               for key, value in student_manifests.items()},
            'target_evaluated': False})
        return {'status': 'complete', 'seed': seed, 'target_subject_id': fold + 1,
                'run_fingerprint': fingerprint, 'smoke': True}

    if _stop_requested(stop_file):
        return {'status': 'paused', 'stage': 'before_target_evaluation'}
    rows = _evaluate_target(
        config, base_config, roots, identity, models, data,
        teachers, teacher_manifests, student_manifests, T0, device, seed, fold)
    completion = {
        'status': 'complete', 'experiment_id': config['experiment_id'],
        'run_fingerprint': fingerprint, 'seed': int(seed),
        'target_subject_id': int(fold + 1),
        'feedback_subject_id': int(identity['manifest']['feedback_subject_id']),
        'train_uid_sha256': identity['uid_sha256']['train'],
        'teacher_T0_checkpoint_sha256': T0_manifest['checkpoint_sha256'],
        'teacher_manifests': {key: value['checkpoint_sha256']
                              for key, value in teacher_manifests.items()},
        'prior_manifests': {key: value['checkpoint_sha256']
                            for key, value in prior_manifests.items()},
        'student_manifests': {key: value['checkpoint_sha256']
                              for key, value in student_manifests.items()},
        'pca_sha256': pca_record['manifest']['file_sha256'],
        'Q_sha256': projection_manifest['file_sha256'],
        'teacher_features_sha256': feature_manifest['file_sha256'],
        'test_evaluation_sha256': _sha(roots['run_result'] / 'test_evaluation.json'),
        'completed_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    mcc._atomic_json(complete_path, completion)
    mcc._atomic_json(roots['run_result'] / 'resolved_run.json', {
        **mcc._read_json(roots['run_result'] / 'resolved_run.json'),
        'status': 'complete', 'run_fingerprint': fingerprint,
        'fold_complete_sha256': _sha(complete_path)})
    # Keep metrics, predictions, histories and provenance. Fold-specific model
    # weights and fitted-feature caches are temporary after verified evaluation.
    shutil.rmtree(require_external_output(roots['run_weights']), ignore_errors=True)
    shutil.rmtree(require_external_output(roots['run_cache']), ignore_errors=True)
    return {'status': 'complete', 'seed': seed, 'target_subject_id': fold + 1,
            'run_fingerprint': fingerprint, 'n_metric_rows': len(rows)}


def _stop_requested(stop_file: str | None) -> bool:
    return bool(stop_file and Path(stop_file).exists())


def _enqueue(config_path: Path, config: dict, seeds: list[int], folds: list[int],
             smoke: bool, queue_root: str | None = None) -> list[str]:
    from experiments.distill import queue as queue_module
    config_path = config_path.resolve()
    config_sha = _sha(config_path)
    if smoke:
        seeds, folds = [666], [0]
    job_ids = []
    for seed in seeds:
        if seed not in config['seeds']:
            raise ValueError(f'seed {seed} is not configured')
        run_id = (f"{config['run_id_prefix']}_smoke_seed{seed}" if smoke else
                  f"{config['run_id_prefix']}_seed{seed}")
        for fold in folds:
            if fold < 0 or fold > 8:
                raise ValueError(f'fold must be in 0..8, got {fold}')
            snapshot = {
                'kind': 'neurogpt_mcc_diffkd_loso_v1',
                'config': str(config_path), 'config_sha256': config_sha,
                'run_id': run_id, 'run_group': config['run_id_prefix'],
                'seed': int(seed), 'fold': int(fold),
                'stage': 'smoke' if smoke else 'formal',
                'seeds': list(config['seeds']), 'folds': list(range(9)),
                'args': {'dataset': 'BNCI2014004', 'teacher': 'NeuroGPT',
                         'student': 'IFNet', 'seed': int(seed),
                         'folds': [int(fold)], 'methods': list(METHODS)},
            }
            job_id = queue_module.enqueue_snapshot(
                snapshot, root=queue_root or queue_module.DEFAULT_ROOT,
                argv=['enqueue-neurogpt-mcc-diffkd', '--config', str(config_path),
                      '--seed', str(seed), '--fold', str(fold)],
                label=('NeuroGPT→IFNet MCC+DiffKD smoke' if smoke else
                       f'NeuroGPT→IFNet MCC+DiffKD seed={seed} subject={fold+1}'))
            job_ids.append(job_id)
    return job_ids


def _write_summary(config: dict) -> dict:
    run_prefix = config['run_id_prefix']
    all_rows = []
    expected = {(seed, fold) for seed in config['seeds'] for fold in range(9)}
    seen = set()
    missing = []
    for seed, fold in sorted(expected):
        run_id = f'{run_prefix}_seed{seed}'
        roots = reference._run_roots(run_id, seed, fold)
        result_path = roots['run_result'] / 'fold_metrics.csv'
        eval_path = roots['run_result'] / 'test_evaluation.json'
        complete_path = roots['run_result'] / 'fold_complete.json'
        if not all(Path(resolve_local_file(path)).is_file()
                   for path in (result_path, eval_path, complete_path)):
            missing.append({'seed': seed, 'target_subject_id': fold + 1})
            continue
        ev = mcc._read_json(eval_path)
        complete = mcc._read_json(complete_path)
        if (ev.get('status') != 'complete' or complete.get('status') != 'complete'
                or ev.get('prediction_file_sha256') != _sha(
                    roots['run_result'] / 'test_predictions.npz')):
            raise RuntimeError(f'seed={seed} subject={fold+1}: invalid prediction provenance')
        rows = pd.read_csv(resolve_local_file(result_path)).to_dict('records')
        if not rows:
            raise RuntimeError(f'empty fold metrics: {result_path}')
        if (seed, fold) in seen:
            raise RuntimeError(f'duplicate fold results for seed={seed} target={fold+1}')
        seen.add((seed, fold))
        all_rows.extend(rows)
    if missing:
        record = {'status': 'incomplete', 'missing_folds': missing,
                  'completed_folds': len(seen), 'expected_folds': len(expected)}
        report_dir = REPORTS_ROOT / config['storage']['report']
        _atomic_report_json(report_dir / 'completion.json', record)
        return record
    expected_conditions = set(TEACHER_METHODS) | set(METHODS) | {'IFNET_CE_REFERENCE'}
    for seed in config['seeds']:
        for condition in expected_conditions - {'IFNET_CE_REFERENCE'}:
            matches = [row for row in all_rows
                       if int(row['seed']) == seed and row['condition'] == condition]
            if len(matches) != 9:
                raise RuntimeError(f'{condition}/seed{seed}: expected 9 fold metrics, got {len(matches)}')

    summary_rows = []
    condition_order = [*TEACHER_METHODS, 'IFNET_CE_REFERENCE', *METHODS]
    for condition in condition_order:
        selected = [row for row in all_rows if row['condition'] == condition]
        if not selected:
            continue
        means = {}
        for metric in ('accuracy', 'balanced_accuracy', 'kappa', 'cross_entropy'):
            per_seed = []
            for seed in config['seeds']:
                values = [float(row[metric]) for row in selected if int(row['seed']) == seed]
                if len(values) == 9:
                    per_seed.append(float(np.mean(values)))
            if len(per_seed) != 3:
                means[metric] = None
                means[f'{metric}_seed_sd'] = None
                continue
            scale = 100.0 if metric in ('accuracy', 'balanced_accuracy') else 1.0
            means[metric] = float(np.mean(per_seed) * scale)
            means[f'{metric}_seed_sd'] = float(np.std(per_seed, ddof=1) * scale)
        subject_values = {}
        for subject in range(1, 10):
            seeds_subject = [float(row['balanced_accuracy']) for row in selected
                             if int(row['target_subject_id']) == subject]
            if len(seeds_subject) == 3:
                subject_values[subject] = float(np.mean(seeds_subject) * 100.0)
        summary_rows.append({
            'condition': condition, 'model': ('NeuroGPT' if condition in TEACHER_METHODS
                                               else 'IFNet'),
            'n_seeds': len({int(row['seed']) for row in selected}),
            'n_subjects': len(subject_values),
            'accuracy_mean_percent': means['accuracy'],
            'accuracy_seed_sd_pp': means['accuracy_seed_sd'],
            'balanced_accuracy_mean_percent': means['balanced_accuracy'],
            'balanced_accuracy_seed_sd_pp': means['balanced_accuracy_seed_sd'],
            'kappa_mean': means['kappa'], 'cross_entropy_mean': means['cross_entropy'],
        })

    bootstrap_rng = np.random.default_rng(int(config['report']['bootstrap_seed']))
    draw = bootstrap_rng.integers(0, 9, size=(int(config['report']['bootstrap_draws']), 9))
    paired_rows = []
    by_condition_subject = {}
    for condition in condition_order:
        selected = [row for row in all_rows if row['condition'] == condition]
        by_condition_subject[condition] = {}
        for subject in range(1, 10):
            values = [float(row['balanced_accuracy']) for row in selected
                      if int(row['target_subject_id']) == subject]
            if len(values) == 3:
                by_condition_subject[condition][subject] = float(np.mean(values) * 100.0)
    baseline = by_condition_subject.get('IFNET_CE_REFERENCE', {})
    for condition in METHODS:
        current = by_condition_subject.get(condition, {})
        shared = sorted(set(current) & set(baseline))
        if len(shared) != 9:
            continue
        differences = np.asarray([current[subject] - baseline[subject]
                                  for subject in shared], dtype=np.float64)
        sampled = differences[draw].mean(axis=1)
        paired_rows.append({
            'comparison': f'{condition} - IFNET_CE_REFERENCE',
            'method': condition, 'baseline': 'IFNET_CE_REFERENCE',
            'n_seeds': 3, 'n_subjects': 9,
            'mean_balanced_accuracy_difference_pp': float(differences.mean()),
            'paired_bootstrap_95ci_low_pp': float(np.percentile(sampled, 2.5)),
            'paired_bootstrap_95ci_high_pp': float(np.percentile(sampled, 97.5)),
            'wins': int(np.sum(differences > 1e-6)),
            'ties': int(np.sum(np.abs(differences) <= 1e-6)),
            'losses': int(np.sum(differences < -1e-6)),
            'per_subject_differences_pp': json.dumps(differences.tolist()),
        })

    report_dir = REPORTS_ROOT / config['storage']['report']
    report_dir.mkdir(parents=True, exist_ok=True)
    mcc._report_atomic_csv(report_dir / 'fold_metrics.csv', all_rows)
    mcc._report_atomic_csv(report_dir / 'metric_summary.csv', summary_rows)
    mcc._report_atomic_csv(report_dir / 'paired_differences.csv', paired_rows)
    report = {
        'status': 'complete', 'experiment_id': config['experiment_id'],
        'dataset': 'BNCI2014004', 'teacher': 'NeuroGPT', 'student': 'IFNet',
        'conditions': condition_order, 'seeds': config['seeds'], 'n_subjects': 9,
        'aggregation': 'equal mean over 9 target subjects per seed, then equal mean over seeds',
        'paired_inference_unit': 'target subject after averaging seeds within subject',
        'bootstrap_draws': int(config['report']['bootstrap_draws']),
        'bootstrap_seed': int(config['report']['bootstrap_seed']),
        'input_policy': 'NeuroGPT per-trial channel z-score; IFNet native two-band preprocessing; no EA',
        'ifnet_ce_reference': 'reused only after exact init, schedule, config, UID, prediction-hash checks',
        'summary': summary_rows, 'paired_differences': paired_rows,
        'report_files': ['fold_metrics.csv', 'metric_summary.csv',
                         'paired_differences.csv', 'summary.xlsx'],
    }
    _atomic_report_json(report_dir / 'summary.json', report)
    _write_workbook(report_dir / 'summary.xlsx', summary_rows, paired_rows, report)
    _atomic_report_json(report_dir / 'completion.json', {
        'status': 'complete', 'folds': len(seen), 'expected_folds': len(expected),
        'summary_sha256': _sha(report_dir / 'summary.json'),
    })
    return report


def _write_workbook(path: Path, summary_rows: list[dict], paired_rows: list[dict], report: dict):
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = 'Summary'
    sheet.sheet_view.showGridLines = False
    headers = ['model', 'method', 'n_seed', 'n_subject',
               'Accuracy mean (%)', 'Accuracy seed SD (pp)',
               'Balanced Accuracy mean (%)', 'Balanced Accuracy seed SD (pp)',
               'Kappa mean', 'Cross Entropy mean']
    sheet.append(headers)
    navy = PatternFill('solid', fgColor='1F4E78')
    for cell in sheet[1]:
        cell.fill = navy
        cell.font = Font(color='FFFFFF', bold=True)
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
    for row in summary_rows:
        sheet.append([row['model'], row['condition'], row['n_seeds'], row['n_subjects'],
                      row['accuracy_mean_percent'], row['accuracy_seed_sd_pp'],
                      row['balanced_accuracy_mean_percent'], row['balanced_accuracy_seed_sd_pp'],
                      row['kappa_mean'], row['cross_entropy_mean']])
    teacher_fill = PatternFill('solid', fgColor='FAC090')
    baseline_fill = PatternFill('solid', fgColor='93CDDD')
    for row_index, row in enumerate(summary_rows, start=2):
        fill = teacher_fill if row['model'] == 'NeuroGPT' else (
            baseline_fill if row['condition'] == 'IFNET_CE_REFERENCE' else None)
        if fill:
            for cell in sheet[row_index]:
                cell.fill = fill
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(horizontal='center', vertical='center')
            if cell.column >= 5 and cell.value is not None:
                cell.number_format = '0.00'
    note_row = sheet.max_row + 2
    notes = [
        '004 / session_3; 7 D_train + 1 diagnostic D_feedback + 1 D_test; seeds 666, 667, 668.',
        'Metric aggregation: equal-weight mean across 9 target subjects within each seed, then equal mean across seeds.',
        'NeuroGPT T0 is fine-tuned on D_train only; MCC teacher adaptation and Diffusion priors use D_train only.',
        'NeuroGPT features are 2160-D concatenated encoder tokens; PCA is fit on D_train and capped at 32 dimensions.',
        'IFNet uses its existing no-EA two-band input; NeuroGPT uses per-trial channel z-score. No target EA is used.',
        'The IFNet CE reference is reused only if initialization, schedule, config, split UIDs and prediction hashes match.',
    ]
    for index, note in enumerate(notes):
        sheet.cell(note_row + index, 1, note)
        sheet.merge_cells(start_row=note_row + index, start_column=1,
                          end_row=note_row + index, end_column=len(headers))
        sheet.cell(note_row + index, 1).alignment = Alignment(wrap_text=True, vertical='top')
    sheet.freeze_panes = 'C2'
    for column, width in enumerate([18, 30, 10, 12, 20, 22, 25, 28, 14, 20], start=1):
        sheet.column_dimensions[chr(64 + column)].width = width

    paired = workbook.create_sheet('Paired vs IFNet CE')
    paired.sheet_view.showGridLines = False
    pheaders = ['Comparison', 'n_seed', 'n_subject', 'BA difference (pp)',
                '95% CI low (pp)', '95% CI high (pp)', 'Win', 'Tie', 'Loss']
    paired.append(pheaders)
    for cell in paired[1]:
        cell.fill = navy
        cell.font = Font(color='FFFFFF', bold=True)
    for row in paired_rows:
        paired.append([row['comparison'], row['n_seeds'], row['n_subjects'],
                       row['mean_balanced_accuracy_difference_pp'],
                       row['paired_bootstrap_95ci_low_pp'],
                       row['paired_bootstrap_95ci_high_pp'], row['wins'], row['ties'], row['losses']])
    for row in paired.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(horizontal='center')
            if cell.column in (4, 5, 6):
                cell.number_format = '0.00'
    for column, width in enumerate([34, 10, 12, 22, 18, 19, 8, 8, 8], start=1):
        paired.column_dimensions[chr(64 + column)].width = width
    workbook.save(require_report_output(path))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--expected-config-sha256')
    parser.add_argument('--run-id')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--fold', type=int, help='zero-based held-out subject')
    parser.add_argument('--seeds', nargs='+', type=int, default=[666, 667, 668])
    parser.add_argument('--folds', nargs='+', type=int, default=list(range(9)))
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--progress')
    parser.add_argument('--stop-file')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--enqueue', action='store_true')
    parser.add_argument('--queue-root')
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args(argv)
    try:
        config_path = args.config.resolve()
        if args.expected_config_sha256 and _sha(config_path) != args.expected_config_sha256:
            raise ValueError('queued config checksum mismatch')
        config = _yaml(config_path)
        _check_config(config)
        if args.summarize:
            result = _write_summary(config)
            print(json.dumps({'status': result.get('status'),
                              'summary': str(REPORTS_ROOT / config['storage']['report'])},
                             ensure_ascii=False), flush=True)
            return 0 if result.get('status') == 'complete' else 1
        if args.enqueue:
            ids = _enqueue(config_path, config, args.seeds, args.folds,
                           args.smoke, args.queue_root)
            print(f'[queue] submitted {len(ids)} NeuroGPT MCC-DiffKD cells', flush=True)
            return 0
        if args.seed is None or args.fold is None:
            parser.error('--seed and --fold are required for a worker run')
        if args.seed not in config['seeds'] or not 0 <= args.fold <= 8:
            parser.error('seed/fold outside configured experiment')
        run_id = args.run_id or f"{config['run_id_prefix']}_seed{args.seed}"
        if args.smoke and '_smoke_' not in run_id:
            run_id = run_id.replace(f'_seed{args.seed}', f'_smoke_seed{args.seed}')
        device = _device(args.gpu)
        try:
            result = _train_fold(config_path, config, run_id, args.seed,
                                 args.fold, device, args.progress,
                                 args.stop_file, args.smoke)
        except InterruptedError as exc:
            result = {'status': 'paused', 'message': str(exc)}
        if args.progress:
            status = 'completed' if result.get('status') == 'complete' else 'paused'
            reference._atomic_json(Path(args.progress), {
                'run_id': run_id, 'status': status, 'total_cells': 1,
                'completed_cells': 1 if status == 'completed' else 0,
                'records': [result], 'message': result.get('message', ''),
                'updated_at': time.time(),
            })
        print(json.dumps(result, ensure_ascii=False, default=str), flush=True)
        return 0 if result.get('status') == 'complete' else 75
    except Exception as exc:
        traceback.print_exc()
        print(f'[neurogpt-mcc-diffkd] {type(exc).__name__}: {exc}',
              file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
