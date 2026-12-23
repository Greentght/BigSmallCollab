"""Data, manifests, schedules, and durable storage for the sample utility pilot."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
import yaml

import config
from experiments.finetune import run_loso_five_datasets as canonical
from experiments.finetune import run_loso_small_baselines as small_baselines
from experiments.storage import (BNCI14004_SOURCE_ROOT, DATA_CACHE_ROOT,
                                 RESULTS_ROOT, WEIGHTS_ROOT,
                                 require_external_output, resolve_local_file)
from experiments.distill.sample_utility_splits import fold_masks
from models import get_adapter


PROTOCOL_ID = 'sample_utility_adaptive_rl_loso_pilot_v1'
CONFIG_PATH = Path('configs/experiments/loso/sample_utility_adaptive_rl_loso_pilot.yaml')
CONFIG_SHA = None
CACHE_ROOT = require_external_output(DATA_CACHE_ROOT / PROTOCOL_ID / 'BNCI2014004')
WEIGHT_ROOT = require_external_output(WEIGHTS_ROOT / PROTOCOL_ID)
RESULT_ROOT = require_external_output(RESULTS_ROOT / 'distill' / PROTOCOL_ID)
RUN_SEED = 666
SOURCE_VARIANT = 'legacy_flat'
SELECTED_SESSION = 'session_3'


def configure_run_identity(protocol_id: str, seed: int, *,
                           source_variant: str | None = None,
                           selected_session: str | None = None) -> None:
    """Select an isolated external artifact namespace for one resolved run."""
    global PROTOCOL_ID, CACHE_ROOT, WEIGHT_ROOT, RESULT_ROOT, RUN_SEED
    global SOURCE_VARIANT, SELECTED_SESSION
    protocol_id = str(protocol_id)
    seed = int(seed)
    if not protocol_id.replace('_', '').isalnum() or seed not in (666, 667, 668):
        raise ValueError(f'unsupported sample-utility run identity: {protocol_id!r}/{seed}')
    if source_variant is None:
        source_variant = ('wide_fre_band'
                          if protocol_id.startswith('sample_utility_adaptive_weight_wideband_v1')
                          or protocol_id.startswith('sample_utility_adaptive_weight_tune_v1')
                          else 'legacy_flat')
    if selected_session is None:
        selected_session = '3test' if source_variant == 'wide_fre_band' else 'session_3'
    PROTOCOL_ID, RUN_SEED = protocol_id, seed
    SOURCE_VARIANT = str(source_variant)
    SELECTED_SESSION = str(selected_session)
    if protocol_id == 'sample_utility_adaptive_rl_loso_pilot_v1' and seed == 666:
        # Keep the historical pilot readable at its original paths.
        CACHE_ROOT = require_external_output(DATA_CACHE_ROOT / protocol_id / 'BNCI2014004')
        WEIGHT_ROOT = require_external_output(WEIGHTS_ROOT / protocol_id)
        RESULT_ROOT = require_external_output(RESULTS_ROOT / 'distill' / protocol_id)
    else:
        seed_name = f'seed_{seed}'
        CACHE_ROOT = require_external_output(
            DATA_CACHE_ROOT / protocol_id / 'BNCI2014004' / seed_name)
        WEIGHT_ROOT = require_external_output(WEIGHTS_ROOT / protocol_id / seed_name)
        RESULT_ROOT = require_external_output(
            RESULTS_ROOT / 'distill' / protocol_id / seed_name)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(resolve_local_file(path)).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def hash_json(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'), default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def hash_uids(uids) -> str:
    arr = np.ascontiguousarray(np.asarray(uids, dtype=np.int64))
    digest = hashlib.sha256()
    digest.update(str(arr.shape).encode())
    digest.update(arr.tobytes())
    return digest.hexdigest()


def _require_values(section: str, actual: dict, expected: dict) -> None:
    for key, value in expected.items():
        if actual.get(key) != value:
            raise ValueError(f'pilot {section}.{key} must be {value!r}, got {actual.get(key)!r}')


def _validate_runtime_settings(raw: dict, student_cfg: dict, teacher_cfg: dict,
                               *, tuning_mode: bool = False) -> None:
    if tuning_mode:
        loss = raw.get('loss', {})
        for key, expected in (('lam_feature', 0.0),
                              ('kd_denominator', 'actual_batch_size')):
            _require_values('loss', loss, {key: expected})
        try:
            if (float(loss['ce_weight']) <= 0 or float(loss['lam_kd']) < 0
                    or float(loss['temperature']) <= 0
                    or not np.isfinite(float(loss['ce_weight']))
                    or not np.isfinite(float(loss['lam_kd']))
                    or not np.isfinite(float(loss['temperature']))):
                raise ValueError('loss.ce_weight and temperature must be > 0; lam_kd must be >= 0')
        except (KeyError, TypeError) as exc:
            raise ValueError('tuning config requires numeric loss.lam_kd and temperature') from exc

        controller = raw.get('controller', {})
        hidden_dims = controller.get('hidden_dims')
        if (not isinstance(hidden_dims, list) or len(hidden_dims) != 2
                or any(not isinstance(value, int) or value <= 0 for value in hidden_dims)):
            raise ValueError('controller.hidden_dims must contain two positive integers')
        if controller.get('activation') not in {'silu', 'relu', 'gelu', 'tanh'}:
            raise ValueError('controller.activation must be silu, relu, gelu, or tanh')
        try:
            lower = float(controller['output_min'])
            upper = float(controller['output_max'])
            lr = float(controller['lr'])
            weight_decay = float(controller['weight_decay'])
            betas = tuple(float(value) for value in controller['betas'])
            eps = float(controller['eps'])
            feedback_batch_size = int(controller['feedback_batch_size'])
            update_every = int(controller['update_every_student_batches'])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('invalid numeric controller settings in tuning config') from exc
        if not 0 < lower < upper < 1:
            raise ValueError('controller bounds must satisfy 0 < output_min < output_max < 1')
        if (not np.isfinite(lr) or lr <= 0 or not np.isfinite(weight_decay)
                or weight_decay < 0 or len(betas) != 2
                or any(not 0 <= value < 1 for value in betas)
                or not np.isfinite(eps) or eps <= 0
                or feedback_batch_size <= 0 or update_every <= 0):
            raise ValueError('controller lr/eps must be positive; other settings are out of range')
        if controller.get('optimizer') not in {'adam', 'adamw'}:
            raise ValueError('controller.optimizer must be adam or adamw')
        _require_values('controller', controller, {
            'scheduler': 'none', 'entropy_coefficient': 0.0,
        })
        clip = controller.get('gradient_clip')
        if clip is not None and (not np.isfinite(float(clip)) or float(clip) <= 0):
            raise ValueError('controller.gradient_clip must be null or positive')

        _require_values('rl', raw.get('rl', {}), {
            'baseline_initial': 0.0, 'baseline_ema_decay': 0.9,
            'advantage_normalization': 'none', 'log_prob_reduction': 'sum',
        })
        _require_values('execution', raw.get('execution', {}), {
            'precision': 'fp32', 'amp': False,
            'student_optimizer_foreach': False, 'student_optimizer_fused': False,
            'gradient_accumulation': 1, 'checkpoint_every_epochs': 1, 'num_workers': 0,
        })
        report = raw.get('report', {})
        _require_values('report', report, {
            'primary_metric': 'balanced_accuracy', 'bootstrap_draws': 10000,
            'bootstrap_seed': 666, 'primary_pvalue_correction': 'holm',
        })
        valid_comparisons = {'adaptive_vs_kd_all', 'adaptive_vs_shuffle'}
        family = report.get('primary_pvalue_family')
        if not isinstance(family, list) or not set(family).issubset(valid_comparisons):
            raise ValueError(f'unsupported tuning p-value family: {family!r}')
        _require_values('student_config', student_cfg, {
            'batch_size': 16, 'epochs': 100, 'lr': 0.001, 'weight_decay': 0.01,
        })
        _require_values('teacher_config', teacher_cfg, {
            'batch_size': 8, 'epochs': 10, 'lr': 0.0001,
            'weight_decay': 1e-6, 'optimizer': 'adam',
        })
        return

    _require_values('loss', raw.get('loss', {}), {
        'ce_weight': 1.0, 'lam_kd': 0.5, 'temperature': 2.0,
        'lam_feature': 0.0, 'kd_denominator': 'actual_batch_size',
    })
    _require_values('controller', raw.get('controller', {}), {
        'hidden_dims': [128, 64], 'activation': 'silu',
        'output_min': 0.05, 'output_max': 0.95,
        'optimizer': 'adam', 'lr': 0.001, 'weight_decay': 0.0,
        'betas': [0.9, 0.999], 'eps': 1e-8, 'scheduler': 'none',
        'update_every_student_batches': 1, 'feedback_batch_size': 16,
        'entropy_coefficient': 0.0, 'gradient_clip': None,
    })
    _require_values('rl', raw.get('rl', {}), {
        'baseline_initial': 0.0, 'baseline_ema_decay': 0.9,
        'advantage_normalization': 'none', 'log_prob_reduction': 'sum',
    })
    _require_values('execution', raw.get('execution', {}), {
        'precision': 'fp32', 'amp': False,
        'student_optimizer_foreach': False, 'student_optimizer_fused': False,
        'gradient_accumulation': 1, 'checkpoint_every_epochs': 1, 'num_workers': 0,
    })
    report = raw.get('report', {})
    _require_values('report', report, {
        'primary_metric': 'balanced_accuracy', 'bootstrap_draws': 10000,
        'bootstrap_seed': 666, 'primary_pvalue_correction': 'holm',
    })
    valid_comparisons = {'adaptive_vs_kd_all', 'rl_vs_kd_all',
                         'adaptive_vs_shuffle', 'rl_vs_shuffle', 'rl_vs_adaptive'}
    family = report.get('primary_pvalue_family')
    if not isinstance(family, list) or not set(family).issubset(valid_comparisons):
        raise ValueError(f'unsupported primary p-value family: {family!r}')
    _require_values('student_config', student_cfg, {
        'batch_size': 16, 'epochs': 100, 'lr': 0.001, 'weight_decay': 0.01,
    })
    _require_values('teacher_config', teacher_cfg, {
        'batch_size': 8, 'epochs': 10, 'lr': 0.001,
        'weight_decay': 1e-6, 'optimizer': 'adam',
    })


def atomic_json(path: str | Path, value) -> None:
    path = require_external_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.tmp-{os.getpid()}')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True,
                               ensure_ascii=False, default=str, allow_nan=True) + '\n')
    os.replace(temp, path)


def atomic_torch(path: str | Path, value) -> None:
    path = require_external_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.tmp-{os.getpid()}')
    torch.save(value, temp)
    os.replace(temp, path)


def atomic_npz(path: str | Path, **arrays) -> None:
    path = require_external_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.stem}.tmp-{os.getpid()}{path.suffix}')
    with temp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temp, path)


def atomic_csv(path: str | Path, rows: list[dict]) -> None:
    path = require_external_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    temp = path.with_name(f'.{path.name}.tmp-{os.getpid()}')
    with temp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def _verify_wideband_source(source_root: Path, selected_session: str):
    manifest_path = source_root / 'manifest.json'
    manifest = json.loads(resolve_local_file(manifest_path).read_text())
    if (manifest.get('dataset') != 'BNCI2014004'
            or manifest.get('source_variant') != 'broadband_0_120hz'
            or manifest.get('source_filter_hz') != [0.0, 120.0]
            or manifest.get('native_fs_hz') != 250
            or manifest.get('shape', [None, None])[1] != 3):
        raise RuntimeError(f'unexpected BNCI2014004 wideband manifest: {manifest_path}')
    if selected_session not in manifest.get('sessions', []):
        raise RuntimeError(f'{selected_session!r} is absent from {manifest_path}')
    source_hashes = {}
    for name in ('X.npy', 'labels.npy', 'meta.csv', 'trials.csv'):
        expected = manifest.get('files', {}).get(name, {}).get('sha256')
        path = source_root / name
        actual = sha256_file(path)
        if not expected or actual != expected:
            raise RuntimeError(f'wideband source file hash mismatch: {path}')
        source_hashes[name] = {'path': str(path), 'sha256': actual,
                               'bytes': Path(resolve_local_file(path)).stat().st_size}
    source_hashes['manifest.json'] = {
        'path': str(manifest_path), 'sha256': sha256_file(manifest_path),
        'bytes': Path(resolve_local_file(manifest_path)).stat().st_size}
    return manifest, source_hashes


def effective_protocol_id(path: str | Path, raw: dict) -> str:
    """Give each tuning YAML content its own artifact namespace."""
    base = str(raw.get('protocol_id', ''))
    if not raw.get('tuning_mode', False):
        return base
    return f'{base}_cfg_{sha256_file(path)[:12]}'


def load_resolved_config(path: str | Path, device: torch.device,
                         seed_override: int | None = None):
    global CONFIG_SHA
    path = Path(path)
    if not path.is_absolute():
        path = canonical.ROOT / path
    raw = yaml.safe_load(resolve_local_file(path).read_text())
    expected = {'dataset': 'BNCI2014004', 'teacher': 'mirepnet',
                'student': 'ifnet', 'epochs': 100}
    for key, value in expected.items():
        if raw.get(key) != value:
            raise ValueError(f'pilot config {key} must be {value!r}, got {raw.get(key)!r}')
    protocol_id = str(raw.get('protocol_id', ''))
    source_variant = str(raw.get('source_variant', 'legacy_flat'))
    tuning_mode = bool(raw.get('tuning_mode', False))
    seed = int(raw.get('seed', 666) if seed_override is None else seed_override)
    if not protocol_id.replace('_', '').isalnum() or seed not in (666, 667, 668):
        raise ValueError(f'unsupported protocol_id/seed: {protocol_id!r}/{seed}')
    warmup_epochs = int(raw.get('warmup_epochs', 10))
    if not 1 <= warmup_epochs < int(raw['epochs']):
        raise ValueError('warmup_epochs must be between 1 and epochs-1')
    if not tuning_mode and warmup_epochs != 10:
        raise ValueError('the frozen pilot requires warmup_epochs=10; use tuning_mode for variants')
    conditions = raw.get('conditions')
    allowed_conditions = {'BASE_CE', 'DELAYED_KD_ALL', 'ADAPTIVE_WEIGHT_KD',
                          'RL_GATE_KD', 'ADAPTIVE_SHUFFLE', 'RL_SHUFFLE'}
    if (not isinstance(conditions, list) or len(set(conditions)) != len(conditions)
            or not set(conditions).issubset(allowed_conditions)
            or 'ADAPTIVE_WEIGHT_KD' not in conditions):
        raise ValueError(f'pilot conditions must be unique known arms including ADAPTIVE_WEIGHT_KD: {conditions!r}')
    raw = dict(raw)
    raw['seed'] = seed
    raw['warmup_epochs'] = warmup_epochs
    configured_seeds = {int(value) for value in raw.get('seeds', [])}
    if not configured_seeds or seed not in configured_seeds:
        raise ValueError(f'seed {seed} is not listed in config seeds {sorted(configured_seeds)}')
    if raw.get('split') != 'target_t_feedback_next_subject_train_remaining_7':
        raise ValueError('the adaptive-weight pilot split is fixed')
    if raw.get('model_selection') != 'final_epoch':
        raise ValueError('the adaptive-weight pilot uses the fixed final epoch')
    if source_variant == 'wide_fre_band':
        expected_tuning_id = protocol_id.startswith('sample_utility_adaptive_weight_tune_v1')
        if ((protocol_id != 'sample_utility_adaptive_weight_wideband_v1'
             and not (tuning_mode and expected_tuning_id))
                or raw.get('selected_session') != '3test'
                or set(conditions) != {'BASE_CE', 'DELAYED_KD_ALL',
                                       'ADAPTIVE_WEIGHT_KD', 'ADAPTIVE_SHUFFLE'}):
            raise ValueError('wideband run must use the adaptive conditions and 3test split')
        if tuning_mode and not expected_tuning_id:
            raise ValueError('tuning_mode requires protocol_id starting sample_utility_adaptive_weight_tune_v1')
        if not tuning_mode and protocol_id != 'sample_utility_adaptive_weight_wideband_v1':
            raise ValueError('non-tuning wideband config requires the frozen protocol_id')
    elif source_variant != 'legacy_flat':
        raise ValueError(f'unsupported sample-utility source variant: {source_variant!r}')
    if tuning_mode and source_variant != 'wide_fre_band':
        raise ValueError('parameter tuning is currently supported only for wide_fre_band')
    if (protocol_id == 'sample_utility_adaptive_rl_loso_pilot_v1'
            and (seed != 666 or conditions != ['BASE_CE', 'DELAYED_KD_ALL',
                    'ADAPTIVE_WEIGHT_KD', 'RL_GATE_KD', 'ADAPTIVE_SHUFFLE', 'RL_SHUFFLE'])):
        raise ValueError('the historical pilot identity is locked to its original seed and six conditions')
    # The repository's canonical source manifest predates its current YAML and
    # fails canonical._load_spec's strict YAML digest check. Keep that historical
    # file untouched; freeze both hashes in this pilot and validate the exact
    # dataset fields and all referenced source-file hashes below.
    spec_path = canonical.SPEC_PATH
    snapshot_path = canonical.SNAPSHOT_PATH
    spec = yaml.safe_load(resolve_local_file(spec_path).read_text())
    snapshot = json.loads(resolve_local_file(snapshot_path).read_text())
    ds = spec['datasets']['BNCI2014004']
    locked = {'source_dataset': 'BNCI2014004', 'selected_session': 'session_3',
              'loader_data_mode': 'session3', 'subjects': 9,
              'selected_trials': 1400, 'native_channels': 3,
              'canonical_fs_hz': 250, 'per_subject_trials':
              [160, 120, 160, 160, 160, 160, 160, 160, 160],
              'classes': {'left_hand': 0, 'right_hand': 1}}
    for key, expected_value in locked.items():
        if ds.get(key) != expected_value:
            raise RuntimeError(f'canonical BNCI2014004 {key} changed: {ds.get(key)!r}')
    student_cfg = small_baselines._config_for('ifnet', 'BNCI2014004', ds)
    teacher_cfg = canonical._config('mirepnet', 'BNCI2014004', 'main', ds, spec)
    _validate_runtime_settings(raw, student_cfg, teacher_cfg, tuning_mode=tuning_mode)
    if source_variant == 'wide_fre_band':
        wide_manifest, source_hashes = _verify_wideband_source(
            BNCI14004_SOURCE_ROOT, str(raw['selected_session']))
        trials_manifest_sha = source_hashes['trials.csv']['sha256']
    else:
        wide_manifest = None
        source_hashes = canonical._verify_source_files('BNCI2014004', spec, snapshot)
        trials_manifest_sha = sha256_file(canonical.TRIALS_PATH)
    pretrained_path = Path(config.weight_path('mirepnet')).resolve()
    pretrained_sha = sha256_file(pretrained_path)
    expected_teacher_sha = snapshot['pretrained_weights']['mirepnet']['sha256']
    if pretrained_sha != expected_teacher_sha:
        raise RuntimeError('MIRepNet pretraining file differs from the frozen source snapshot')
    resolved = dict(raw)
    resolved['base_protocol_id'] = protocol_id
    resolved['config_file_sha256'] = sha256_file(path)
    resolved['protocol_id'] = effective_protocol_id(path, raw)
    resolved['canonical_spec_sha256'] = sha256_file(spec_path)
    resolved['canonical_manifest_recorded_spec_sha256'] = snapshot['spec_sha256']
    resolved['canonical_manifest_spec_hash_matches'] = (
        resolved['canonical_spec_sha256'] == snapshot['spec_sha256'])
    resolved['canonical_source_snapshot_sha256'] = sha256_file(snapshot_path)
    resolved['trial_manifest_sha256'] = trials_manifest_sha
    resolved['source_hashes'] = source_hashes
    resolved['source_variant'] = source_variant
    if wide_manifest is not None:
        resolved['source_root'] = str(BNCI14004_SOURCE_ROOT)
        resolved['source_manifest_sha256'] = source_hashes['manifest.json']['sha256']
        resolved['source_filter_hz'] = wide_manifest['source_filter_hz']
    resolved['pretrained_checkpoint'] = {'path': str(pretrained_path), 'sha256': pretrained_sha}
    resolved['student_config'] = student_cfg
    resolved['teacher_config'] = teacher_cfg
    resolved['optimizer_defaults'] = {
        'student': {'betas': (0.9, 0.999), 'eps': 1e-8,
                    'amsgrad': False, 'foreach': False, 'fused': False},
        'controller': {'betas': (0.9, 0.999), 'eps': 1e-8, 'amsgrad': False},
    }
    resolved['torch'] = str(torch.__version__)
    CONFIG_SHA = hash_json(resolved)
    resolved['resolved_config_sha256'] = CONFIG_SHA
    resolved['runtime_device'] = str(device)
    return resolved, spec, snapshot


def load_data(spec, snapshot, verified_source_hashes=None):
    if SOURCE_VARIANT == 'wide_fre_band':
        source_root = BNCI14004_SOURCE_ROOT
        meta = pd.read_csv(resolve_local_file(source_root / 'meta.csv'),
                           dtype={'session': str, 'run': str})
        trials = pd.read_csv(resolve_local_file(source_root / 'trials.csv'),
                             dtype={'session': str, 'run': str})
        raw_x = np.load(resolve_local_file(source_root / 'X.npy'), mmap_mode='r')
        raw_labels = np.load(resolve_local_file(source_root / 'labels.npy'),
                              allow_pickle=True).astype(str)
        selected_session = SELECTED_SESSION
        selected = trials[trials['session'].astype(str) == selected_session].copy()
        selected.sort_values(['source_row'], kind='stable', inplace=True)
        source_rows = selected['source_row'].to_numpy(dtype=np.int64)
        subjects = selected['subject'].to_numpy(dtype=np.int64) - 1
        labels = selected['label_id'].to_numpy(dtype=np.int64)
        legacy_rows = selected['legacy_raw_row'].to_numpy(dtype=np.int64)
        class_names = selected['class_name'].astype(str).to_numpy()
        if (not np.array_equal(raw_labels[source_rows], class_names)
                or not np.array_equal(meta.iloc[source_rows]['label_id'].to_numpy(dtype=np.int64), labels)
                or not np.array_equal(meta.iloc[source_rows]['subject'].to_numpy(dtype=np.int64) - 1,
                                      subjects)):
            raise RuntimeError('wideband BNCI2014004 metadata does not align with source trial rows')
        x = np.asarray(raw_x[source_rows, :, :1000], dtype=np.float32)
        y = labels
        uids = np.column_stack((subjects, legacy_rows)).astype(np.int64)
        local_uids = np.column_stack((subjects, source_rows)).astype(np.int64)
        records = selected.to_dict(orient='records')
        source_hashes = (verified_source_hashes if verified_source_hashes is not None
                         else _verify_wideband_source(source_root, selected_session)[1])
    else:
        source_hashes = (canonical._verify_source_files('BNCI2014004', spec, snapshot)
                         if verified_source_hashes is None else verified_source_hashes)
        x, y, subjects, uids, local_uids, records, meta, raw_labels = canonical._load_trials(
            'BNCI2014004', spec)
    expected = spec['datasets']['BNCI2014004']['per_subject_trials']
    counts = [int(np.sum(subjects == sid)) for sid in range(9)]
    if counts != list(expected) or len(y) != 1400 or x.shape != (1400, 3, 1000):
        raise RuntimeError(f'canonical BNCI2014004 data changed: shape={x.shape}, counts={counts}')
    if not np.isfinite(x).all() or not np.isin(y, [0, 1]).all():
        raise RuntimeError('EEG source contains non-finite values or unsupported labels')
    return x, y, subjects, uids, local_uids, records, meta, raw_labels, source_hashes


def split_fold(x, y, subjects, uids, local_uids, records, fold: int):
    if not 0 <= int(fold) < 9:
        raise ValueError(f'fold must be in [0,8], got {fold}')
    feedback, masks = fold_masks(subjects, fold)
    uidsets = {name: {tuple(row) for row in np.asarray(uids[mask]).tolist()}
               for name, mask in masks.items()}
    if any(uidsets[a] & uidsets[b] for a, b in (('train', 'feedback'),
                                                  ('train', 'test'),
                                                  ('feedback', 'test'))):
        raise RuntimeError('train, feedback, and test UIDs overlap')
    if set.union(*uidsets.values()) != {tuple(row) for row in uids.tolist()}:
        raise RuntimeError('split UIDs do not cover the selected dataset')
    result = {}
    for name, mask in masks.items():
        result[name] = {'x': x[mask], 'y': y[mask], 'uids': uids[mask],
                        'local_uids': local_uids[mask],
                        'subjects': subjects[mask],
                        'records': [records[i] for i in np.flatnonzero(mask)]}
    if len(result['train']['y']) not in (1080, 1120):
        raise RuntimeError(f'unexpected D_train size for fold {fold}: {len(result["train"]["y"])}')
    return feedback, result


def fold_paths(fold: int, feedback: int, split_sha: str):
    name = (f'target_{fold + 1:02d}_feedback_{feedback + 1:02d}_'
            f'seed_{RUN_SEED}_{split_sha[:16]}')
    cache = CACHE_ROOT / name
    weights = WEIGHT_ROOT / name
    results = RESULT_ROOT / 'folds' / name
    for path in (cache, weights, results):
        require_external_output(path)
    return {'key': name, 'cache': cache, 'weights': weights, 'results': results}


def split_manifest(fold: int, feedback: int, split, source_hashes, resolved):
    payload = {
        'protocol_id': PROTOCOL_ID, 'dataset': 'BNCI2014004', 'seed': RUN_SEED,
        'target_subject_index_zero_based': int(fold), 'target_subject_id': int(fold) + 1,
        'feedback_subject_index_zero_based': int(feedback), 'feedback_subject_id': int(feedback) + 1,
        'train_subject_ids': sorted(np.unique(split['train']['subjects']).astype(int).tolist()),
        'selected_session': resolved.get('selected_session', 'session_3'),
        'canonical_window_samples': 1000,
        'class_mapping': {'left_hand': 0, 'right_hand': 1},
        'source_hashes': source_hashes,
        'trial_manifest_sha256': resolved['trial_manifest_sha256'],
        'preprocessing': {'teacher': 'bandpass_8_30Hz_then_per_source_subject_EA_then_IDW45',
                          'student': 'IFNet_filterbank_4_16Hz_16_40Hz'},
        'split_counts': {name: int(len(row['y'])) for name, row in split.items()},
        'split_uid_sha256': {name: hash_uids(row['uids']) for name, row in split.items()},
        'split_uids': {name: np.asarray(row['uids'], dtype=np.int64).tolist()
                       for name, row in split.items()},
        'split_labels': {name: np.asarray(row['y'], dtype=np.int64).tolist()
                         for name, row in split.items()},
        'resolved_config_sha256': resolved['resolved_config_sha256'],
    }
    if resolved.get('source_variant') == 'wide_fre_band':
        payload['source_variant'] = 'wide_fre_band'
        payload['source_filter_hz'] = resolved['source_filter_hz']
    payload['split_sha256'] = hash_json({k: v for k, v in payload.items()
                                         if k != 'split_sha256'})
    return payload


def epoch_schedule(n: int, batch_size: int, epochs: int, seed: int):
    generator = np.random.default_rng(int(seed))
    schedule = []
    for _ in range(epochs):
        order = generator.permutation(n).astype(np.int64)
        schedule.append([order[start:start + batch_size]
                         for start in range(0, n, batch_size)])
    return schedule


def feedback_schedule(n: int, batch_size: int, steps: int, seed: int):
    """Cycle complete feedback-set permutations, retaining each tail batch."""
    generator = np.random.default_rng(int(seed))
    result = []
    while len(result) < steps:
        order = generator.permutation(n).astype(np.int64)
        result.extend(order[start:start + batch_size]
                      for start in range(0, n, batch_size))
    return result[:steps]


def save_schedule(path: Path, schedule):
    flat, offsets = [], [0]
    for epoch in schedule:
        for batch in epoch:
            flat.extend(np.asarray(batch, dtype=np.int64).tolist())
            offsets.append(len(flat))
    atomic_npz(path, indices=np.asarray(flat, dtype=np.int64), offsets=np.asarray(offsets, dtype=np.int64))


def seed_all(seed: int, device: torch.device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_teacher(split, resolved, spec, device):
    cfg = dict(resolved['teacher_config'])
    adapter = get_adapter('mirepnet', device=device, **cfg)
    x_prepared = canonical._prepare_mirepnet(split['train']['x'],
                                             split['train']['subjects'], adapter)
    x_tensor = adapter.preprocess(x_prepared)
    y_tensor = torch.as_tensor(split['train']['y'], dtype=torch.long)
    teacher_seed = int(resolved['seed'])
    torch_gen = torch.Generator().manual_seed(teacher_seed)
    loader = DataLoader(TensorDataset(x_tensor, y_tensor),
                        batch_size=int(cfg['batch_size']),
                        shuffle=True, generator=torch_gen, num_workers=0,
                        drop_last=False)
    model = adapter.build(int(resolved.get('num_classes', 2)))
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg['lr']),
                                 weight_decay=float(cfg['weight_decay']))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(cfg['epochs']))
    history, start = [], time.monotonic()
    for epoch in range(int(cfg['epochs'])):
        model.train()
        losses, seen = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = adapter.forward(model, xb)[1]
            loss = torch.nn.functional.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()
            losses += float(loss.detach()) * len(yb)
            seen += len(yb)
        scheduler.step()
        history.append({'epoch': epoch + 1, 'loss': losses / seen,
                        'lr_next': optimizer.param_groups[0]['lr']})
    model.eval()
    features, logits = [], []
    with torch.no_grad():
        for start_idx in range(0, len(x_tensor), 16):
            feat, lg = adapter.forward(model, x_tensor[start_idx:start_idx + 16].to(device))
            features.append(feat.cpu().numpy())
            logits.append(lg.cpu().numpy())
    cache = {'feats': np.concatenate(features).astype(np.float32),
             'logits': np.concatenate(logits).astype(np.float32),
             'y': np.asarray(split['train']['y'], dtype=np.int64),
             'uids': np.asarray(split['train']['uids'], dtype=np.int64)}
    if cache['feats'].shape[0] != len(cache['uids']) or not np.isfinite(cache['logits']).all():
        raise RuntimeError('Teacher train cache has invalid shape or values')
    provenance = {
        'model': 'mirepnet', 'seed': teacher_seed, 'epochs': int(cfg['epochs']), 'config': cfg,
        'initial_checkpoint_sha256': resolved['pretrained_checkpoint']['sha256'],
        'train_uid_sha256': hash_uids(cache['uids']),
        'train_subject_ids': sorted(np.unique(split['train']['subjects']).astype(int).tolist()),
        'feedback_subject_id': int(np.unique(split['feedback']['subjects'])[0]) + 1,
        'target_subject_id': int(np.unique(split['test']['subjects'])[0]) + 1,
        'training_history': history, 'elapsed_seconds': time.monotonic() - start,
        'feature_dim': int(cache['feats'].shape[1]), 'logit_dim': int(cache['logits'].shape[1]),
    }
    return model, cache, provenance


def save_teacher(path: Path, model, cache, provenance):
    atomic_torch(path / 'teacher_final.pt', {
        'model': model.state_dict(), 'provenance': provenance,
    })
    atomic_npz(path / 'teacher_train.npz', **cache)
    atomic_json(path / 'teacher_provenance.json', provenance)


def validate_teacher(path: Path, train_uids, train_labels=None, *, num_classes=2):
    ckpt = path / 'teacher_final.pt'
    cache_path = path / 'teacher_train.npz'
    provenance_path = path / 'teacher_provenance.json'
    if not all(item.is_file() for item in (ckpt, cache_path, provenance_path)):
        return None
    provenance = json.loads(provenance_path.read_text())
    if provenance.get('train_uid_sha256') != hash_uids(train_uids):
        raise RuntimeError(f'Teacher cache belongs to another source split: {path}')
    with np.load(cache_path, allow_pickle=False) as data:
        cached = {key: np.asarray(data[key]) for key in data.files}
    if not np.array_equal(cached['uids'], train_uids):
        raise RuntimeError(f'Teacher cache UID order mismatch: {path}')
    if train_labels is not None and not np.array_equal(cached['y'], train_labels):
        raise RuntimeError(f'Teacher cache labels do not match its train UIDs: {path}')
    if (cached['feats'].shape[0] != len(train_uids)
            or cached['logits'].shape != (len(train_uids), int(num_classes))):
        raise RuntimeError(f'Teacher cache shape does not match D_train: {path}')
    if not np.isfinite(cached['feats']).all() or not np.isfinite(cached['logits']).all():
        raise RuntimeError(f'Teacher cache contains NaN/Inf: {path}')
    return cached, provenance, torch.load(resolve_local_file(ckpt), map_location='cpu')
