"""Fixed-teacher AdaBoost-style LOSO ensemble for BNCI2014004."""
from __future__ import annotations

import argparse
import copy
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import subprocess
import time
from datetime import datetime, timezone

for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
              'BIGSMALLCOLLAB_CPU_THREADS', 'TORCH_NUM_THREADS'):
    os.environ[_name] = '1'

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score
import yaml

from experiments.distill import run_sample_utility_adaptive_rl_loso as baseline_runner
from experiments.distill import sample_utility_protocol as protocol
from experiments.finetune import run_loso_five_datasets as canonical
from experiments.finetune import run_loso_small_baselines as small_baselines
from experiments.storage import (DATA_CACHE_ROOT, PROJECT_ROOT, REPORTS_ROOT,
                                 WEIGHTS_ROOT, require_external_output,
                                 require_report_output, resolve_local_file)
from models import get_adapter


CONFIG_PATH = ROOT / 'configs/experiments/loso/adaboost_mirepnet_ifnet.yaml'
METHOD = 'adaboost_mirepnet_ifnet_loso_seed666_v1'
SOURCE_PROTOCOL = 'sample_utility_adaptive_weight_wideband_v1'
LEGACY_EVAL_ONLY_RUN_ID = 'adaboost_bnci2014004_seed666_v1'
LEGACY_EVAL_ONLY_RUNNER_SHA256 = 'fa6f175b60272be6bf97593a8663f9926eee7f39f9b8d1c9f734bf3d91903ecb'
SECONDARY_EVAL_ONLY_RUNNER_SHA256 = 'f8ff6b612deef2e2a5840c18d720bc4bbf2d14891de9d57736ea820a1db394c9'
EVAL_ONLY_MIGRATABLE_RUNNER_HASHES = {
    LEGACY_EVAL_ONLY_RUNNER_SHA256, SECONDARY_EVAL_ONLY_RUNNER_SHA256,
    # Exact source identity used to produce the complete B1/B2 artifacts in
    # this run. Later changes only repaired control lookup and completed-result
    # reuse; learner optimization, inputs and schedule are unchanged.
    '5e364b138babcc0d98db948781ee970708526d7c304ddeefbe5aad18259833a8',
    # Evaluator version that successfully reused all learners and reached
    # final evaluation; its only remaining issue was report storage for NPZ.
    '19e47e31d6f3b8e26b21a54cfd40b353c9e979c7e170b91a8c73e532f439b58e',
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(resolve_local_file(path)).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def hash_json(value) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


def hash_uids(uids) -> str:
    values = np.ascontiguousarray(np.asarray(uids, dtype=np.int64))
    return hashlib.sha256(str(values.shape).encode() + values.tobytes()).hexdigest()


def atomic_json(path: Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True,
                               ensure_ascii=False, default=str, allow_nan=True) + '\n')
    os.replace(temp, path)


def atomic_torch(path: Path, payload) -> None:
    path = require_external_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    torch.save(payload, temp)
    os.replace(temp, path)


def atomic_csv(path: Path, rows: list[dict]) -> None:
    path = require_report_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        for name in row:
            if name not in fields:
                fields.append(name)
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temp.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def set_threads() -> None:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        if torch.get_num_interop_threads() != 1:
            raise


def seed_all(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def metrics(y, pred) -> dict:
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    return {'accuracy': float(accuracy_score(y, pred)),
            'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
            'kappa': float(cohen_kappa_score(y, pred))}


def normalize_weights(weights) -> np.ndarray:
    values = np.asarray(weights, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError('sample weights must be a non-empty finite vector')
    if np.any(values < 0) or not float(values.sum()) > 0:
        raise ValueError('sample weights must be non-negative with positive sum')
    values = values / np.sum(values, dtype=np.float64)
    return values


def weighted_error(weights, y, pred) -> float:
    weights = normalize_weights(weights)
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    if y.shape != pred.shape or y.shape != weights.shape:
        raise ValueError('weights, labels, and predictions must have identical shape')
    return float(np.sum(weights[y != pred], dtype=np.float64))


def boost_alpha(error: float) -> float | None:
    error = float(error)
    if not math.isfinite(error) or error < 0.0 or error > 1.0:
        raise ValueError(f'invalid AdaBoost error: {error}')
    if error == 0.0 or error >= 0.5:
        return None
    return 0.5 * math.log1p(-error) - 0.5 * math.log(error)


def update_weights(weights, y, pred, alpha: float) -> np.ndarray:
    weights = normalize_weights(weights)
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    if y.shape != pred.shape or y.shape != weights.shape:
        raise ValueError('weights, labels, and predictions must have identical shape')
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError('alpha must be finite and positive')
    signed_y = np.where(y == 1, 1.0, -1.0)
    signed_pred = np.where(pred == 1, 1.0, -1.0)
    log_w = np.log(weights) - float(alpha) * signed_y * signed_pred
    log_w -= np.max(log_w)
    return normalize_weights(np.exp(log_w))


def weighted_ce_batch(logits, labels, sample_weights, total_sample_count: int):
    """Unbiased uniformly sampled minibatch estimate of sum_i w_i CE_i."""
    if logits.ndim != 2 or labels.ndim != 1 or len(logits) != len(labels):
        raise ValueError('logits must be BxC and labels must be length B')
    if sample_weights.ndim != 1 or len(sample_weights) != len(labels):
        raise ValueError('batch sample weights must match the actual batch size')
    if total_sample_count < len(labels) or total_sample_count <= 0:
        raise ValueError('total sample count must be at least the batch size')
    per_example = F.cross_entropy(logits, labels, reduction='none')
    return (per_example * (int(total_sample_count) * sample_weights).to(per_example.dtype)).mean()


def weight_diagnostics(weights, uids, subjects, labels) -> dict:
    weights = normalize_weights(weights)
    uids = np.asarray(uids, dtype=np.int64)
    subjects = np.asarray(subjects, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    order = np.argsort(weights)[::-1][:20]
    summary = {
        'ess': float(1.0 / np.sum(weights * weights, dtype=np.float64)),
        'ess_fraction': float(1.0 / (len(weights) * np.sum(weights * weights,
                                                          dtype=np.float64))),
        'weight_max': float(np.max(weights)),
        'weight_max_fraction': float(np.max(weights)),
        'weight_q00': float(np.quantile(weights, 0.0)),
        'weight_q25': float(np.quantile(weights, 0.25)),
        'weight_q50': float(np.quantile(weights, 0.50)),
        'weight_q75': float(np.quantile(weights, 0.75)),
        'weight_q95': float(np.quantile(weights, 0.95)),
        'weight_q99': float(np.quantile(weights, 0.99)),
        'weight_q100': float(np.quantile(weights, 1.0)),
        'top20': [{'uid': uids[i].tolist(), 'weight': float(weights[i]),
                   'subject_id': int(subjects[i]) + 1, 'label': int(labels[i])}
                  for i in order],
    }
    summary['weight_by_subject_class'] = {
        f'S{int(s)+1:02d}_class{int(c)}': float(weights[(subjects == s) & (labels == c)].sum())
        for s in np.unique(subjects) for c in np.unique(labels)
        if np.any((subjects == s) & (labels == c))
    }
    return summary


def hard_vote(alpha_values, predictions, teacher_prediction) -> np.ndarray:
    if len(alpha_values) != len(predictions) or not predictions:
        raise ValueError('one positive alpha is required per prediction vector')
    pred_arrays = [np.asarray(p, dtype=np.int64) for p in predictions]
    if any(p.shape != pred_arrays[0].shape for p in pred_arrays):
        raise ValueError('ensemble prediction shapes differ')
    margin = np.zeros(pred_arrays[0].shape, dtype=np.float64)
    for alpha, pred in zip(alpha_values, pred_arrays):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError('accepted learner alpha values must be finite and positive')
        margin += float(alpha) * np.where(pred == 1, 1.0, -1.0)
    result = np.where(margin > 0, 1, np.where(margin < 0, 0,
                                               np.asarray(teacher_prediction, dtype=np.int64)))
    return result.astype(np.int64)


def hard_vote_ensemble(predictions) -> np.ndarray:
    if not predictions:
        raise ValueError('at least one model is required')
    stack = np.stack([np.asarray(x, dtype=np.int64) for x in predictions], axis=0)
    return (stack.sum(axis=0) > len(predictions) / 2).astype(np.int64)


def _sha256_json_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_config(path: Path) -> tuple[dict, str]:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text())
    expected = {
        'protocol_id': METHOD, 'dataset': 'BNCI2014004', 'session': 'session_3',
        'source_variant': 'wide_fre_band', 'experiment_seed': 666,
        'teacher': {'name': 'mirepnet', 'seed': 666, 'reuse_seven_source_checkpoint': True},
        'students': {'name': 'ifnet', 'learner_seeds': [666, 667], 'rounds': ['B1', 'B2'],
                     'epochs': 100, 'batch_size': 16, 'optimizer': 'adamw',
                     'lr': 0.001, 'weight_decay': 0.01,
                     'betas': [0.9, 0.999], 'eps': 1.0e-8,
                     'amsgrad': False, 'foreach': False, 'fused': False,
                     'scheduler': 'cosine_per_epoch', 'eta_min': 0.0,
                     'warmup_epochs': 0, 'precision': 'fp32', 'amp': False,
                     'gradient_accumulation': 1, 'num_workers': 0},
    }
    for key, value in expected.items():
        if key == 'students':
            actual = raw.get(key, {})
            for subkey, subvalue in value.items():
                if actual.get(subkey) != subvalue:
                    raise ValueError(f'config students.{subkey} must be {subvalue!r}; '
                                     f'got {actual.get(subkey)!r}')
        elif key == 'teacher':
            actual = raw.get(key, {})
            for subkey, subvalue in value.items():
                if actual.get(subkey) != subvalue:
                    raise ValueError(f'config teacher.{subkey} must be {subvalue!r}; '
                                     f'got {actual.get(subkey)!r}')
        elif raw.get(key) != value:
            raise ValueError(f'config {key} must be {value!r}; got {raw.get(key)!r}')
    return raw, _sha256_json_file(path)


def _load_source(raw: dict):
    protocol.configure_run_identity(SOURCE_PROTOCOL, 666)
    spec = yaml.safe_load(resolve_local_file(canonical.SPEC_PATH).read_text())
    snapshot = json.loads(resolve_local_file(canonical.SNAPSHOT_PATH).read_text())
    source_hashes = protocol._verify_wideband_source(protocol.BNCI14004_SOURCE_ROOT, '3test')[1]
    source = protocol.load_data(spec, snapshot, source_hashes)
    return spec, snapshot, source, source_hashes


def _resolved_run_config(raw: dict) -> dict:
    spec = yaml.safe_load(resolve_local_file(canonical.SPEC_PATH).read_text())
    snapshot = json.loads(resolve_local_file(canonical.SNAPSHOT_PATH).read_text())
    student_cfg = small_baselines._config_for(
        'ifnet', 'BNCI2014004', spec['datasets']['BNCI2014004'])
    _validate_student_config(raw, student_cfg)
    return {
        'dataset_spec': spec['datasets']['BNCI2014004'],
        'source_snapshot_sha256': snapshot.get('spec_sha256'),
        'student_model_config': student_cfg,
        'optimizer': {'name': 'AdamW', 'lr': float(raw['students']['lr']),
                      'weight_decay': float(raw['students']['weight_decay']),
                      'betas': raw['students']['betas'], 'eps': float(raw['students']['eps']),
                      'amsgrad': raw['students']['amsgrad'],
                      'foreach': raw['students']['foreach'],
                      'fused': raw['students']['fused']},
        'scheduler': {'name': 'CosineAnnealingLR',
                      'T_max': int(raw['students']['epochs']),
                      'eta_min': float(raw['students']['eta_min']),
                      'step': 'epoch_end'},
        'runtime': {'precision': raw['students']['precision'],
                    'amp': raw['students']['amp'],
                    'gradient_accumulation': raw['students']['gradient_accumulation'],
                    'num_workers': raw['students']['num_workers'],
                    'cpu_threads': raw['execution']['cpu_threads']},
    }


def _validate_student_config(raw_config: dict, student_cfg: dict) -> None:
    expected = raw_config['students']
    checks = {
        'epochs': int(expected['epochs']),
        'batch_size': int(expected['batch_size']),
        'lr': float(expected['lr']),
        'weight_decay': float(expected['weight_decay']),
        'optimizer': str(expected['optimizer']).lower(),
        'lr_schedule': 'epoch_cosine',
        'schedule_update': 'epoch_end',
        'use_filter_bank': True,
        'skip_preprocess': False,
        'samples': 1000,
        'sample_rate': 250,
    }
    for key, value in checks.items():
        actual = student_cfg.get(key)
        if key in ('lr', 'weight_decay') and actual is not None:
            actual = float(actual)
        elif key == 'optimizer' and actual is not None:
            actual = str(actual).lower()
        elif key in ('epochs', 'batch_size', 'samples', 'sample_rate') and actual is not None:
            actual = int(actual)
        if actual != value:
            raise RuntimeError(f'resolved IFNet config {key}={actual!r}, expected {value!r}')
    filters = student_cfg.get('filter_bank_hz')
    if filters != [[4.0, 16.0], [16.0, 40.0]]:
        raise RuntimeError(f'IFNet filter bank differs from the frozen 4-16/16-40 Hz bands: {filters!r}')


def _match_historical_fold(fold: int, feedback: int, split: dict,
                           source_hashes: dict) -> tuple[str, Path, Path, Path]:
    cache_base = (DATA_CACHE_ROOT / 'sample_utility_adaptive_weight_wideband_v1'
                  / 'BNCI2014004' / 'seed_666')
    pattern = f'target_{fold+1:02d}_feedback_{feedback+1:02d}_seed_666_*'
    matches = [p for p in cache_base.glob(pattern) if (p / 'split_manifest.json').is_file()]
    if len(matches) != 1:
        raise FileNotFoundError(f'expected exactly one compatible split manifest for {pattern}, '
                                f'found {len(matches)}')
    input_dir = matches[0]
    manifest_path = input_dir / 'split_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    expected_ids = {'target_subject_id': fold + 1,
                    'feedback_subject_id': feedback + 1,
                    'protocol_id': SOURCE_PROTOCOL,
                    'source_variant': 'wide_fre_band'}
    for key, value in expected_ids.items():
        if manifest.get(key) != value:
            raise RuntimeError(f'historical split {key} mismatch for {input_dir}')
    if manifest.get('source_hashes') != source_hashes:
        raise RuntimeError(f'historical split source hash mismatch: {manifest_path}')
    for part in ('train', 'feedback'):
        if not np.array_equal(np.asarray(manifest['split_uids'][part], dtype=np.int64),
                              np.asarray(split[part]['uids'], dtype=np.int64)):
            raise RuntimeError(f'historical {part} UID order differs for {input_dir}')
        if not np.array_equal(np.asarray(manifest['split_labels'][part], dtype=np.int64),
                              np.asarray(split[part]['y'], dtype=np.int64)):
            raise RuntimeError(f'historical {part} labels differ for {input_dir}')
        if manifest['split_uid_sha256'][part] != hash_uids(split[part]['uids']):
            raise RuntimeError(f'historical {part} UID hash mismatch for {input_dir}')

    teacher_base = (WEIGHTS_ROOT / SOURCE_PROTOCOL / 'seed_666')
    teacher_dir = teacher_base / input_dir.name
    teacher = protocol.validate_teacher(teacher_dir, split['train']['uids'],
                                        split['train']['y'])
    if teacher is None:
        raise FileNotFoundError(f'missing frozen seven-source Teacher: {teacher_dir}')
    provenance = teacher[1]
    teacher_expected = {'seed': 666, 'target_subject_id': fold + 1,
                        'feedback_subject_id': feedback + 1,
                        'train_uid_sha256': hash_uids(split['train']['uids'])}
    for key, value in teacher_expected.items():
        if provenance.get(key) != value:
            raise RuntimeError(f'Teacher provenance {key} mismatch for {teacher_dir}')
    if len(provenance.get('train_subject_ids', [])) != 7:
        raise RuntimeError(f'Teacher did not train on exactly seven source subjects: {teacher_dir}')

    result_base = (REPORTS_ROOT.parent.parent / 'distill'
                   / SOURCE_PROTOCOL / 'seed_666' / 'folds' / input_dir.name)
    # RESULTS_ROOT is the external training-result root. The literal path is
    # resolved through experiments.storage to retain historical path aliases.
    result_base = protocol.RESULT_ROOT / 'folds' / input_dir.name
    return input_dir.name, input_dir, teacher_dir, result_base


def _ce_fold_dir(seed: int, fold: int, feedback: int) -> Path:
    base = protocol.RESULT_ROOT.parent / f'seed_{int(seed)}' / 'folds'
    pattern = f'target_{fold+1:02d}_feedback_{feedback+1:02d}_seed_{int(seed)}_*'
    matches = [p / 'BASE_CE' for p in base.glob(pattern)
               if (p / 'BASE_CE' / 'manifest.json').is_file()]
    if len(matches) != 1:
        raise FileNotFoundError(f'expected one CE seed={seed} fold={fold+1:02d} '
                                f'feedback={feedback+1:02d}; found {len(matches)} under {base}')
    return matches[0]


def _load_artifact_inputs(raw_source, split, student_adapter, teacher_cfg):
    """Read shared canonical model inputs and align all arrays by stable UID."""
    base = Path(raw_source['reuse']['input_cache_root'])
    raw_by_model = {}
    uid_keys = [tuple(map(int, uid)) for uid in np.asarray(split['train']['uids']).tolist()]
    all_uids = {part: np.asarray(split[part]['uids'], dtype=np.int64)
                for part in ('train', 'feedback', 'test')}
    parts = tuple(raw_source.get('parts', ('train', 'feedback')))

    def read_model(name, expected_preprocessing):
        folder = base / name
        manifest_path = folder / 'manifest.json'
        if not manifest_path.is_file():
            raise FileNotFoundError(f'missing shared model-input manifest: {manifest_path}')
        manifest = json.loads(manifest_path.read_text())
        if (manifest.get('dataset') != 'BNCI2014004'
                or manifest.get('model') != name
                or manifest.get('source_variant') != 'broadband_0_120hz'
                or manifest.get('selected_session') != 'session_3'
                or manifest.get('canonical_window_samples') != 1000):
            raise RuntimeError(f'incompatible shared {name} input manifest: {manifest_path}')
        if not any(expected_preprocessing in str(x)
                   for x in manifest.get('preprocessing', [])):
            raise RuntimeError(f'{name} preprocessing differs: {manifest_path}')
        for filename, record in manifest.get('files', {}).items():
            path = folder / filename
            if not path.is_file() or sha256_file(path) != record.get('sha256'):
                raise RuntimeError(f'{name} input cache hash mismatch: {path}')
        if manifest.get('source_X_sha256') != raw_source['source_hashes']['X.npy']['sha256']:
            raise RuntimeError(f'{name} cache was made from another BNCI2014004 source')
        trials = pd.read_csv(resolve_local_file(folder / 'trials.csv'))
        required = {'subject_zero_based', 'legacy_raw_row', 'label_id'}
        if not required.issubset(trials.columns):
            raise RuntimeError(f'{name} trial cache lacks stable UIDs: {folder / "trials.csv"}')
        keys = list(zip(trials['subject_zero_based'].astype(int),
                         trials['legacy_raw_row'].astype(int)))
        if len(set(keys)) != len(keys):
            raise RuntimeError(f'{name} model-input cache has duplicate UIDs')
        lookup = {key: i for i, key in enumerate(keys)}
        arrays = {part: np.asarray([lookup[tuple(map(int, uid))]
                                    for uid in all_uids[part]], dtype=np.int64)
                  for part in parts}
        labels = np.load(resolve_local_file(folder / 'y.npy'), mmap_mode='r')
        subjects = np.load(resolve_local_file(folder / 'subjects.npy'), mmap_mode='r')
        for part, rows in arrays.items():
            if not np.array_equal(np.asarray(labels[rows], dtype=np.int64),
                                  np.asarray(split[part]['y'], dtype=np.int64)):
                raise RuntimeError(f'{name} cached labels differ by UID for {part}')
            if not np.array_equal(np.asarray(subjects[rows], dtype=np.int64),
                                  np.asarray(split[part]['subjects'], dtype=np.int64)):
                raise RuntimeError(f'{name} cached subject ids differ by UID for {part}')
        x = np.load(resolve_local_file(folder / 'X.npy'), mmap_mode='r')
        if len(x) != len(keys):
            raise RuntimeError(f'{name} model inputs and UID counts differ')
        return x, arrays, manifest

    student_x, student_rows, student_manifest = read_model('ifnet', 'IFNet_internal_filterbank')
    student_parts = {}
    for part in parts:
        rows = student_rows[part]
        raw = torch.as_tensor(np.asarray(student_x[rows], dtype=np.float32))
        student_parts[part] = student_adapter.preprocess(raw).detach().cpu().numpy().astype(np.float32)

    teacher_x, teacher_rows, teacher_manifest = read_model('mirepnet', 'euclidean_alignment_per_subject')
    teacher_parts = {part: np.asarray(teacher_x[teacher_rows[part]], dtype=np.float32)
                     for part in parts}
    if any(teacher_parts[p].shape[1:] != (45, 1000) for p in parts):
        raise RuntimeError('MIRepNet shared inputs must have shape (N,45,1000)')
    return student_parts, teacher_parts, {
        'ifnet_model_input_manifest': str(base / 'ifnet' / 'manifest.json'),
        'ifnet_model_input_manifest_sha256': sha256_file(base / 'ifnet' / 'manifest.json'),
        'mirepnet_model_input_manifest': str(base / 'mirepnet' / 'manifest.json'),
        'mirepnet_model_input_manifest_sha256': sha256_file(base / 'mirepnet' / 'manifest.json'),
        'mirepnet_ea_regime': teacher_manifest.get('ea_regime'),
        'mirepnet_preprocessing': teacher_manifest.get('preprocessing'),
        'ifnet_preprocessing': student_manifest.get('preprocessing'),
    }


def _predict(adapter, model, inputs, device, batch_size=64):
    was_training = model.training
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device) if device.type == 'cuda' else None
    model.eval()
    outputs = []
    try:
        with torch.inference_mode():
            for start in range(0, len(inputs), batch_size):
                xb = torch.as_tensor(np.asarray(inputs[start:start + batch_size],
                                                dtype=np.float32), device=device)
                result = adapter.forward(model, xb)
                logits = result[-1] if isinstance(result, (tuple, list)) else result
                outputs.append(logits.detach().float().cpu().numpy())
        if not outputs:
            raise ValueError('cannot predict an empty input set')
    finally:
        if was_training:
            model.train()
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, device)
    return np.concatenate(outputs, axis=0)


def _predict_preserving_model(adapter, model, inputs, device, batch_size=64):
    """Protect live parameters and BN buffers from forward-time eval mutations."""
    state_before = {name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()}
    hash_before = baseline_runner.state_hash(state_before)
    try:
        return _predict(adapter, model, inputs, device, batch_size=batch_size)
    finally:
        if baseline_runner.state_hash(model.state_dict()) != hash_before:
            model.load_state_dict(state_before, strict=True)
        if baseline_runner.state_hash(model.state_dict()) != hash_before:
            raise RuntimeError('failed to restore model state after diagnostic inference')


def _model_inputs_and_teacher(raw, spec, snapshot, source, source_hashes,
                              fold: int, feedback: int, split: dict,
                              teacher_dir: Path, base_result: Path,
                              device: torch.device):
    ds = spec['datasets']['BNCI2014004']
    student_cfg = small_baselines._config_for('ifnet', 'BNCI2014004', ds)
    if (int(student_cfg['epochs']) != 100 or int(student_cfg['batch_size']) != 16
            or float(student_cfg['lr']) != 0.001
            or float(student_cfg['weight_decay']) != 0.01):
        raise RuntimeError('current IFNet config no longer matches the saved CE recipe')
    teacher_cache_bundle = protocol.validate_teacher(
        teacher_dir, split['train']['uids'], split['train']['y'])
    if teacher_cache_bundle is None:
        raise FileNotFoundError(f'missing seven-source Teacher cache: {teacher_dir}')
    cached_teacher, teacher_provenance, teacher_payload = teacher_cache_bundle
    teacher_cfg = dict(teacher_provenance['config'])
    if teacher_provenance.get('model') != 'mirepnet':
        raise RuntimeError('Teacher checkpoint provenance does not identify MIRepNet')
    if float(teacher_cfg['lr']) != 0.001 or int(teacher_cfg['epochs']) != 10:
        raise RuntimeError('stored Teacher config differs from the checkpoint provenance')
    student_adapter = get_adapter('ifnet', device=device, **student_cfg)
    student_parts, teacher_parts, input_provenance = _load_artifact_inputs(
        {'reuse': raw['reuse'], 'source_hashes': source_hashes,
         'parts': ('train', 'feedback')}, split,
        student_adapter, teacher_cfg)
    teacher_adapter = get_adapter('mirepnet', device=device, **teacher_cfg)
    teacher_model = teacher_adapter.build(2).to(device)
    teacher_model.load_state_dict(teacher_payload['model'], strict=True)
    teacher_model.eval()
    teacher_logits = {}
    for part in ('train', 'feedback'):
        teacher_logits[part] = _predict(teacher_adapter, teacher_model,
                                        teacher_parts[part], device)
    if not np.allclose(teacher_logits['train'], cached_teacher['logits'],
                       rtol=2e-4, atol=2e-5):
        raise RuntimeError('Teacher train logits from current input cache differ from '
                           'the seven-source teacher_train.npz')
    ce_dirs = {seed: _ce_fold_dir(seed, fold, feedback)
               for seed in (666, 667)}
    return (student_cfg, student_adapter, student_parts, teacher_adapter, teacher_model,
            teacher_logits, teacher_parts, teacher_provenance, input_provenance, ce_dirs)


def _load_ce_prediction(ce_dir: Path, split: dict, part: str) -> tuple[np.ndarray, dict]:
    manifest_path = ce_dir / 'manifest.json'
    checkpoint_path = ce_dir / 'checkpoint_final.pt'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'missing BASE_CE manifest: {manifest_path}')
    manifest = json.loads(manifest_path.read_text())
    expected = {'status': 'complete', 'condition': 'BASE_CE', 'final_epoch': 100,
                'student_seed': 666 if 'seed_666' in str(ce_dir) else 667,
                'train_uid_sha256': hash_uids(split['train']['uids'])}
    target_subjects = np.unique(np.asarray(split['test']['subjects'], dtype=np.int64))
    feedback_subjects = np.unique(np.asarray(split['feedback']['subjects'], dtype=np.int64))
    if len(target_subjects) != 1 or len(feedback_subjects) != 1:
        raise RuntimeError('expected one target and one feedback subject per CE fold')
    expected.update({'target_subject_id': int(target_subjects[0]) + 1,
                     'feedback_subject_id': int(feedback_subjects[0]) + 1})
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise RuntimeError(f'BASE_CE {key} mismatch: {manifest_path}')
    history_path = ce_dir / 'history.json'
    if history_path.is_file():
        history = json.loads(history_path.read_text())
        for row in history:
            effective_kd = float(row.get('effective_lam_kd', row.get('kd_loss', 0.0)))
            if abs(effective_kd) > 1e-12:
                raise RuntimeError(f'BASE_CE history contains nonzero effective KD: {history_path}')
    pred_path = ce_dir / 'predictions.npz'
    if pred_path.is_file():
        with np.load(resolve_local_file(pred_path), allow_pickle=False) as data:
            values = {key: np.asarray(data[key]) for key in data.files}
        if all(key in values for key in ('uids', 'y', 'probabilities')):
            try:
                aligned = align_uid_arrays(values['uids'], split[part]['uids'],
                                           y=values['y'], probabilities=values['probabilities'])
            except ValueError:
                aligned = None
            if aligned is not None:
                if (np.array_equal(aligned['y'], split[part]['y'])
                        and aligned['probabilities'].shape == (len(split[part]['y']), 2)
                        and np.isfinite(aligned['probabilities']).all()
                        and np.allclose(aligned['probabilities'].sum(axis=1), 1.0,
                                        atol=1e-5)):
                    return aligned['probabilities'].astype(np.float64), {
                    'prediction_source': str(pred_path),
                    'prediction_sha256': sha256_file(pred_path),
                    'checkpoint': str(checkpoint_path) if checkpoint_path.is_file() else None,
                    'checkpoint_sha256': sha256_file(checkpoint_path)
                    if checkpoint_path.is_file() else None,
                    'checkpoint_authenticated': True,
                    'reused_prediction': True,
                    }
    return None, {'checkpoint': str(checkpoint_path) if checkpoint_path.is_file() else None,
                  'checkpoint_sha256': sha256_file(checkpoint_path)
                  if checkpoint_path.is_file() else None,
                  'checkpoint_authenticated': checkpoint_path.is_file(),
                  'reused_prediction': False}


def _infer_ce_from_checkpoint(ce_dir: Path, student_cfg: dict,
                              inputs: np.ndarray, split: dict, part: str,
                              seed: int, device: torch.device) -> tuple[np.ndarray, dict]:
    checkpoint_path = ce_dir / 'checkpoint_final.pt'
    saved = torch.load(resolve_local_file(checkpoint_path), map_location='cpu')
    state = saved.get('model')
    if not isinstance(state, dict):
        raise RuntimeError(f'BASE_CE checkpoint lacks model state: {checkpoint_path}')
    student_cfg = dict(student_cfg)
    student_cfg['epochs'] = 100
    adapter, model, _, _ = baseline_runner._new_student(
        device, {'student_config': student_cfg,
                 'optimizer_defaults': {'student': {'betas': (0.9, 0.999), 'eps': 1e-8,
                                                     'amsgrad': False, 'foreach': False,
                                                     'fused': False}},
                 'num_classes': 2}, seed=seed)
    model.load_state_dict(state, strict=True)
    logits = _predict(adapter, model, inputs, device)
    probs = torch.softmax(torch.as_tensor(logits, dtype=torch.float64), dim=1).numpy()
    info = {'prediction_source': 'checkpoint_inference', 'checkpoint': str(checkpoint_path),
            'checkpoint_sha256': sha256_file(checkpoint_path), 'reused_prediction': False,
            'uids_sha256': hash_uids(split[part]['uids'])}
    return probs, info


def align_uid_arrays(source_uids, expected_uids, **arrays) -> dict:
    source_uids = np.asarray(source_uids, dtype=np.int64)
    expected_uids = np.asarray(expected_uids, dtype=np.int64)
    if source_uids.ndim != 2 or expected_uids.ndim != 2:
        raise ValueError('UID arrays must be two-dimensional')
    source = [tuple(row) for row in source_uids.tolist()]
    expected = [tuple(row) for row in expected_uids.tolist()]
    if (len(source) != len(set(source)) or len(expected) != len(set(expected))
            or set(source) != set(expected)):
        raise ValueError('UID sets must be unique and identical')
    lookup = {uid: i for i, uid in enumerate(source)}
    order = np.asarray([lookup[uid] for uid in expected], dtype=np.int64)
    result = {}
    for name, value in arrays.items():
        value = np.asarray(value)
        if value.ndim == 0 or len(value) != len(source):
            raise ValueError(f'array {name} does not match UID count')
        result[name] = value[order]
    return result


def _rng_state(device):
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch_cpu': torch.get_rng_state(),
            'torch_cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None}


def _restore_rng(state, device):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state(state['torch_cuda'], device)


def _cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(v) for v in value)
    return copy.deepcopy(value)


def _student_build_config(student_cfg: dict) -> dict:
    return {'student_config': dict(student_cfg),
            'optimizer_defaults': {'student': {
                'betas': (0.9, 0.999), 'eps': 1e-8, 'amsgrad': False,
                'foreach': False, 'fused': False}},
            'num_classes': 2}


def _schedule_hash(schedule, uids) -> str:
    digest = hashlib.sha256()
    for epoch, batches in enumerate(schedule, start=1):
        digest.update(np.asarray([epoch], dtype=np.int64).tobytes())
        for batch in batches:
            digest.update(np.asarray(uids[np.asarray(batch, dtype=np.int64)],
                                     dtype=np.int64).tobytes())
    return digest.hexdigest()


def _atomic_progress(path: Path | None, *, status: str, fold: int,
                     message: str, run_id: str):
    if path is None:
        return
    payload = {'status': status, 'run_id': run_id, 'records': ([{'fold': fold}]
               if status == 'completed' else []), 'total_cells': 1,
               'message': message, 'updated_at': datetime.now(timezone.utc).isoformat()}
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temp.parent.mkdir(parents=True, exist_ok=True)
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    os.replace(temp, path)


def _predict_student(adapter, model, x, device) -> np.ndarray:
    logits = _predict_preserving_model(adapter, model, x, device, batch_size=64)
    probs = torch.softmax(torch.as_tensor(logits, dtype=torch.float64), dim=1).numpy()
    return probs


def _wait_for_cuda_memory(device, stop_file: Path | None, min_free_mb=4096):
    if device.type != 'cuda':
        raise RuntimeError('CUDA OOM recovery requested on a non-CUDA device')
    while True:
        if stop_file is not None and stop_file.exists():
            return False
        torch.cuda.empty_cache()
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        free_mb = int(free_bytes / (1024 * 1024))
        print(f'[oom-wait] device={device} free_mb={free_mb} '
              f'required_mb={min_free_mb}; retry in 60s', flush=True)
        if free_mb >= min_free_mb:
            return True
        time.sleep(60)


def _restore_training_checkpoint(path, identity, model, optimizer, scheduler, device):
    saved = torch.load(resolve_local_file(path), map_location='cpu')
    saved_identity = saved.get('identity')
    if saved_identity != identity:
        if _identity_diff_is_known_eval_only_change(saved_identity, identity):
            # These known runner revisions changed diagnostic/evaluation plumbing
            # only; all training identity fields must remain byte-for-byte equal.
            saved['identity'] = identity
            atomic_torch(path, saved)
            print(f'[resume-identity-migration] {path} completed_epoch='
                  f'{saved.get("completed_epoch")} only diagnostic-eval source hash changed',
                  flush=True)
        else:
            raise RuntimeError(f'resume checkpoint identity differs: {path}')
    model.load_state_dict(saved['model'], strict=True)
    optimizer.load_state_dict(saved['optimizer'])
    scheduler.load_state_dict(saved['scheduler'])
    _restore_rng(saved['rng'], device)
    return int(saved['completed_epoch']), list(saved.get('history', []))


def _identity_diff_is_known_eval_only_change(old, new) -> bool:
    if not isinstance(old, dict) or not isinstance(new, dict):
        return False
    old_value, new_value = dict(old), dict(new)
    old_hash = old_value.pop('runner_source_sha256', None)
    new_hash = new_value.pop('runner_source_sha256', None)
    return (old_value == new_value
            and old.get('run_id') == LEGACY_EVAL_ONLY_RUN_ID
            and old_hash in EVAL_ONLY_MIGRATABLE_RUNNER_HASHES
            and new_hash is not None and old_hash != new_hash)


def _train_learner(*, round_name: str, seed: int, weights: np.ndarray,
                   inputs: np.ndarray, labels: np.ndarray, uids: np.ndarray,
                   subjects: np.ndarray, feedback_inputs: np.ndarray,
                   feedback_labels: np.ndarray, student_cfg: dict, device: torch.device,
                   learner_dir: Path, identity_base: dict, smoke_epochs: int | None,
                   resume: bool, stop_file: Path | None):
    epochs = int(smoke_epochs or student_cfg['epochs'])
    learner_dir = require_external_output(learner_dir)
    learner_dir.mkdir(parents=True, exist_ok=True)
    final_path = learner_dir / 'learner_complete.json'
    pred_path = learner_dir / 'predictions.npz'
    final_model_path = learner_dir / 'checkpoint_final.pt'
    completed_manifest = None
    if not smoke_epochs and final_path.is_file():
        candidate = json.loads(final_path.read_text())
        if candidate.get('status') == 'complete':
            if not pred_path.is_file() or not final_model_path.is_file():
                raise RuntimeError(f'completed {round_name} artifacts are incomplete; refusing to retrain: '
                                   f'{learner_dir}')
            completed_manifest = candidate

    adapter, model, optimizer, scheduler = baseline_runner._new_student(
        device, _student_build_config(student_cfg), seed=seed)
    schedule = protocol.epoch_schedule(len(labels), int(student_cfg['batch_size']),
                                       epochs, seed)
    schedule_digest = _schedule_hash(schedule, uids)
    identity = {**identity_base, 'learner': round_name, 'learner_seed': int(seed),
                'epochs': epochs, 'batch_size': int(student_cfg['batch_size']),
                'schedule_sha256': schedule_digest,
                'initial_model_sha256': baseline_runner.state_hash(model.state_dict())}
    resume_path = learner_dir / 'training_state.pt'
    if completed_manifest is not None:
        manifest = completed_manifest
        old_identity = manifest.get('identity')
        old_base = manifest.get('identity_base')
        if old_identity != identity or old_base != identity_base:
            if not (_identity_diff_is_known_eval_only_change(old_identity, identity)
                    and _identity_diff_is_known_eval_only_change(old_base, identity_base)):
                raise RuntimeError(f'completed {round_name} identity mismatch: {final_path}')
            checkpoint = torch.load(resolve_local_file(final_model_path), map_location='cpu')
            if not _identity_diff_is_known_eval_only_change(
                    checkpoint.get('identity'), identity):
                raise RuntimeError(f'completed {round_name} checkpoint identity mismatch: '
                                   f'{final_model_path}')
            if checkpoint.get('model_sha256') != manifest.get('model_sha256'):
                raise RuntimeError(f'completed {round_name} checkpoint hash mismatch: '
                                   f'{final_model_path}')
            checkpoint['identity'] = identity
            atomic_torch(final_model_path, checkpoint)
            if resume_path.is_file():
                training_state = torch.load(resolve_local_file(resume_path), map_location='cpu')
                if not _identity_diff_is_known_eval_only_change(
                        training_state.get('identity'), identity):
                    raise RuntimeError(f'completed {round_name} resume identity mismatch: '
                                       f'{resume_path}')
                training_state['identity'] = identity
                atomic_torch(resume_path, training_state)
            manifest['identity'] = identity
            manifest['identity_base'] = identity_base
            manifest['resume_identity_migration'] = (
                'diagnostic/evaluation plumbing only; trained parameters and optimizer '
                'history were preserved')
            atomic_json(final_path, manifest)
            print(f'[reuse-identity-migration] {final_path} completed learner '
                  'preserved; only diagnostic/evaluation source hash changed', flush=True)
        if manifest.get('status') != 'complete' or manifest.get('identity') != identity:
            raise RuntimeError(f'completed {round_name} identity mismatch: {final_path}')
        pred = np.load(resolve_local_file(pred_path), allow_pickle=False)
        if (not np.array_equal(np.asarray(pred['uids'], dtype=np.int64),
                               np.asarray(uids, dtype=np.int64))
                or not np.array_equal(np.asarray(pred['y'], dtype=np.int64),
                                      np.asarray(labels, dtype=np.int64))):
            raise RuntimeError(f'completed {round_name} predictions do not match current UID/label order: '
                               f'{pred_path}')
        train_probs = np.asarray(pred['train_probabilities'], dtype=np.float64)
        if (train_probs.shape != (len(labels), 2) or not np.isfinite(train_probs).all()
                or not np.allclose(train_probs.sum(axis=1), 1.0, atol=1e-5)):
            raise RuntimeError(f'completed {round_name} prediction matrix is invalid: {pred_path}')
        history_path = learner_dir / 'history.json'
        history = json.loads(history_path.read_text()) if history_path.is_file() else []
        if len(history) != epochs:
            raise RuntimeError(f'completed {round_name} history has {len(history)} rows, expected {epochs}')
        return manifest, {'train_probabilities': train_probs, 'history': history}
    history = []
    completed_epoch = 0
    if resume and resume_path.is_file():
        completed_epoch, history = _restore_training_checkpoint(
            resume_path, identity, model, optimizer, scheduler, device)
    else:
        # Epoch-zero state allows a pre-first-batch OOM to wait and retry safely.
        atomic_torch(resume_path, {'identity': identity, 'completed_epoch': 0,
                                   'model': _cpu_tree(model.state_dict()),
                                   'optimizer': _cpu_tree(optimizer.state_dict()),
                                   'scheduler': _cpu_tree(scheduler.state_dict()),
                                   'rng': _cpu_tree(_rng_state(device)), 'history': []})

    train_x = torch.as_tensor(np.asarray(inputs, dtype=np.float32), device=device)
    train_y = torch.as_tensor(np.asarray(labels, dtype=np.int64), device=device)
    train_w = torch.as_tensor(normalize_weights(weights), dtype=torch.float64, device=device)
    sample_count = len(labels)
    last_train_probs = None
    while completed_epoch < epochs:
        if stop_file is not None and stop_file.exists():
            return {'status': 'paused', 'completed_epoch': completed_epoch,
                    'identity': identity, 'history': history}, None
        epoch_index = completed_epoch
        epoch_start_rng = _rng_state(device)
        model.train()
        weighted_loss_sum = 0.0
        try:
            for batch_no, ids in enumerate(schedule[epoch_index]):
                idx = torch.as_tensor(ids, dtype=torch.long, device=device)
                xb, yb = train_x[idx], train_y[idx]
                optimizer.zero_grad(set_to_none=True)
                logits = adapter.forward(model, xb)[-1]
                batch_objective = weighted_ce_batch(logits, yb, train_w[idx], sample_count)
                if not torch.isfinite(batch_objective):
                    raise FloatingPointError(f'non-finite weighted CE in {round_name} epoch={epoch_index+1}')
                batch_objective.backward()
                optimizer.step()
                weighted_loss_sum += float(batch_objective.detach()) * len(ids) / sample_count
            scheduler.step()
        except torch.cuda.OutOfMemoryError:
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            # Discard the partial epoch and resume from the last full epoch.
            completed_epoch, history = _restore_training_checkpoint(
                resume_path, identity, model, optimizer, scheduler, device)
            if not _wait_for_cuda_memory(device, stop_file):
                return {'status': 'paused', 'completed_epoch': completed_epoch,
                        'identity': identity, 'history': history,
                        'message': 'stop requested while waiting after CUDA OOM'}, None
            continue

        model_state_hash = baseline_runner.state_hash(model.state_dict())
        train_probs = _predict_student(adapter, model, inputs, device)
        feedback_probs = _predict_student(adapter, model, feedback_inputs, device)
        if baseline_runner.state_hash(model.state_dict()) != model_state_hash:
            raise RuntimeError('diagnostic inference mutated the live student state')
        train_pred = np.argmax(train_probs, axis=1)
        feedback_pred = np.argmax(feedback_probs, axis=1)
        train_metrics = metrics(labels, train_pred)
        feedback_metrics = metrics(feedback_labels, feedback_pred)
        full_error = weighted_error(weights, labels, train_pred)
        entry = {'epoch': epoch_index + 1, 'weighted_ce': weighted_loss_sum,
                 'weighted_train_error_eval': full_error,
                 'train_accuracy_eval': train_metrics['accuracy'],
                 'train_balanced_accuracy_eval': train_metrics['balanced_accuracy'],
                 'train_kappa_eval': train_metrics['kappa'],
                 'feedback_accuracy_eval': feedback_metrics['accuracy'],
                 'feedback_balanced_accuracy_eval': feedback_metrics['balanced_accuracy'],
                 'feedback_kappa_eval': feedback_metrics['kappa'],
                 'lr_next': float(scheduler.get_last_lr()[0])}
        history.append(entry)
        completed_epoch += 1
        atomic_torch(resume_path, {'identity': identity,
                                   'completed_epoch': completed_epoch,
                                   'model': _cpu_tree(model.state_dict()),
                                   'optimizer': _cpu_tree(optimizer.state_dict()),
                                   'scheduler': _cpu_tree(scheduler.state_dict()),
                                   'rng': _cpu_tree(_rng_state(device)),
                                   'history': history})
        print(f'[{round_name}] fold={identity_base["fold"]+1:02d} '
              f'epoch={completed_epoch:03d}/{epochs} weighted_ce={weighted_loss_sum:.6f} '
              f'weighted_err={full_error:.6f}', flush=True)
        last_train_probs = train_probs

    model.eval()
    train_probs = last_train_probs if last_train_probs is not None else _predict_student(
        adapter, model, inputs, device)
    final_error = weighted_error(weights, labels, np.argmax(train_probs, axis=1))
    alpha = boost_alpha(final_error)
    payload = {'model': _cpu_tree(model.state_dict()), 'identity': identity,
               'final_epoch': epochs, 'final_error': final_error,
               'alpha': alpha, 'model_sha256': baseline_runner.state_hash(model.state_dict())}
    atomic_torch(final_model_path, payload)
    npz_temp = pred_path.with_name(f'.{pred_path.name}.{os.getpid()}.tmp.npz')
    with npz_temp.open('wb') as stream:
        np.savez_compressed(stream, uids=np.asarray(uids, dtype=np.int64),
                            y=np.asarray(labels, dtype=np.int64),
                            train_probabilities=np.asarray(train_probs, dtype=np.float32))
    os.replace(npz_temp, pred_path)
    history_path = learner_dir / 'history.json'
    history_tmp = history_path.with_name(f'.{history_path.name}.{os.getpid()}.tmp')
    history_tmp.write_text(json.dumps(history, indent=2) + '\n')
    os.replace(history_tmp, history_path)
    manifest = {'status': 'complete', 'learner': round_name, 'learner_seed': int(seed),
                'identity': identity, 'identity_base': identity_base,
                'final_epoch': epochs, 'weighted_error': final_error,
                'alpha': alpha, 'model_sha256': payload['model_sha256'],
                'schedule_sha256': schedule_digest,
                'history_rows': len(history), 'history': history}
    atomic_json(final_path, manifest)
    return manifest, {'train_probabilities': train_probs, 'history': history}


def _save_predictions(path: Path, uid_parts: dict, y_parts: dict,
                      probabilities: dict, hard_predictions: dict | None = None) -> None:
    arrays = {}
    hard_predictions = hard_predictions or {}
    for part in ('train', 'feedback', 'test'):
        arrays[f'{part}_uids'] = np.asarray(uid_parts[part], dtype=np.int64)
        arrays[f'{part}_y'] = np.asarray(y_parts[part], dtype=np.int64)
        for name, value in probabilities.items():
            if isinstance(value, dict) and part in value:
                arrays[f'{part}_{name}_probabilities'] = np.asarray(value[part], dtype=np.float32)
            elif part == 'test' and value is not None:
                arrays[f'{part}_{name}_prediction'] = np.asarray(value, dtype=np.int64)
        for method, by_part in hard_predictions.items():
            if by_part is not None and by_part.get(part) is not None:
                arrays[f'{part}_{method}_prediction'] = np.asarray(
                    by_part[part], dtype=np.int64)
    # The compressed array bundle is an internal model/evaluation artifact;
    # the per-UID CSV is the user-facing report stored under results/.
    path = require_external_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp.npz')
    with temp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temp, path)


def _class_metrics_row(fold: int, part: str, name: str, y, pred, extra=None):
    row = {'fold': fold + 1, 'subject': f'S{fold+1:02d}', 'partition': part,
           'method': name, **metrics(y, pred)}
    if extra:
        row.update(extra)
    return row


class FoldPaused(RuntimeError):
    pass


def _load_final_student(round_dir: Path, student_cfg: dict, seed: int,
                        device: torch.device):
    checkpoint_path = round_dir / 'checkpoint_final.pt'
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f'missing completed {round_dir.name} checkpoint')
    saved = torch.load(resolve_local_file(checkpoint_path), map_location='cpu')
    adapter, model, _, _ = baseline_runner._new_student(
        device, _student_build_config(student_cfg), seed=seed)
    model.load_state_dict(saved['model'], strict=True)
    model.eval()
    if baseline_runner.state_hash(model.state_dict()) != saved.get('model_sha256'):
        raise RuntimeError(f'{round_dir.name} final model hash mismatch')
    return adapter, model


def _fold_identity(run_id, config_sha, fold, split, teacher_provenance,
                   input_provenance, source_hashes, student_config):
    return {
        'run_id': run_id, 'config_sha256': config_sha,
        'dataset': 'BNCI2014004', 'session': 'session_3', 'fold': int(fold),
        'target_subject_id': int(fold) + 1,
        'feedback_subject_id': int((fold + 1) % 9) + 1,
        'train_uid_sha256': hash_uids(split['train']['uids']),
        'feedback_uid_sha256': hash_uids(split['feedback']['uids']),
        'target_uid_sha256': hash_uids(split['test']['uids']),
        'source_hashes_sha256': hash_json(source_hashes),
        'student_model_config_sha256': hash_json(student_config),
        'runner_source_sha256': sha256_file(Path(__file__)),
        'teacher_checkpoint_sha256': sha256_file(
            Path(input_provenance['teacher_checkpoint'])),
        'teacher_train_uid_sha256': teacher_provenance['train_uid_sha256'],
        'input_cache_manifest_hashes': {
            'ifnet': input_provenance['ifnet_model_input_manifest_sha256'],
            'mirepnet': input_provenance['mirepnet_model_input_manifest_sha256']},
    }


def _check_target_split_manifest(split_manifest, split):
    # Called only after all new learner training is complete.
    if not np.array_equal(np.asarray(split_manifest['split_uids']['test'], dtype=np.int64),
                          np.asarray(split['test']['uids'], dtype=np.int64)):
        raise RuntimeError('target UID split differs from the archived 7+1+1 manifest')
    if not np.array_equal(np.asarray(split_manifest['split_labels']['test'], dtype=np.int64),
                          np.asarray(split['test']['y'], dtype=np.int64)):
        raise RuntimeError('target labels differ from the archived UID manifest')


def _load_prediction_or_infer(ce_dir, student_cfg, split, part, inputs, seed, device):
    try:
        probs, info = _load_ce_prediction(ce_dir, split, part)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        return None, {'prediction_issue': f'{type(exc).__name__}: {exc}',
                      'prediction_source': 'missing_or_incompatible',
                      'checkpoint_authenticated': False}
    if probs is not None:
        return probs, info
    if not info.get('checkpoint_authenticated'):
        info['prediction_source'] = 'missing_or_incompatible'
        return None, info
    checkpoint = ce_dir / 'checkpoint_final.pt'
    if not checkpoint.is_file():
        info['prediction_source'] = 'missing'
        return None, info
    try:
        inferred, infer_info = _infer_ce_from_checkpoint(
            ce_dir, student_cfg, inputs, split, part, seed, device)
    except torch.cuda.OutOfMemoryError:
        raise
    except (FileNotFoundError, RuntimeError, ValueError, KeyError) as exc:
        info['prediction_issue'] = f'checkpoint inference failed: {type(exc).__name__}: {exc}'
        info['prediction_source'] = 'missing_or_incompatible'
        return None, info
    info.update(infer_info)
    info['prediction_source'] = 'checkpoint_inference'
    return inferred, info


def _write_sample_weight_rows(path, fold, split, weight_vectors):
    rows = []
    uids = np.asarray(split['train']['uids'], dtype=np.int64)
    subjects = np.asarray(split['train']['subjects'], dtype=np.int64)
    labels = np.asarray(split['train']['y'], dtype=np.int64)
    for i, uid in enumerate(uids):
        row = {'fold': fold + 1, 'subject_id': int(subjects[i]) + 1,
               'uid_subject': int(uid[0]), 'uid_trial': int(uid[1]),
               'label': int(labels[i])}
        for name, values in weight_vectors.items():
            row[name] = '' if values is None else f'{float(values[i]):.12g}'
        rows.append(row)
    atomic_csv(path, rows)


def _prediction_rows(fold, split, probs_by_part, hard_predictions=None):
    rows = []
    hard_predictions = hard_predictions or {}
    for part in ('train', 'feedback', 'test'):
        uids = np.asarray(split[part]['uids'], dtype=np.int64)
        labels = np.asarray(split[part]['y'], dtype=np.int64)
        subjects = np.asarray(split[part]['subjects'], dtype=np.int64)
        for i, uid in enumerate(uids):
            row = {'fold': fold + 1, 'subject': f'S{fold+1:02d}',
                   'partition': part, 'uid_subject': int(uid[0]),
                   'uid_trial': int(uid[1]), 'source_subject': int(subjects[i]) + 1,
                   'y_true': int(labels[i])}
            for model_name, by_part in probs_by_part.items():
                prob = by_part.get(part)
                if prob is not None:
                    row[f'{model_name}_p0'] = float(prob[i, 0])
                    row[f'{model_name}_p1'] = float(prob[i, 1])
                    row[f'{model_name}_pred'] = int(np.argmax(prob[i]))
            for method, by_part in hard_predictions.items():
                prediction = by_part.get(part)
                if prediction is not None:
                    row[f'{method}_pred'] = int(prediction[i])
            rows.append(row)
    return rows


def _update_reuse_manifest(run_id: str, fold_manifest: dict) -> None:
    root = require_report_output(
        REPORTS_ROOT / 'loso' / 'adaboost' / run_id / 'run_summary.json').parent
    path = root / 'reuse_manifest.json'
    lock_path = root / '.reuse_manifest.lock'
    root.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if path.is_file():
            payload = json.loads(path.read_text())
        else:
            payload = {'run_id': run_id, 'policy': 'reuse matching artifacts; infer only from authenticated checkpoints; never retrain controls', 'folds': {}}
        fold_id = str(int(fold_manifest['identity']['fold']) + 1)
        payload['folds'][fold_id] = {
            'status': 'complete',
            'target_subject': fold_manifest['identity']['target_subject_id'],
            'feedback_subject': fold_manifest['identity']['feedback_subject_id'],
            'split_manifest': fold_manifest['split_manifest'],
            'split_key': fold_manifest['split_key'],
            'source_variant': fold_manifest['source_variant'],
            'source_hashes': fold_manifest['source_hashes'],
            'model_inputs': fold_manifest['model_input_provenance'],
            'teacher': {
                'checkpoint': fold_manifest['teacher_checkpoint'],
                'checkpoint_sha256': fold_manifest['teacher_checkpoint_sha256'],
                'provenance': fold_manifest['teacher_provenance'],
                'match_status': 'matched_seven_source_train_uids_and_current_source',
            },
            'ce': fold_manifest['ce_reuse'],
            'new_student_learner_seeds': fold_manifest['learner_seeds'],
            'student_model_config': fold_manifest['resolved_student_model_config'],
        }
        payload['updated_at'] = datetime.now(timezone.utc).isoformat()
        atomic_json(path, payload)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _run_fold(raw_config, config_sha, run_id, fold, device, *,
              resume, smoke_epochs=None, progress_path=None, stop_file=None):
    started = time.monotonic()
    spec, snapshot, source, source_hashes = _load_source(raw_config)
    feedback, split = protocol.split_fold(*source[:6], fold)
    split_key, input_dir, teacher_dir, base_result = _match_historical_fold(
        fold, feedback, split, source_hashes)
    ce_dirs = {seed: _ce_fold_dir(seed, fold, feedback) for seed in (666, 667)}
    split_manifest = json.loads((input_dir / 'split_manifest.json').read_text())
    report_root = require_report_output(
        REPORTS_ROOT / 'loso' / 'adaboost' / run_id / 'run_summary.json').parent
    report_dir = report_root / 'smoke' / f'S{fold+1:02d}' if smoke_epochs else \
        report_root / 'folds' / f'S{fold+1:02d}'
    report_dir.mkdir(parents=True, exist_ok=True)
    weights_root = Path(raw_config['artifacts']['weights_root'])
    weights_dir = require_external_output(weights_root / run_id / 'folds' / f'S{fold+1:02d}')
    weights_dir.mkdir(parents=True, exist_ok=True)

    # Build the IFNet adapter using its saved/current explicit architecture
    # config. The MIRepNet config is loaded from each frozen checkpoint's
    # provenance, avoiding current unrelated YAML edits.
    student_cfg = small_baselines._config_for(
        'ifnet', 'BNCI2014004', spec['datasets']['BNCI2014004'])
    _validate_student_config(raw_config, student_cfg)
    student_adapter = get_adapter('ifnet', device=device, **student_cfg)
    student_parts, teacher_parts, base_inputs_prov = _load_artifact_inputs(
        {'reuse': raw_config['reuse'], 'source_hashes': source_hashes,
         'parts': ('train', 'feedback')}, split, student_adapter, {})
    bundle = protocol.validate_teacher(teacher_dir, split['train']['uids'], split['train']['y'])
    if bundle is None:
        raise FileNotFoundError(f'missing frozen Teacher at {teacher_dir}')
    teacher_cache, teacher_provenance, teacher_payload = bundle
    teacher_config = dict(teacher_provenance['config'])
    if teacher_provenance.get('seed') != 666:
        raise RuntimeError(f'Teacher seed mismatch at {teacher_dir}')
    teacher_adapter = get_adapter('mirepnet', device=device, **teacher_config)
    teacher_model = teacher_adapter.build(2).to(device)
    teacher_model.load_state_dict(teacher_payload['model'], strict=True)
    teacher_model.eval()
    teacher_checkpoint = teacher_dir / 'teacher_final.pt'
    base_inputs_prov.update({'teacher_checkpoint': str(teacher_checkpoint),
                             'teacher_provenance_sha256': sha256_file(
                                 teacher_dir / 'teacher_provenance.json')})
    identity_base = _fold_identity(run_id, config_sha, fold, split,
                                   teacher_provenance, base_inputs_prov,
                                   source_hashes, student_cfg)
    fold_manifest_path = report_dir / 'fold_manifest.json'
    if not smoke_epochs and fold_manifest_path.is_file():
        existing = json.loads(fold_manifest_path.read_text())
        if existing.get('status') == 'complete':
            if existing.get('identity') != identity_base:
                raise RuntimeError(f'completed fold identity differs; use a new run_id: {fold_manifest_path}')
            _atomic_progress(progress_path, status='completed', fold=fold,
                             message='reused completed fold', run_id=run_id)
            print(f'[reuse_fold] S{fold+1:02d} identity and result match', flush=True)
            return existing

    teacher_logits = {
        'train': np.asarray(teacher_cache['logits'], dtype=np.float32),
        'feedback': _predict(teacher_adapter, teacher_model,
                             teacher_parts['feedback'], device),
    }
    teacher_probs = {part: torch.softmax(torch.as_tensor(logits, dtype=torch.float64),
                                         dim=1).numpy()
                     for part, logits in teacher_logits.items()}
    y_train = np.asarray(split['train']['y'], dtype=np.int64)
    w0 = normalize_weights(np.ones(len(y_train), dtype=np.float64))
    eps0 = weighted_error(w0, y_train, np.argmax(teacher_probs['train'], axis=1))
    alpha0 = boost_alpha(eps0)
    if alpha0 is None and eps0 != 0.0:
        boost_status = 'failed_b0_error_ge_half'
        w1 = w2 = None
    elif alpha0 is None:
        boost_status = 'stopped_b0_perfect'
        w1 = w2 = None
    else:
        boost_status = 'b0_accepted'
        w1 = update_weights(w0, y_train,
                            np.argmax(teacher_probs['train'], axis=1), alpha0)
        w2 = None

    diag = [{'fold': fold + 1, 'round': 'B0', 'error': eps0,
             'alpha': alpha0, 'accepted': bool(alpha0 is not None),
             'status': boost_status,
             **weight_diagnostics(w0, split['train']['uids'],
                                  split['train']['subjects'], y_train)}]
    weight_vectors = {'w0': w0, 'w1': w1, 'w2': w2}
    learner_data = {}
    learner_manifests = {}
    learner_seeds = {'B1': 666, 'B2': 667}
    errors = {'B0': eps0}
    alphas = {'B0': alpha0}
    histories = {}
    if alpha0 is not None:
        for round_name, seed in (('B1', 666), ('B2', 667)):
            if round_name == 'B2':
                eps1 = errors.get('B1')
                if eps1 is None or eps1 <= 0.0 or eps1 >= 0.5:
                    break
                w2 = update_weights(w1, y_train,
                                    np.argmax(learner_data['B1']['train_probabilities'], axis=1),
                                    alphas['B1'])
                weight_vectors['w2'] = w2
                diag.append({'fold': fold + 1, 'round': 'B2_input',
                             'error': eps1, 'alpha': alphas['B1'],
                             'accepted': True, 'status': 'weights_for_B2',
                             **weight_diagnostics(w2, split['train']['uids'],
                                                  split['train']['subjects'], y_train)})
                train_weights = w2
            else:
                train_weights = w1
            round_dir = weights_dir / round_name
            round_identity = {**identity_base,
                              'input_weights_sha256': hashlib.sha256(
                                  np.asarray(train_weights, dtype=np.float64).tobytes()).hexdigest(),
                              'student_config_sha256': hash_json(student_cfg),
                              'method': 'weighted_ce_no_kd'}
            manifest, output = _train_learner(
                round_name=round_name, seed=seed, weights=train_weights,
                inputs=student_parts['train'], labels=y_train,
                uids=split['train']['uids'], subjects=split['train']['subjects'],
                feedback_inputs=student_parts['feedback'],
                feedback_labels=np.asarray(split['feedback']['y'], dtype=np.int64),
                student_cfg=student_cfg, device=device, learner_dir=round_dir,
                identity_base=round_identity, smoke_epochs=smoke_epochs,
                resume=resume, stop_file=Path(stop_file) if stop_file else None)
            if manifest.get('status') == 'paused':
                _atomic_progress(progress_path, status='paused', fold=fold,
                                 message=manifest.get('message', 'paused after OOM or stop request'),
                                 run_id=run_id)
                raise FoldPaused(f'{round_name} paused after {manifest.get("completed_epoch")} epochs')
            learner_manifests[round_name] = manifest
            learner_data[round_name] = output
            histories[round_name] = output['history']
            error = weighted_error(train_weights, y_train,
                                   np.argmax(output['train_probabilities'], axis=1))
            errors[round_name] = error
            alpha = boost_alpha(error)
            alphas[round_name] = alpha
            accepted = alpha is not None or error == 0.0
            diag.append({'fold': fold + 1, 'round': round_name,
                         'error': error, 'alpha': alpha, 'accepted': accepted,
                         'status': 'perfect_stop' if error == 0 else
                                   'accepted' if accepted else 'rejected_error_ge_half',
                         **weight_diagnostics(train_weights, split['train']['uids'],
                                              split['train']['subjects'], y_train)})
            if round_name == 'B1' and error > 0.0 and error < 0.5:
                w2 = update_weights(w1, y_train,
                                    np.argmax(output['train_probabilities'], axis=1), alpha)
                weight_vectors['w2'] = w2
            if error == 0.0 or error >= 0.5:
                break

    # Smoke intentionally does not touch target inputs or labels. It exercises
    # the real train/checkpoint path on short rounds and is outside formal output.
    if smoke_epochs:
        for round_name, hist in histories.items():
            atomic_json(report_dir / f'{round_name}_history.json', hist)
        _write_sample_weight_rows(report_dir / 'sample_weights.csv', fold,
                                  split, weight_vectors)
        atomic_csv(report_dir / 'weight_diagnostics.csv', diag)
        smoke_report = {'status': 'smoke_complete', 'identity': identity_base,
                        'fold': fold + 1, 'train_count': len(y_train),
                        'feedback_count': len(split['feedback']['y']),
                        'epochs_per_learner': smoke_epochs,
                        'teacher_error': eps0, 'learner_errors': errors,
                        'rounds_trained': list(learner_data),
                        'target_accessed': False,
                        'elapsed_seconds': time.monotonic() - started}
        atomic_json(report_dir / 'smoke_report.json', smoke_report)
        print(f'[smoke-complete] S{fold+1:02d} rounds={list(learner_data)} '
              f'target_accessed=false', flush=True)
        shutil.rmtree(weights_dir, ignore_errors=True)
        return smoke_report

    # All new student training is complete before any target inputs, labels, or
    # predictions are read for model evaluation.
    _check_target_split_manifest(split_manifest, split)
    target_student_parts, target_teacher_parts, target_input_provenance = \
        _load_artifact_inputs({'reuse': raw_config['reuse'],
                               'source_hashes': source_hashes,
                               'parts': ('test',)}, split, student_adapter,
                              teacher_config)
    teacher_logits['test'] = _predict(teacher_adapter, teacher_model,
                                      target_teacher_parts['test'], device)
    teacher_probs['test'] = torch.softmax(
        torch.as_tensor(teacher_logits['test'], dtype=torch.float64), dim=1).numpy()

    all_probs = {'B0': teacher_probs}
    model_objects = {}
    for round_name, seed in learner_seeds.items():
        if round_name not in learner_manifests:
            continue
        adapter, model = _load_final_student(weights_dir / round_name,
                                             student_cfg, seed, device)
        model_objects[round_name] = (adapter, model)
        all_probs[round_name] = {
            'train': learner_data[round_name]['train_probabilities'],
            'feedback': _predict_student(adapter, model, student_parts['feedback'], device),
            'test': _predict_student(adapter, model, target_student_parts['test'], device),
        }

    ce_probs_by_seed = {666: {}, 667: {}}
    ce_provenance = {666: {}, 667: {}}
    for seed, ce_dir in ce_dirs.items():
        for part in ('train', 'feedback'):
            inputs = student_parts[part]
            probs, info = _load_prediction_or_infer(
                ce_dir, student_cfg, split, part, inputs, seed, device)
            ce_probs_by_seed[seed][part] = probs
            ce_provenance[seed][part] = info
        probs, info = _load_prediction_or_infer(
            ce_dir, student_cfg, split, 'test', target_student_parts['test'], seed, device)
        ce_probs_by_seed[seed]['test'] = probs
        ce_provenance[seed]['test'] = info
        if probs is None:
            print(f'[missing_control] CE seed={seed} fold={fold+1:02d}; '
                  'no compatible target probability or checkpoint', flush=True)
        else:
            print(f'[{"reuse_prediction" if info.get("reused_prediction") else "inference_only"}] '
                  f'CE seed={seed} fold={fold+1:02d} part=test', flush=True)

    for seed in (666, 667):
        if all(ce_probs_by_seed[seed].get(part) is not None
               for part in ('train', 'feedback', 'test')):
            all_probs[f'CE{seed}'] = ce_probs_by_seed[seed]

    # Compose E2 only from three per-trial probability matrices; a scalar
    # accuracy is never used as a proxy for an ensemble.
    methods = {'E0': {'train': np.argmax(all_probs['B0']['train'], axis=1),
                      'feedback': np.argmax(all_probs['B0']['feedback'], axis=1),
                      'test': np.argmax(all_probs['B0']['test'], axis=1)}}
    if all_probs.get('CE666', {}).get('test') is not None:
        methods['E1'] = {part: np.argmax(all_probs['CE666'][part], axis=1)
                         for part in ('train', 'feedback', 'test')}
    e2_available = all(all_probs.get(name, {}).get('test') is not None
                       for name in ('B0', 'CE666', 'CE667'))
    if e2_available:
        e2_soft_probs = {}
        for part in ('train', 'feedback', 'test'):
            probs = [all_probs[name][part] for name in ('B0', 'CE666', 'CE667')]
            if all(value is not None for value in probs):
                e2_soft_probs[part] = np.mean(np.stack(probs, axis=0), axis=0)
        if 'test' in e2_soft_probs:
            methods['E2'] = {part: np.argmax(e2_soft_probs[part], axis=1)
                             for part in e2_soft_probs}
            methods['E2_hard'] = {
                part: hard_vote_ensemble([np.argmax(all_probs[name][part], axis=1)
                                          for name in ('B0', 'CE666', 'CE667')])
                for part in ('train', 'feedback', 'test')
                if all(all_probs[name].get(part) is not None
                       for name in ('B0', 'CE666', 'CE667'))}
            all_probs['E2'] = e2_soft_probs

    if boost_status == 'failed_b0_error_ge_half':
        boost_status_final = boost_status
    elif errors.get('B1') is None:
        boost_status_final = 'stopped_before_B1'
    elif errors['B1'] == 0.0:
        boost_status_final = 'stopped_after_perfect_B1'
    elif errors['B1'] >= 0.5:
        boost_status_final = 'stopped_after_rejected_B1'
    elif errors.get('B2') is None:
        boost_status_final = 'stopped_before_B2'
    elif errors['B2'] == 0.0:
        boost_status_final = 'stopped_after_perfect_B2'
    elif errors['B2'] >= 0.5:
        boost_status_final = 'stopped_after_rejected_B2'
    else:
        boost_status_final = 'three_learners_accepted'

    if boost_status == 'failed_b0_error_ge_half':
        methods['E3'] = methods['E4'] = None
    elif errors.get('B1') is None or errors['B1'] >= 0.5:
        methods['E3'] = methods['E4'] = dict(methods['E0'])
    elif errors['B1'] == 0.0:
        methods['E3'] = methods['E4'] = {
            part: np.argmax(all_probs['B1'][part], axis=1)
            for part in ('train', 'feedback', 'test')}
    else:
        alpha_pair = [float(alpha0), float(alphas['B1'])]
        methods['E3'] = {part: hard_vote(alpha_pair,
                                         [np.argmax(all_probs[name][part], axis=1)
                                          for name in ('B0', 'B1')],
                                         methods['E0'][part])
                         for part in ('train', 'feedback', 'test')}
        if errors.get('B2') is None or errors['B2'] >= 0.5:
            methods['E4'] = dict(methods['E3'])
        elif errors['B2'] == 0.0:
            methods['E4'] = {part: np.argmax(all_probs['B2'][part], axis=1)
                             for part in ('train', 'feedback', 'test')}
        else:
            methods['E4'] = {part: hard_vote(
                [float(alpha0), float(alphas['B1']), float(alphas['B2'])],
                [np.argmax(all_probs[name][part], axis=1)
                 for name in ('B0', 'B1', 'B2')], methods['E0'][part])
                for part in ('train', 'feedback', 'test')}

    metric_rows, metrics_by_method = [], {}
    for name, by_part in methods.items():
        if by_part is None:
            continue
        metrics_by_method[name] = {}
        for part, prediction in by_part.items():
            row = _class_metrics_row(fold, part, name, split[part]['y'], prediction)
            metric_rows.append(row)
            metrics_by_method[name][part] = metrics(split[part]['y'], prediction)
    for round_name, by_part in all_probs.items():
        if round_name in ('B0', 'E2') or round_name.startswith('CE'):
            continue
        for part, probs in by_part.items():
            if probs is None:
                continue
            row = _class_metrics_row(fold, part, round_name, split[part]['y'],
                                     np.argmax(probs, axis=1))
            metric_rows.append(row)
            metrics_by_method.setdefault(round_name, {})[part] = metrics(
                split[part]['y'], np.argmax(probs, axis=1))

    correction_rows = []
    for part in ('train', 'feedback', 'test'):
        if 'B1' in all_probs and methods.get('E0') is not None:
            prev = methods['E0'][part]
            curr = np.argmax(all_probs['B1'][part], axis=1)
            err = prev != split[part]['y']
            corrected = int(np.sum(err & (curr == split[part]['y'])))
            new_errors = int(np.sum((~err) & (curr != split[part]['y'])))
            correction_rows.append({'fold': fold + 1, 'partition': part,
                                    'comparison': 'B1_vs_B0',
                                    'prior_errors': int(err.sum()),
                                    'prior_correct': int((~err).sum()),
                                    'corrected': corrected,
                                    'new_errors': new_errors,
                                    'denominator': int(err.sum()),
                                    'correction_rate': float(corrected / err.sum())
                                    if err.sum() else None,
                                    'new_error_rate': float(new_errors / (~err).sum())
                                    if (~err).sum() else None,
                                    'net_correct_change': corrected - new_errors,
                                    'net_correct_change_rate': float((corrected - new_errors)
                                                                    / len(err)) if len(err) else None})
        if 'B2' in all_probs and methods.get('E3') is not None:
            prev = methods['E3'][part]
            curr = np.argmax(all_probs['B2'][part], axis=1)
            err = prev != split[part]['y']
            corrected = int(np.sum(err & (curr == split[part]['y'])))
            new_errors = int(np.sum((~err) & (curr != split[part]['y'])))
            correction_rows.append({'fold': fold + 1, 'partition': part,
                                    'comparison': 'B2_vs_E3',
                                    'prior_errors': int(err.sum()),
                                    'prior_correct': int((~err).sum()),
                                    'corrected': corrected,
                                    'new_errors': new_errors,
                                    'denominator': int(err.sum()),
                                    'correction_rate': float(corrected / err.sum())
                                    if err.sum() else None,
                                    'new_error_rate': float(new_errors / (~err).sum())
                                    if (~err).sum() else None,
                                    'net_correct_change': corrected - new_errors,
                                    'net_correct_change_rate': float((corrected - new_errors)
                                                                    / len(err)) if len(err) else None})

    prediction_rows = _prediction_rows(fold, split, all_probs, methods)
    _save_predictions(weights_dir / 'predictions.npz',
                      {part: split[part]['uids'] for part in ('train', 'feedback', 'test')},
                      {part: split[part]['y'] for part in ('train', 'feedback', 'test')},
                      all_probs, methods)
    atomic_csv(report_dir / 'metrics.csv', metric_rows)
    atomic_csv(report_dir / 'correction_rates.csv', correction_rows)
    atomic_csv(report_dir / 'predictions.csv', prediction_rows)
    atomic_csv(report_dir / 'weight_diagnostics.csv', diag)
    _write_sample_weight_rows(report_dir / 'sample_weights.csv', fold, split,
                              weight_vectors)
    for round_name, history in histories.items():
        atomic_csv(report_dir / f'{round_name}_history.csv', history)

    # Build per-fold overlap/divergence counts without using metric-based choices.
    disagreement = {}
    for i, left in enumerate(('B0', 'B1', 'B2')):
        if left not in all_probs:
            continue
        for right in ('B0', 'B1', 'B2')[i+1:]:
            if right in all_probs:
                disagreement[f'{left}_vs_{right}'] = {
                    part: float(np.mean(np.argmax(all_probs[left][part], axis=1)
                                        != np.argmax(all_probs[right][part], axis=1)))
                    for part in ('train', 'feedback', 'test')}

    final_manifest = {
        'status': 'complete', 'identity': identity_base,
        'split_manifest': str(input_dir / 'split_manifest.json'),
        'split_key': split_key, 'source_variant': 'wide_fre_band',
        'source_hashes': source_hashes,
        'model_input_provenance': {**base_inputs_prov, **target_input_provenance},
        'teacher_provenance': teacher_provenance,
        'teacher_checkpoint': str(teacher_checkpoint),
        'teacher_checkpoint_sha256': sha256_file(teacher_checkpoint),
        'teacher_train_error': eps0, 'teacher_alpha': alpha0,
        'learner_errors': errors, 'learner_alphas': alphas,
        'learner_manifests': learner_manifests,
        'resolved_student_model_config': student_cfg,
        'resolved_student_training_config': raw_config['students'],
        'resolved_teacher_config': teacher_config,
        'boost_status': boost_status_final,
        'learner_seeds': learner_seeds,
        'metrics': metrics_by_method,
        'ce_reuse': ce_provenance,
        'independent_ensemble_available': e2_available,
        'prediction_divergence': disagreement,
        'timing_seconds': time.monotonic() - started,
        'evaluated_target_after_training': True,
        'test_ea_policy': 'all unlabeled held-out subject trials; no labels used before final evaluation',
        'code_commit': os.environ.get('GIT_COMMIT', 'working-tree'),
        'runner_source_sha256': sha256_file(Path(__file__)),
    }
    atomic_json(fold_manifest_path, final_manifest)
    _update_reuse_manifest(run_id, final_manifest)

    # Completed fold metrics and provenance are sufficient for later readers;
    # remove bulky resume/model files after every prediction has been saved.
    if not smoke_epochs:
        for round_name in ('B1', 'B2'):
            round_dir = weights_dir / round_name
            for name in ('training_state.pt', 'checkpoint_final.pt'):
                (round_dir / name).unlink(missing_ok=True)
        for round_name, manifest in learner_manifests.items():
            atomic_json(weights_dir / round_name / 'completed_state.json', {
                'learner': round_name, 'identity': manifest['identity'],
                'model_sha256': manifest['model_sha256'],
                'final_epoch': manifest['final_epoch'],
                'weighted_error': manifest['weighted_error'],
                'weights_retained': False,
                'prediction_path': str(report_dir / 'predictions.npz')})
    _atomic_progress(progress_path, status='completed', fold=fold,
                     message='fold complete', run_id=run_id)
    print(f'[complete] S{fold+1:02d} epsilon0={eps0:.6f} '
          f'epsilon1={errors.get("B1")} epsilon2={errors.get("B2")} '
          f'status={boost_status_final}', flush=True)
    summarize_run(run_id)
    return final_manifest


def _holm_adjust(p_values):
    finite = [(name, float(p)) for name, p in p_values.items() if p is not None]
    ordered = sorted(finite, key=lambda item: item[1])
    adjusted = {}
    running = 0.0
    count = len(ordered)
    for index, (name, p_value) in enumerate(ordered):
        running = max(running, min(1.0, (count - index) * p_value))
        adjusted[name] = running
    return adjusted


def _paired_stats(differences, seed):
    from scipy.stats import wilcoxon
    differences = np.asarray(differences, dtype=np.float64)
    if len(differences) == 0:
        return {'n': 0, 'mean_pp': None, 'ci_low_pp': None, 'ci_high_pp': None,
                'wins': 0, 'ties': 0, 'losses': 0, 'wilcoxon_p': None}
    rng = np.random.default_rng(int(seed))
    samples = rng.choice(differences, size=(10000, len(differences)), replace=True)
    bootstrap = samples.mean(axis=1) * 100.0
    if np.all(np.abs(differences) < 1e-15):
        p_value = 1.0
    else:
        try:
            p_value = float(wilcoxon(differences, alternative='two-sided').pvalue)
        except ValueError:
            p_value = 1.0
    return {'n': len(differences), 'mean_pp': float(differences.mean() * 100.0),
            'ci_low_pp': float(np.quantile(bootstrap, 0.025)),
            'ci_high_pp': float(np.quantile(bootstrap, 0.975)),
            'wins': int(np.sum(differences > 1e-12)),
            'ties': int(np.sum(np.abs(differences) <= 1e-12)),
            'losses': int(np.sum(differences < -1e-12)),
            'wilcoxon_p': p_value}


def summarize_run(run_id: str) -> dict:
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    root = require_report_output(
        REPORTS_ROOT / 'loso' / 'adaboost' / run_id / 'run_summary.json').parent
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / '.summary.lock'
    with lock_path.open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        folds = {}
        for fold in range(9):
            path = root / 'folds' / f'S{fold+1:02d}' / 'fold_manifest.json'
            if not path.is_file():
                continue
            data = json.loads(path.read_text())
            if data.get('status') == 'complete':
                folds[fold + 1] = data
        methods_order = ['E0', 'E1', 'E2', 'E2_hard', 'E3', 'E4', 'B1', 'B2']
        metric_rows = []
        for subject, data in sorted(folds.items()):
            for method in methods_order:
                vals = data.get('metrics', {}).get(method, {}).get('test')
                if vals is None:
                    continue
                metric_rows.append({'subject': f'S{subject:02d}', 'fold': subject,
                                    'method': method,
                                    'accuracy_pct': float(vals['accuracy']) * 100.0,
                                    'balanced_accuracy_pct': float(vals['balanced_accuracy']) * 100.0,
                                    'kappa': float(vals['kappa']),
                                    'boost_status': data.get('boost_status')})
        atomic_csv(root / 'per_subject.csv', metric_rows)

        means = {}
        for method in methods_order:
            rows = [row for row in metric_rows if row['method'] == method]
            means[method] = {
                'n_folds': len(rows),
                'complete_nine_folds': len(rows) == 9,
                'accuracy_pct': float(np.mean([r['accuracy_pct'] for r in rows])) if rows else None,
                'balanced_accuracy_pct': float(np.mean([r['balanced_accuracy_pct'] for r in rows])) if rows else None,
                'kappa': float(np.mean([r['kappa'] for r in rows])) if rows else None,
            }

        primary_pairs = {'E4_minus_E0': ('E4', 'E0'), 'E4_minus_E2': ('E4', 'E2')}
        secondary_pairs = {'E4_minus_E2_hard': ('E4', 'E2_hard'),
                           'E4_minus_E3': ('E4', 'E3'), 'E4_minus_E1': ('E4', 'E1'),
                           'E3_minus_E0': ('E3', 'E0')}

        def comparison_stats(name, pair):
            left, right = pair
            by_subject = {}
            for subject, data in folds.items():
                lval = data.get('metrics', {}).get(left, {}).get('test', {}).get('accuracy')
                rval = data.get('metrics', {}).get(right, {}).get('test', {}).get('accuracy')
                if lval is not None and rval is not None:
                    by_subject[subject] = float(lval) - float(rval)
            result = _paired_stats(list(by_subject.values()), 666)
            return {'comparison': name, 'method_a': left, 'method_b': right,
                    'paired_subjects': sorted(by_subject), **result}

        primary = [comparison_stats(name, pair)
                   for name, pair in primary_pairs.items()]
        adjusted = _holm_adjust({row['comparison']: row['wilcoxon_p'] for row in primary})
        for row in primary:
            row['holm_p'] = adjusted.get(row['comparison'])
        secondary = [comparison_stats(name, pair)
                     for name, pair in secondary_pairs.items()]
        comparison_rows = primary + secondary
        atomic_csv(root / 'paired_comparisons.csv', comparison_rows)

        group_rows = [{'method': method, **summary}
                      for method, summary in means.items()]
        atomic_csv(root / 'group_summary.csv', group_rows)
        summary = {
            'run_id': run_id, 'protocol': METHOD, 'dataset': 'BNCI2014004',
            'session': 'session_3', 'experiment_seed': 666,
            'learner_seeds': {'B1': 666, 'B2': 667},
            'complete_folds': sorted(folds), 'folds_complete': len(folds),
            'folds_expected': 9,
            'new_teacher_fits': 0, 'new_ce_fits': 0,
            'new_student_fits': sum(len(d.get('learner_manifests', {})) for d in folds.values()),
            'learner_fits_by_fold': {f'S{s:02d}': list(d.get('learner_manifests', {}))
                                     for s, d in folds.items()},
            'mean_fold_elapsed_seconds': float(np.mean([
                d['timing_seconds'] for d in folds.values()
                if d.get('timing_seconds') is not None])) if folds else None,
            'metrics': means, 'primary_comparisons': primary,
            'secondary_comparisons': secondary,
            'reuse_policy': 'Teacher and CE results are reused after UID/config validation; '
                            'only missing predictions are inferred from existing checkpoints; '
                            'no CE or Teacher retraining.',
        }
        atomic_json(root / 'run_summary.json', summary)

        # Excel: per-subject target Accuracy (%) with the project comparison fills.
        workbook = openpyxl.Workbook()
        sheet = workbook.active
        sheet.title = 'Target Accuracy'
        sheet.sheet_view.showGridLines = False
        header = ['student', 'method'] + [f'S{s:02d}' for s in range(1, 10)] + ['Mean', 'n']
        sheet.append(header)
        score_map = {}
        for row in metric_rows:
            score_map[(row['method'], int(row['fold']))] = row['accuracy_pct']
        display_rows = [('MIRepNet', 'E0'), ('IFNet', 'E1'),
                        ('Teacher + 2 CE', 'E2'), ('Teacher + 2 CE', 'E2_hard'),
                        ('IFNet', 'B1'), ('IFNet', 'B2'),
                        ('MIRepNet + IFNet', 'E3'), ('MIRepNet + 2 IFNet', 'E4')]
        for student, method in display_rows:
            row = [student, method]
            values = [score_map.get((method, subject)) for subject in range(1, 10)]
            row.extend(values)
            present = [v for v in values if v is not None]
            row.extend([float(np.mean(present)) if present else None, len(present)])
            sheet.append(row)
        navy = PatternFill('solid', fgColor='1F4E78')
        white_bold = Font(color='FFFFFF', bold=True)
        for cell in sheet[1]:
            cell.fill = navy
            cell.font = white_bold
            cell.alignment = Alignment(horizontal='center', vertical='center')
        orange = PatternFill('solid', fgColor='FAC090')
        light_blue = PatternFill('solid', fgColor='93CDDD')
        red = PatternFill('solid', fgColor='FFC7CE')
        green = PatternFill('solid', fgColor='C6EFCE')
        yellow = PatternFill('solid', fgColor='FFF2CC')
        for row_idx, (student, method) in enumerate(display_rows, start=2):
            if method == 'E0':
                fill = orange
            elif method == 'E1':
                fill = light_blue
            else:
                fill = None
            for col_idx in range(1, len(header) + 1):
                cell = sheet.cell(row_idx, col_idx)
                cell.alignment = Alignment(horizontal='center', vertical='center')
                if fill is not None:
                    cell.fill = fill
            if method in {'B1', 'B2', 'E3', 'E4'}:
                for subject in range(1, 10):
                    value = score_map.get((method, subject))
                    teacher_score = score_map.get(('E0', subject))
                    ce_score = score_map.get(('E1', subject))
                    if value is None or teacher_score is None or ce_score is None:
                        continue
                    gt_teacher = value > teacher_score
                    gt_ce = value > ce_score
                    fill = red if gt_teacher and gt_ce else green if gt_teacher else \
                        yellow if gt_ce else None
                    if fill is not None:
                        sheet.cell(row_idx, subject + 2).fill = fill
        for row_idx in range(2, len(display_rows) + 2):
            for col_idx in range(3, 12):
                sheet.cell(row_idx, col_idx).number_format = '0.00'
            sheet.cell(row_idx, 12).number_format = '0.00'
        sheet.freeze_panes = 'C2'
        sheet.column_dimensions['A'].width = 16
        sheet.column_dimensions['B'].width = 28
        for col in range(3, 14):
            sheet.column_dimensions[get_column_letter(col)].width = 11

        legend_start = len(display_rows) + 4
        legend_rows = [
            ('', 'Comparison legend'),
            ('Yellow', 'Greater than matched IFNet CE only'),
            ('Green', 'Greater than MIRepNet only'),
            ('Red', 'Greater than both MIRepNet and matched IFNet CE'),
        ]
        legend_fills = [None, yellow, green, red]
        for offset, (label, meaning) in enumerate(legend_rows):
            row_idx = legend_start + offset
            sheet.cell(row_idx, 1, label)
            sheet.cell(row_idx, 2, meaning)
            for col_idx in (1, 2):
                sheet.cell(row_idx, col_idx).alignment = Alignment(
                    horizontal='left', vertical='center', wrap_text=True)
            if legend_fills[offset] is not None:
                sheet.cell(row_idx, 1).fill = legend_fills[offset]

        comparison_sheet = workbook.create_sheet('Paired Comparisons')
        comparison_sheet.sheet_view.showGridLines = False
        comp_header = ['Comparison', 'Paired N', 'Mean diff (pp)', '95% CI low (pp)',
                       '95% CI high (pp)', 'Wins', 'Ties', 'Losses', 'Wilcoxon p', 'Holm p']
        comparison_sheet.append(comp_header)
        for row in comparison_rows:
            comparison_sheet.append([row['comparison'], row['n'], row['mean_pp'],
                                     row['ci_low_pp'], row['ci_high_pp'], row['wins'],
                                     row['ties'], row['losses'], row['wilcoxon_p'],
                                     row.get('holm_p')])
        for cell in comparison_sheet[1]:
            cell.fill = navy
            cell.font = white_bold
            cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        for row in comparison_sheet.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(horizontal='center', vertical='center')
        for col in range(1, len(comp_header) + 1):
            comparison_sheet.column_dimensions[get_column_letter(col)].width = 19
        comparison_sheet.freeze_panes = 'A2'

        notes = workbook.create_sheet('Notes')
        notes.sheet_view.showGridLines = False
        note_lines = [
            ['Metric', 'Target Accuracy (%)'],
            ['Protocol', '9 LOSO target subjects; fold is the paired unit; experiment_seed=666.'],
            ['Student random streams', 'B1 seed=666; B2 seed=667. These are ensemble learner seeds, not outer repeated seeds.'],
            ['Teacher', 'Seven-source MIRepNet checkpoint reused by fold; no new teacher training.'],
            ['CE baselines', 'CE666/CE667 reused after UID and checkpoint checks; missing probabilities may be inferred. No CE retraining.'],
            ['E2', 'Mean of per-trial T=1 probability vectors from B0, CE666, CE667; E2_hard is an auxiliary equal hard vote.'],
            ['E3/E4', 'AdaBoost alpha-weighted hard voting; exact zero-margin ties use B0. Early stopping follows the frozen epsilon rules.'],
            ['Aggregation', 'Equal-weight mean over available target subjects; incomplete methods show n and are not labeled full 9-fold.'],
            ['Statistics', 'Subject paired bootstrap, 10,000 resamples, seed 666; paired two-sided Wilcoxon; Holm correction over two primary contrasts.'],
            ['Fill legend', 'Yellow: greater than IFNet CE; green: greater than MIRepNet; red: greater than both. Strict > comparisons.'],
            ['Method scope', 'E4−E2 includes both sample reweighting and AdaBoost voting weights; it does not isolate reweighting alone.'],
            ['Preprocessing', 'MIRepNet inputs use per-subject EA and IDW45; held-out-subject EA uses unlabeled trials only.'],
            ['Teacher adaptation', 'B0 is a previously trained seven-source teacher, not a learner trained in this AdaBoost round; this is a fixed-first-learner AdaBoost adaptation.'],
            ['Weighted CE adaptation', 'Weighted cross-entropy is a differentiable surrogate; it does not guarantee minimizing weighted classification error. Epsilon is measured on the full train split after epoch 100.'],
            ['Missing reference', 'A missing or incompatible CE control remains blank; no baseline model is retrained.'],
        ]
        for line in note_lines:
            notes.append(line)
        for cell in notes[1]:
            cell.fill = navy
            cell.font = white_bold
        notes.column_dimensions['A'].width = 26
        notes.column_dimensions['B'].width = 112
        for row in notes.iter_rows():
            for cell in row:
                cell.alignment = Alignment(vertical='top', wrap_text=True)
        xlsx = root / 'adaboost_loso_summary.xlsx'
        workbook.save(xlsx)
        atomic_csv(root / 'fold_summary.csv', [
            {'subject': f'S{s:02d}', 'boost_status': d.get('boost_status'),
             'epsilon0': d.get('teacher_train_error'),
             'epsilon1': d.get('learner_errors', {}).get('B1'),
             'epsilon2': d.get('learner_errors', {}).get('B2'),
             'learners_trained': ','.join(d.get('learner_manifests', {}).keys()),
             'elapsed_seconds': d.get('timing_seconds')}
            for s, d in sorted(folds.items())])
        markdown = [
            f'# AdaBoost LOSO report: {run_id}', '',
            'Target Accuracy is reported as percent; each of the nine LOSO subjects has equal weight.',
            'Teacher and CE references were reused; only missing predictions were inferred from saved checkpoints.',
            'B1 seed 666 and B2 seed 667 are learner random streams within one experiment seed 666.',
            '', '| Method | Target Accuracy (%) | Subjects |', '|---|---:|---:|']
        for method in methods_order:
            stat = means[method]
            value = '' if stat['accuracy_pct'] is None else f"{stat['accuracy_pct']:.2f}"
            markdown.append(f"| {method} | {value} | {stat['n_folds']}/9 |")
        markdown.extend(['', '## Paired comparisons', '',
                         '| Contrast | N | Mean difference (pp) | 95% CI (pp) | Wins/ties/losses | Wilcoxon p | Holm p |',
                         '|---|---:|---:|---:|---:|---:|---:|'])
        for row in comparison_rows:
            mean = '' if row['mean_pp'] is None else f"{row['mean_pp']:.2f}"
            ci = '' if row['ci_low_pp'] is None else f"[{row['ci_low_pp']:.2f}, {row['ci_high_pp']:.2f}]"
            wtl = f"{row['wins']}/{row['ties']}/{row['losses']}"
            p = '' if row['wilcoxon_p'] is None else f"{row['wilcoxon_p']:.4g}"
            hp = '' if row.get('holm_p') is None else f"{row['holm_p']:.4g}"
            markdown.append(f"| {row['comparison']} | {row['n']} | {mean} | {ci} | {wtl} | {p} | {hp} |")
        (root / 'report.md').write_text('\n'.join(markdown) + '\n')
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return summary


def _preflight(raw, config_sha, folds):
    spec, snapshot, source, source_hashes = _load_source(raw)
    student_cfg = small_baselines._config_for(
        'ifnet', 'BNCI2014004', spec['datasets']['BNCI2014004'])
    _validate_student_config(raw, student_cfg)
    rows = []
    input_cache_checked = False
    for fold in folds:
        feedback, split = protocol.split_fold(*source[:6], int(fold))
        split_key, input_dir, teacher_dir, result_base = _match_historical_fold(
            int(fold), feedback, split, source_hashes)
        teacher = protocol.validate_teacher(teacher_dir, split['train']['uids'],
                                            split['train']['y'])
        error = weighted_error(np.full(len(split['train']['y']),
                                       1.0 / len(split['train']['y'])),
                               split['train']['y'], np.argmax(teacher[0]['logits'], axis=1))
        if not input_cache_checked:
            adapter = get_adapter('ifnet', device=torch.device('cpu'), **student_cfg)
            student_parts, teacher_parts, input_provenance = _load_artifact_inputs(
                {'reuse': raw['reuse'], 'source_hashes': source_hashes,
                 'parts': ('train', 'feedback')}, split, adapter, {})
            historical_inputs = np.load(resolve_local_file(input_dir / 'student_inputs.npz'),
                                        allow_pickle=False)
            input_diff = {}
            for part in ('train', 'feedback'):
                candidate = np.asarray(historical_inputs[f'{part}_x'], dtype=np.float32)
                current = np.asarray(student_parts[part], dtype=np.float32)
                if current.shape != candidate.shape:
                    raise RuntimeError(f'artifact-loso {part} input shape differs from the CE source cache: '
                                       f'{current.shape} vs {candidate.shape}')
                max_abs = float(np.max(np.abs(current - candidate)))
                input_diff[part] = {'max_abs': max_abs,
                                     'mean_abs': float(np.mean(np.abs(current - candidate))),
                                     'atol': 1e-5, 'rtol': 1e-5}
                if not np.allclose(current, candidate, rtol=1e-5, atol=1e-5):
                    raise RuntimeError(f'artifact-loso {part} input differs from the CE source cache')
            print('[input_cache_match] artifact-loso inputs match historical fold inputs '
                  f'within float32 preprocessing tolerance: {json.dumps(input_diff)}',
                  flush=True)
            input_cache_checked = True
        ce = {}
        for seed in (666, 667):
            try:
                ce_dir = _ce_fold_dir(seed, int(fold), feedback)
            except FileNotFoundError as exc:
                ce[str(seed)] = {'complete': False, 'manifest': 'missing',
                                 'issue': str(exc)}
                continue
            manifest_path = ce_dir / 'manifest.json'
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text())
                ce[str(seed)] = {'complete': manifest.get('status') == 'complete'
                                 and manifest.get('final_epoch') == 100,
                                 'checkpoint': (ce_dir / 'checkpoint_final.pt').is_file(),
                                 'prediction': (ce_dir / 'predictions.npz').is_file(),
                                 'train_uid_sha256': manifest.get('train_uid_sha256')}
            else:
                ce[str(seed)] = {'complete': False, 'manifest': 'missing'}
        teacher_provenance = teacher[1]
        rows.append({'fold': int(fold), 'target_subject': fold + 1,
                     'feedback_subject': feedback + 1,
                     'train_count': len(split['train']['y']),
                     'feedback_count': len(split['feedback']['y']),
                     'target_count': len(split['test']['y']),
                     'split_key': split_key, 'teacher_path': str(teacher_dir),
                     'teacher_epsilon0': error,
                     'teacher_config': teacher_provenance.get('config'),
                     'teacher_train_subject_ids': teacher_provenance.get('train_subject_ids'),
                     'ce': ce})
    resolved = _resolved_run_config(raw)
    print(json.dumps({'config_sha256': config_sha,
                      'actual_resolved_config': resolved,
                      'method_mapping': {'E0': 'reused seven-source MIRepNet',
                                         'E1': 'reused CE learner seed 666',
                                         'E2': 'equal T=1 probability mean of B0, CE666, CE667',
                                         'E2_hard': 'equal hard vote of B0, CE666, CE667',
                                         'B1': 'IFNet weighted CE seed 666, 100 epochs',
                                         'B2': 'independent IFNet weighted CE seed 667, 100 epochs',
                                         'E3': 'AdaBoost hard-vote prefix B0+B1',
                                         'E4': 'AdaBoost hard-vote accepted prefix through B2'},
                      'teacher_new_training': 0, 'ce_new_training': 0,
                      'student_training_max': 2 * len(folds),
                      'shared_input_cache_checked': input_cache_checked,
                      'folds': rows}, indent=2, ensure_ascii=False), flush=True)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(CONFIG_PATH))
    parser.add_argument('--run-id', default=None)
    parser.add_argument('--folds', nargs='+', type=int, default=list(range(9)),
                        help='zero-based target folds; default all nine')
    parser.add_argument('--gpu', type=int, default=None)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--smoke-epochs', type=int, default=None,
                        help='train short B1/B2 rounds on train UIDs only; never reads target inputs')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--progress', default=None)
    parser.add_argument('--stop-file', default=None)
    args = parser.parse_args(argv)
    set_threads()
    raw, config_sha = _load_config(Path(args.config))
    if any(not 0 <= int(fold) < 9 for fold in args.folds):
        parser.error('--folds are zero-based indices from 0 through 8')
    if args.smoke_epochs is not None and not 1 <= args.smoke_epochs <= 3:
        parser.error('--smoke-epochs must be from 1 to 3')
    if args.gpu is None:
        device = torch.device('cpu')
    else:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable')
        if not 0 <= args.gpu < torch.cuda.device_count():
            raise ValueError(f'invalid physical CUDA device: {args.gpu}')
        torch.cuda.set_device(args.gpu)
        device = torch.device(f'cuda:{args.gpu}')
    if args.preflight:
        _preflight(raw, config_sha, args.folds)
        return 0

    run_id = args.run_id or (
        datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%SZ') + '_' + config_sha[:8])
    if not run_id.replace('_', '').isalnum():
        raise ValueError(f'invalid run_id: {run_id}')
    progress = Path(args.progress) if args.progress else None
    stop_file = Path(args.stop_file) if args.stop_file else None
    summary_path = require_report_output(REPORTS_ROOT / 'loso' / 'adaboost' / run_id
                                         / 'run_config.json')
    try:
        git_commit = subprocess.check_output(
            ['git', '-C', str(PROJECT_ROOT), 'rev-parse', 'HEAD'], text=True,
            stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.run(['git', '-C', str(PROJECT_ROOT), 'status', '--porcelain'],
                               text=True, capture_output=True, check=False).stdout.strip()
    except Exception:
        git_commit, dirty = 'unavailable', 'unknown'
    runner_source_sha = sha256_file(Path(__file__))
    if summary_path.exists():
        existing = json.loads(summary_path.read_text())
        if existing.get('config_sha256') != config_sha:
            raise RuntimeError(f'run_id {run_id} already belongs to another frozen config')
        if existing.get('runner_source_sha256') != runner_source_sha:
            prior_hash = existing.get('runner_source_sha256')
            if (run_id == LEGACY_EVAL_ONLY_RUN_ID
                    and prior_hash in EVAL_ONLY_MIGRATABLE_RUNNER_HASHES):
                history = existing.get('prior_runner_source_sha256s', [])
                if existing.get('prior_runner_source_sha256'):
                    history.append(existing['prior_runner_source_sha256'])
                if prior_hash not in history:
                    history.append(prior_hash)
                existing['prior_runner_source_sha256s'] = sorted(set(history))
                existing.pop('prior_runner_source_sha256', None)
                existing['runner_source_sha256'] = runner_source_sha
                existing['resume_identity_migration'] = (
                    'known diagnostic/evaluation-only revisions; optimizer, loss, input, '
                    'initialization and epoch schedule unchanged')
                atomic_json(summary_path, existing)
            else:
                raise RuntimeError(f'run_id {run_id} code identity changed; use a new run_id')
    else:
        atomic_json(summary_path, {'run_id': run_id, 'config': raw,
                                   'resolved_config': _resolved_run_config(raw),
                                   'config_sha256': config_sha,
                                   'runner_source_sha256': sha256_file(Path(__file__)),
                                   'created_at': datetime.now(timezone.utc).isoformat(),
                                   'code_commit': git_commit,
                                   'working_tree_dirty': bool(dirty)})
    for fold in args.folds:
        try:
            _run_fold(raw, config_sha, run_id, int(fold), device,
                      resume=args.resume, smoke_epochs=args.smoke_epochs,
                      progress_path=progress, stop_file=stop_file)
        except FoldPaused as exc:
            print(f'[paused] fold={int(fold)+1:02d}: {exc}', flush=True)
            return 75
        except Exception as exc:
            _atomic_progress(progress, status='failed', fold=int(fold),
                             message=f'{type(exc).__name__}: {exc}', run_id=run_id)
            raise
    if not args.smoke_epochs:
        summary = summarize_run(run_id)
        if len(summary['complete_folds']) == 9:
            print(f'[run-complete] {run_id} folds=9/9 '
                  f'new_student_fits={summary["new_student_fits"]}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())


