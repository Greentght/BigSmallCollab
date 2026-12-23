"""Run the fixed TSCSCD_EEG_ADAPTED_V1 BNCI2014004 LOSO experiment.

The runner uses the existing 9-fold split, seven-source Teachers, paired CE/KD
training tracks, and their complete source-sample probability dynamics. It
never uses feedback or target trials for training or CSH.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.nn import functional as F
import yaml

from collab import tscscd_eeg as method
from experiments.distill import run_sample_utility_adaptive_rl_loso as trainer
from experiments.distill import sample_utility_protocol as protocol
from experiments.finetune import run_loso_five_datasets as canonical
from experiments.storage import (DATA_CACHE_ROOT, REPORTS_ROOT, RESULTS_ROOT,
                                 WEIGHTS_ROOT, require_external_output,
                                 require_report_output, resolve_local_file)
from models import get_adapter


PROTOCOL_ID = 'tscscd_eeg_loso_seed666_v1'
CONFIG_PATH = ROOT / 'configs/experiments/loso/tscscd_eeg_loso_seed666.yaml'
BASE_CONFIG_PATH = ROOT / 'configs/experiments/loso/sample_utility_adaptive_rl_loso_pilot.yaml'
SOURCE_PROTOCOL_ID = 'sample_utility_c_metric_loso_seed666_v2'
SOURCE_RESULTS_ROOT = require_external_output(
    RESULTS_ROOT / 'distill' / SOURCE_PROTOCOL_ID)
SOURCE_CACHE_ROOT = require_external_output(
    DATA_CACHE_ROOT / SOURCE_PROTOCOL_ID)
SOURCE_WEIGHT_ROOT = require_external_output(
    WEIGHTS_ROOT / SOURCE_PROTOCOL_ID)
PILOT_CACHE_ROOT = require_external_output(
    DATA_CACHE_ROOT / protocol.PROTOCOL_ID)
PILOT_WEIGHT_ROOT = require_external_output(
    WEIGHTS_ROOT / protocol.PROTOCOL_ID)
PILOT_RESULT_ROOT = require_external_output(
    RESULTS_ROOT / 'distill' / protocol.PROTOCOL_ID)
RESULT_ROOT = require_external_output(RESULTS_ROOT / 'distill' / PROTOCOL_ID)
WEIGHT_ROOT = require_external_output(WEIGHTS_ROOT / PROTOCOL_ID)
# ``require_report_output`` intentionally accepts files rather than directories;
# each exported report is checked at its write boundary below.
REPORT_ROOT = REPORTS_ROOT / 'distill' / PROTOCOL_ID

REFERENCE_CONDITIONS = ('BASE_CE', 'DELAYED_KD_ALL')
ALL_CONDITIONS = method.CONDITIONS
SHUFFLE_SEED = 20261014
BOOTSTRAP_DRAWS = 10_000


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(CONFIG_PATH))
    parser.add_argument('--stage', choices=('prepare', 'smoke', 'train', 'evaluate', 'all'),
                        default='prepare')
    parser.add_argument('--folds', nargs='+', type=int, default=None,
                        help='zero-based target subject indices; default all nine')
    parser.add_argument('--conditions', nargs='+', choices=ALL_CONDITIONS, default=None)
    parser.add_argument('--gpu', type=int, default=None,
                        help='explicit CUDA index; omitted means CPU')
    parser.add_argument('--smoke-fold', type=int, default=0)
    parser.add_argument('--smoke-epochs', type=int, default=12)
    parser.add_argument('--resume', action='store_true')
    return parser.parse_args()


def device_for(gpu: int | None) -> torch.device:
    if gpu is None:
        return torch.device('cpu')
    if not torch.cuda.is_available():
        raise RuntimeError('--gpu requested but CUDA is unavailable in this environment')
    if gpu < 0 or gpu >= torch.cuda.device_count():
        raise ValueError(f'invalid CUDA index {gpu}')
    torch.cuda.set_device(gpu)
    return torch.device(f'cuda:{gpu}')


def _sha256_file(path: str | Path) -> str:
    source = Path(resolve_local_file(path))
    digest = hashlib.sha256()
    with source.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'),
                         default=str, allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _atomic_json(path: str | Path, value: Any) -> None:
    protocol.atomic_json(path, value)


def _atomic_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    protocol.atomic_csv(path, rows)


def _atomic_yaml(path: Path, value: Any) -> None:
    path = require_external_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.tmp-{os.getpid()}')
    serializable = json.loads(json.dumps(value, default=str))
    temp.write_text(yaml.safe_dump(serializable, sort_keys=False, allow_unicode=True))
    os.replace(temp, path)


def _read_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(resolve_local_file(path), allow_pickle=False) as archive:
        return {key: np.asarray(archive[key]) for key in archive.files}


def _config(path: str | Path) -> dict[str, Any]:
    value = Path(path)
    if not value.is_absolute():
        value = ROOT / value
    raw = yaml.safe_load(resolve_local_file(value).read_text())
    expected = {
        'protocol_id': PROTOCOL_ID,
        'dataset': 'BNCI2014004',
        'session': 'session_3',
        'seed': 666,
        'target_folds': 9,
        'teacher': 'mirepnet',
        'student': 'ifnet',
        'epochs': 100,
        'warmup_epochs': 10,
        'batch_size': 16,
        'lambda_kd': 0.5,
        'temperature': 2.0,
        'sigma1': 0.1,
        'sigma2': 0.6,
        'sigma3': 0.3,
        'shuffle_seed': SHUFFLE_SEED,
        'conditions': list(ALL_CONDITIONS),
    }
    for key, expected_value in expected.items():
        if raw.get(key) != expected_value:
            raise ValueError(f'config {key} must be {expected_value!r}, got {raw.get(key)!r}')
    if raw.get('precision') != 'fp32' or raw.get('amp') is not False:
        raise ValueError('the frozen EEG_v1 protocol requires FP32 without AMP')
    return raw


def _git_provenance() -> dict[str, Any]:
    def run(args):
        return subprocess.check_output(args, cwd=ROOT, text=True).strip()
    return {
        'commit_at_experiment_start': run(['git', 'rev-parse', 'HEAD']),
        'status_at_execution': run(['git', 'status', '--short']),
        'status_at_user_request': [
            '?? TSCSCD_EEG_Codex_prompt.md',
            '?? collab/same_view_augmentation.py',
            '?? configs/experiments/same_view_aug_delayed_kd_loso_seed666.yaml',
            '?? docs/loso_distillation_accuracy_3seed_colored.xlsx',
            '?? docs/prompt.txt',
            '?? experiments/distill/run_same_view_aug_delayed_kd_loso.py',
            '?? tests/test_same_view_aug_delayed_kd_loso.py',
        ],
        'published': False,
    }


def _runtime_info(device: torch.device) -> dict[str, Any]:
    import importlib.metadata

    packages = {}
    for name in ('numpy', 'scipy', 'scikit-learn', 'mne', 'pandas'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = 'not-installed'
    return {
        'python': sys.version.split()[0],
        'torch': str(torch.__version__),
        'torch_cuda': torch.version.cuda,
        'device': str(device),
        'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
        'packages': packages,
        'precision': 'float32',
        'amp': False,
    }


def _load_source(device: torch.device):
    base_resolved, spec, snapshot = protocol.load_resolved_config(BASE_CONFIG_PATH, device)
    source = protocol.load_data(spec, snapshot)
    return base_resolved, spec, snapshot, source


def _split_context(source, base_resolved: dict[str, Any], fold: int) -> dict[str, Any]:
    x, y, subjects, uids, local_uids, records = source[:6]
    if not 0 <= int(fold) < 9:
        raise ValueError(f'fold must be in [0,8], got {fold}')
    expected_feedback = (int(fold) + 1) % 9
    feedback_id = expected_feedback + 1
    prefix = f'target_{fold + 1:02d}_feedback_{feedback_id:02d}_seed_666_'
    candidates = sorted(path for path in (SOURCE_RESULTS_ROOT / 'folds').glob(prefix + '*')
                        if (path / 'split_manifest.json').is_file())
    if len(candidates) != 1:
        raise RuntimeError(f'expected one archived split manifest for fold {fold + 1}, '
                           f'found {len(candidates)} under {SOURCE_RESULTS_ROOT / "folds"}')
    old_result = candidates[0]
    manifest_path = old_result / 'split_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    key = old_result.name
    feedback = int(manifest.get('feedback_subject_index_zero_based', -1))
    if (manifest.get('target_subject_index_zero_based') != int(fold)
            or feedback != expected_feedback):
        raise RuntimeError(f'archived target/feedback identity differs from fixed LOSO fold: '
                           f'{manifest_path}')
    stored_split_sha = str(manifest.get('split_sha256', ''))
    if len(stored_split_sha) < 16 or not key.endswith(stored_split_sha[:16]):
        raise RuntimeError(f'archived split key and manifest hash disagree: {manifest_path}')
    old_pilot = protocol.fold_paths(fold, feedback, stored_split_sha)
    if old_pilot['key'] != key:
        raise RuntimeError(f'archived split hash does not reproduce its canonical key: {key}')
    dataset_uid_rows = [tuple(int(v) for v in row) for row in np.asarray(uids).tolist()]
    if len(set(dataset_uid_rows)) != len(dataset_uid_rows):
        raise RuntimeError('canonical dataset contains duplicate UIDs')
    dataset_position = {uid: index for index, uid in enumerate(dataset_uid_rows)}
    split = {}
    observed_parts: set[tuple[int, ...]] = set()
    for part in ('train', 'feedback', 'test'):
        part_uids = np.asarray(manifest['split_uids'][part], dtype=np.int64)
        part_labels = np.asarray(manifest['split_labels'][part], dtype=np.int64)
        part_rows = [tuple(int(v) for v in row) for row in part_uids.tolist()]
        if len(set(part_rows)) != len(part_rows) or observed_parts.intersection(part_rows):
            raise RuntimeError(f'archived split contains duplicate/overlapping {part} UIDs')
        observed_parts.update(part_rows)
        missing = [uid for uid in part_rows if uid not in dataset_position]
        if missing:
            raise RuntimeError(f'archived split {part} UID is absent from source data: {missing[0]}')
        indices = np.asarray([dataset_position[uid] for uid in part_rows], dtype=np.int64)
        if (part_labels.shape != (len(indices),)
                or not np.array_equal(np.asarray(y)[indices], part_labels)):
            raise RuntimeError(f'archived split {part} labels differ from canonical data')
        split[part] = {
            'x': np.asarray(x)[indices],
            'y': part_labels,
            'uids': part_uids,
            'local_uids': np.asarray(local_uids)[indices],
            'subjects': np.asarray(subjects)[indices],
            'records': [records[index] for index in indices.tolist()],
        }
    if observed_parts != set(dataset_uid_rows):
        raise RuntimeError('archived train/feedback/target UID manifest does not cover the dataset')
    expected_manifest = protocol.split_manifest(
        fold, feedback, split, source[8], base_resolved)
    _validate_manifest(manifest, expected_manifest, manifest_path)
    old_cache = SOURCE_CACHE_ROOT / 'folds' / key
    old_weights = SOURCE_WEIGHT_ROOT / 'folds' / key
    return {
        'fold': int(fold), 'feedback': int(feedback), 'split': split,
        'manifest': manifest, 'expected_manifest': expected_manifest, 'key': key,
        'archived_manifest_path': str(manifest_path),
        'pilot_paths': old_pilot,
        'source_results': old_result,
        'source_cache': old_cache,
        'source_weights': old_weights,
    }


def _validate_manifest(existing: dict[str, Any], expected: dict[str, Any], path: Path) -> None:
    # The archived split is authoritative. Historical config identity fields
    # were revised after this split was written, so bind by complete dataset,
    # class, UID, label and preprocessing identities rather than regenerating
    # a new artifact key from the current config hash.
    for section in (
        'protocol_id', 'dataset', 'seed', 'target_subject_index_zero_based',
        'target_subject_id', 'feedback_subject_index_zero_based',
        'feedback_subject_id', 'train_subject_ids', 'selected_session',
        'canonical_window_samples', 'class_mapping', 'source_hashes',
        'trial_manifest_sha256', 'preprocessing', 'split_counts',
        'split_uid_sha256', 'split_uids', 'split_labels',
    ):
        if existing.get(section) != expected.get(section):
            raise RuntimeError(f'{section} mismatch in archived split {path}')


def _load_input_teacher(context: dict[str, Any], device: torch.device):
    split, pilot_paths = context['split'], context['pilot_paths']
    input_path = pilot_paths['cache'] / 'student_inputs.npz'
    if not input_path.is_file():
        raise FileNotFoundError(f'expected reusable external IFNet input cache: {input_path}')
    inputs = _read_npz(input_path)
    for part in ('train', 'feedback'):
        if not np.array_equal(inputs[f'{part}_uids'], split[part]['uids']):
            raise RuntimeError(f'cached IFNet {part} UIDs mismatch: {input_path}')
        if not np.array_equal(inputs[f'{part}_y'], split[part]['y']):
            raise RuntimeError(f'cached IFNet {part} labels mismatch: {input_path}')
    if inputs['train_x'].shape[1:] != (6, 1000):
        raise RuntimeError(f'cached IFNet input shape mismatch: {inputs["train_x"].shape}')
    if not np.isfinite(inputs['train_x']).all():
        raise RuntimeError('cached source inputs contain NaN/Inf')

    teacher_bundle = protocol.validate_teacher(
        context['pilot_paths']['weights'], split['train']['uids'], split['train']['y'])
    if teacher_bundle is None:
        raise FileNotFoundError(f'missing seven-source Teacher artifacts: {pilot_paths["weights"]}')
    teacher_cache, teacher_provenance, teacher_payload = teacher_bundle
    teacher_path = pilot_paths['weights'] / 'teacher_final.pt'
    teacher_sha = _sha256_file(teacher_path)
    train_ids = sorted(np.unique(split['train']['subjects']).astype(int).tolist())
    target_id = int(np.unique(split['test']['subjects'])[0]) + 1
    feedback_id = int(np.unique(split['feedback']['subjects'])[0]) + 1
    expected_teacher = {
        'model': 'mirepnet',
        'seed': 666,
        'train_uid_sha256': protocol.hash_uids(split['train']['uids']),
        'train_subject_ids': train_ids,
        'target_subject_id': target_id,
        'feedback_subject_id': feedback_id,
    }
    for key, expected in expected_teacher.items():
        if teacher_provenance.get(key) != expected:
            raise RuntimeError(f'Teacher provenance {key} mismatch: '
                               f'{teacher_provenance.get(key)!r} != {expected!r}')
    source_teacher_prob_path = context['source_results'] / 'teacher_predictions.npz'
    source_teacher_prob = _read_npz(source_teacher_prob_path)
    if not np.array_equal(source_teacher_prob['train_uids'], split['train']['uids']):
        raise RuntimeError('saved Teacher probability UIDs differ from source training UIDs')
    if not np.array_equal(source_teacher_prob['train_y'], split['train']['y']):
        raise RuntimeError('saved Teacher probability labels differ from source labels')
    if source_teacher_prob['teacher_checkpoint_sha256'].item() != teacher_sha:
        raise RuntimeError('saved Teacher probabilities reference another checkpoint')
    raw_teacher_prob = torch.softmax(
        torch.as_tensor(teacher_cache['logits'], dtype=torch.float32), dim=1).numpy()
    if not np.allclose(source_teacher_prob['train_probabilities'], raw_teacher_prob,
                       rtol=1e-5, atol=1e-6):
        raise RuntimeError('saved Teacher probabilities differ from source Teacher logits')
    return {
        'inputs': inputs,
        'teacher_logits': np.asarray(teacher_cache['logits'], dtype=np.float32),
        'teacher_cache': teacher_cache,
        'teacher_provenance': teacher_provenance,
        'teacher_payload': teacher_payload,
        'teacher_checkpoint': str(teacher_path),
        'teacher_checkpoint_sha256': teacher_sha,
        'input_cache_path': str(input_path),
        'input_cache_sha256': _sha256_file(input_path),
        'teacher_probability_path': str(source_teacher_prob_path),
        'teacher_probability_sha256': _sha256_file(source_teacher_prob_path),
    }


def _load_warmup(context: dict[str, Any], base_resolved: dict[str, Any]):
    warmup_path = context['source_weights'] / 'warmup_epoch10.pt'
    if not warmup_path.is_file():
        raise FileNotFoundError(f'missing completed shared warm-up: {warmup_path}')
    warmup = torch.load(resolve_local_file(warmup_path), map_location='cpu')
    if int(warmup.get('epoch', -1)) != 10:
        raise RuntimeError(f'warm-up checkpoint is not epoch 10: {warmup_path}')
    if warmup.get('train_uid_sha256') != protocol.hash_uids(context['split']['train']['uids']):
        raise RuntimeError(f'warm-up source UID mismatch: {warmup_path}')
    historical_config_path = PILOT_RESULT_ROOT / 'resolved.yaml'
    historical_config = yaml.safe_load(historical_config_path.read_text())
    historical_sha = historical_config.get('resolved_config_sha256')
    if warmup.get('resolved_config_sha256') != historical_sha:
        raise RuntimeError(f'warm-up identity differs from archived source config: {warmup_path}')
    source_resolved = yaml.safe_load((SOURCE_RESULTS_ROOT / 'resolved.yaml').read_text())
    if source_resolved.get('base_resolved_config_sha256') != historical_sha:
        raise RuntimeError('source-track config identity does not match its shared warm-up')
    for field in ('batch_size', 'lambda_kd', 'temperature'):
        expected_value = {'batch_size': 16, 'lambda_kd': 0.5, 'temperature': 2.0}[field]
        actual_value = source_resolved.get('resolved_kd_settings', {}).get(field)
        if actual_value != expected_value:
            raise RuntimeError(f'archived source {field} differs from the fixed protocol')
    historical_student = historical_config.get('student_config', {})
    warmup_student = warmup.get('student_config', {})
    for field in ('batch_size', 'epochs', 'in_channels', 'lr', 'sample_rate',
                  'samples', 'use_filter_bank', 'weight_decay'):
        if (field in historical_student and field in warmup_student
                and historical_student[field] != warmup_student[field]):
            raise RuntimeError(f'warm-up {field} differs from archived student config')
        if (field in historical_student and field in base_resolved['student_config']
                and historical_student[field] != base_resolved['student_config'][field]):
            raise RuntimeError(f'archived/current effective student {field} differs')
    if (historical_config.get('execution', {}).get('precision') != 'fp32'
            or historical_config.get('execution', {}).get('amp') is not False):
        raise RuntimeError('archived reference precision differs from fixed FP32 protocol')
    replay_audit_path = context['source_results'] / 'warmup_replay_audit.json'
    replay_audit = json.loads(replay_audit_path.read_text())
    if replay_audit.get('complete_state_equal') is not True:
        raise RuntimeError(f'historical warm-up state equality was not established: {replay_audit_path}')
    return warmup, str(warmup_path), _sha256_file(warmup_path), replay_audit


def _load_training_schedule(context: dict[str, Any], warmup: dict[str, Any]):
    split = context['split']
    schedule = protocol.epoch_schedule(
        len(split['train']['uids']), trainer.BATCH_SIZE, trainer.TOTAL_EPOCHS, 666)
    schedule_sha = trainer._schedule_hash(schedule, split['train']['uids'])
    if schedule_sha != warmup.get('schedule_sha256'):
        raise RuntimeError(f'reconstructed training schedule differs: {context["key"]}')
    schedule_path = context['source_cache'] / 'train_schedule.npz'
    stored = _read_npz(schedule_path)
    flattened = np.concatenate([np.concatenate(epoch) for epoch in schedule])
    batch_offsets = [0]
    epoch_offsets = [0]
    uid_digest = hashlib.sha256()
    for epoch in schedule:
        for batch in epoch:
            batch_ids = np.asarray(batch, dtype=np.int64)
            batch_offsets.append(batch_offsets[-1] + len(batch_ids))
            uid_digest.update(np.asarray(split['train']['uids'][batch_ids],
                                         dtype=np.int64).tobytes())
        epoch_offsets.append(len(batch_offsets) - 1)
    if not np.array_equal(stored['indices'], flattened):
        raise RuntimeError('saved and regenerated minibatch schedules differ')
    if not np.array_equal(stored['batch_offsets'], np.asarray(batch_offsets, dtype=np.int64)):
        raise RuntimeError('saved and regenerated minibatch boundaries differ')
    if not np.array_equal(stored['epoch_offsets'], np.asarray(epoch_offsets, dtype=np.int64)):
        raise RuntimeError('saved and regenerated minibatch boundaries differ')
    if stored['uid_schedule_sha256'].item() != uid_digest.hexdigest():
        raise RuntimeError('saved UID schedule hash differs from regenerated schedule')
    return schedule, schedule_sha, schedule_path


def _read_epoch(path: Path, epoch: int, split: dict[str, Any]) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    data = _read_npz(path)
    if int(data['epoch'].item()) != epoch:
        raise RuntimeError(f'wrong epoch id in {path}')
    for part in ('train', 'feedback'):
        if not np.array_equal(data[f'{part}_uids'], split[part]['uids']):
            raise RuntimeError(f'{part} UID order/value mismatch in {path}')
        if not np.array_equal(data[f'{part}_y'], split[part]['y']):
            raise RuntimeError(f'{part} label mismatch in {path}')
        if not np.array_equal(data[f'{part}_subjects'], split[part]['subjects']):
            raise RuntimeError(f'{part} subject mismatch in {path}')
    return {
        'epoch': epoch,
        'uids': data['train_uids'],
        'y': data['train_y'],
        'probabilities': data['train_probabilities'],
        'feedback_uids': data['feedback_uids'],
        'feedback_probabilities': data['feedback_probabilities'],
    }


def _audit_control_track(context: dict[str, Any], condition: str):
    split, fold_dir = context['split'], context['source_results']
    cell = fold_dir / condition
    manifest_path = cell / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('status') != 'complete' or manifest.get('final_epoch') != 100:
        raise RuntimeError(f'incomplete reference condition {condition}: {manifest_path}')
    if manifest.get('train_uid_sha256') != protocol.hash_uids(split['train']['uids']):
        raise RuntimeError(f'{condition} was trained on another UID set')
    if manifest.get('warmup_state_sha256') != context['warmup']['warmup_state_sha256']:
        raise RuntimeError(f'{condition} did not share the audited warm-up state')
    if manifest.get('schedule_sha256') != context['schedule_sha256']:
        raise RuntimeError(f'{condition} used another minibatch schedule')
    final_path = cell / 'checkpoint_final.pt'
    final = torch.load(resolve_local_file(final_path), map_location='cpu')
    model_sha = trainer.state_hash(final['model'])
    if (final.get('final_epoch') != 100 or final.get('final_model_sha256') != model_sha
            or manifest.get('final_model_sha256') != model_sha):
        raise RuntimeError(f'{condition} final checkpoint identity mismatch')
    history = json.loads((cell / 'history.json').read_text())
    if len(history) != 90 or int(history[-1]['epoch']) != 100:
        raise RuntimeError(f'{condition} history does not cover epochs 11–100')
    archived_config_sha = context['warmup']['resolved_config_sha256']
    if manifest.get('resolved_config_sha256') != archived_config_sha:
        raise RuntimeError(f'{condition} resolved config differs from its warm-up')
    epochs = {}
    hashes = {}
    for epoch in range(11, 101):
        path = cell / 'prediction_dynamics' / f'epoch_{epoch:03d}.npz'
        capture = _read_epoch(path, epoch, split)
        probabilities = np.asarray(capture['probabilities'], dtype=np.float64)
        if probabilities.shape != (len(split['train']['y']), 2):
            raise RuntimeError(f'{condition} source probability shape mismatch at epoch {epoch}')
        if not np.isfinite(probabilities).all() or (probabilities < 0).any():
            raise RuntimeError(f'{condition} source probabilities contain NaN/Inf/negative values')
        if not np.allclose(probabilities.sum(axis=1), 1.0, rtol=1e-5, atol=1e-6):
            raise RuntimeError(f'{condition} source probabilities do not normalize at epoch {epoch}')
        epochs[epoch] = capture
        hashes[str(epoch)] = _sha256_file(path)
    return {
        'manifest': manifest,
        'final_checkpoint_sha256': _sha256_file(final_path),
        'final_model_sha256': model_sha,
        'history_sha256': _sha256_file(cell / 'history.json'),
        'epoch_probabilities': epochs,
        'epoch_file_sha256': hashes,
    }


def _runtime_fold_context(source, base_resolved, fold, device):
    context = _split_context(source, base_resolved, fold)
    _validate_manifest(
        json.loads(Path(context['archived_manifest_path']).read_text()),
        context['expected_manifest'], Path(context['archived_manifest_path']))
    warmup, warmup_path, warmup_sha, replay_audit = _load_warmup(context, base_resolved)
    context.update({'warmup': warmup, 'warmup_path': warmup_path,
                    'warmup_checkpoint_sha256': warmup_sha,
                    'archived_source_config_sha256': warmup['resolved_config_sha256'],
                    'warmup_replay_audit': replay_audit})
    schedule, schedule_sha, schedule_path = _load_training_schedule(context, warmup)
    context.update({'schedule': schedule, 'schedule_sha256': schedule_sha,
                    'schedule_path': schedule_path})
    data = _load_input_teacher(context, device)
    context.update(data)
    return context


def _assert_disjoint_fold(context: dict[str, Any]) -> None:
    split = context['split']
    parts = {name: {tuple(row) for row in split[name]['uids'].tolist()}
             for name in ('train', 'feedback', 'test')}
    for left, right in (('train', 'feedback'), ('train', 'test'), ('feedback', 'test')):
        if parts[left] & parts[right]:
            raise RuntimeError(f'{left}/{right} UIDs overlap in fold {context["key"]}')
    if set.union(*parts.values()) != {tuple(row) for row in context['source'][3].tolist()}:
        raise RuntimeError(f'fold {context["key"]} does not partition the selected source UIDs')


def _prepare(args, raw_config, device):
    base_resolved, spec, snapshot, source = _load_source(device)
    raw_config = dict(raw_config)
    folds = list(range(9)) if args.folds is None else list(args.folds)
    if sorted(set(folds)) != sorted(folds) or any(fold < 0 or fold > 8 for fold in folds):
        raise ValueError('--folds must be a unique list of zero-based IDs in [0,8]')
    # CSH and shuffle are defined for all nine source folds in this protocol.
    if folds != list(range(9)):
        raise ValueError('prepare must audit all nine folds before training')
    status = []
    all_scores, all_mapping, normalization, trajectory_hashes = [], [], {}, {}
    source_histories = {}
    for fold in folds:
        context = _runtime_fold_context(source, base_resolved, fold, device)
        context['source'] = source
        _assert_disjoint_fold(context)
        if len(np.unique(context['split']['train']['subjects'])) != 7:
            raise RuntimeError('each fold must contain exactly seven source training subjects')
        if context['manifest']['selected_session'] != 'session_3':
            raise RuntimeError('fold does not select session_3')
        if context['manifest']['class_mapping'] != {'left_hand': 0, 'right_hand': 1}:
            raise RuntimeError('unexpected class ID order')

        warmup_predictions = {}
        warmup_hashes = {}
        for epoch in range(0, 11):
            path = context['source_results'] / 'shared_warmup' / f'epoch_{epoch:03d}.npz'
            capture = _read_epoch(path, epoch, context['split'])
            warmup_predictions[epoch] = capture
            warmup_hashes[str(epoch)] = _sha256_file(path)

        track_audit = {}
        controls = {}
        for condition in REFERENCE_CONDITIONS:
            track = _audit_control_track(context, condition)
            controls[condition] = track
            track_audit[condition] = {
                'status': track['manifest']['status'],
                'final_epoch': track['manifest']['final_epoch'],
                'train_uid_sha256': track['manifest']['train_uid_sha256'],
                'warmup_state_sha256': track['manifest']['warmup_state_sha256'],
                'schedule_sha256': track['manifest']['schedule_sha256'],
                'final_checkpoint_sha256': track['final_checkpoint_sha256'],
                'final_model_sha256': track['final_model_sha256'],
                'history_sha256': track['history_sha256'],
                'epoch_probability_files': 90,
                'probability_epoch_range': [11, 100],
            }
        base_manifest = controls['BASE_CE']['manifest']
        kd_manifest = controls['DELAYED_KD_ALL']['manifest']
        if any(base_manifest[key] != kd_manifest[key] for key in
               ('train_uid_sha256', 'warmup_state_sha256', 'schedule_sha256')):
            raise RuntimeError('historical CE/KD references are not a matched pair')

        # Epoch 0 is audited above and deliberately excluded; 1–10 come from
        # the shared warm-up, and 11–100 from the two completed references.
        kd_track = {epoch: track for epoch, track in {
            **warmup_predictions,
            **controls['DELAYED_KD_ALL']['epoch_probabilities']}.items() if epoch != 0}
        ce_track = {epoch: track for epoch, track in {
            **warmup_predictions,
            **controls['BASE_CE']['epoch_probabilities']}.items() if epoch != 0}
        csh = method.compute_csh(context['split']['train']['uids'],
                                 context['split']['train']['y'], kd_track, ce_track)
        c_shuffle, mapping = method.shuffle_csh_within_source_class(
            context['split']['train']['uids'],
            context['split']['train']['subjects'], context['split']['train']['y'],
            csh['c_norm'], SHUFFLE_SEED + fold)
        if not np.array_equal(np.sort(csh['c_norm']), np.sort(c_shuffle)):
            raise RuntimeError('real and fixed-shuffle CSH margins differ')

        fold_result = RESULT_ROOT / 'folds' / context['key']
        require_external_output(fold_result).mkdir(parents=True, exist_ok=True)
        score_rows = []
        for index, uid in enumerate(context['split']['train']['uids']):
            score_rows.append({
                'fold': fold + 1,
                'target_subject_id': fold + 1,
                'feedback_subject_id': context['feedback'] + 1,
                'uid_subject_index': int(uid[0]),
                'uid_raw_trial_index': int(uid[1]),
                'source_subject_id': int(context['split']['train']['subjects'][index]) + 1,
                'label_id': int(context['split']['train']['y'][index]),
                'D': float(csh['D'][index]),
                'B': float(csh['B'][index]),
                'c_raw': float(csh['c_raw'][index]),
                'c_norm': float(csh['c_norm'][index]),
                'c_shuffle': float(c_shuffle[index]),
            })
        _atomic_csv(fold_result / 'c_train_scores.csv', score_rows)
        _atomic_json(fold_result / 'normalization.json', csh['normalization'])
        _atomic_csv(fold_result / 'shuffle_mapping.csv', mapping)
        _atomic_json(fold_result / 'split_manifest.json', context['manifest'])
        _atomic_json(fold_result / 'warmup_replay_audit.json', context['warmup_replay_audit'])

        for row in score_rows:
            row['fold_key'] = context['key']
            all_scores.append(row)
        for row in mapping:
            row = dict(row)
            row['fold'] = fold + 1
            row['fold_key'] = context['key']
            all_mapping.append(row)
        normalization[context['key']] = csh['normalization']
        trajectory_hashes[context['key']] = {
            'input_definition': 'ordinary softmax target-class probabilities, epochs 1..100',
            'KD_track': controls['DELAYED_KD_ALL']['epoch_file_sha256'],
            'CE_track': controls['BASE_CE']['epoch_file_sha256'],
            'shared_warmup': warmup_hashes,
            'c_train_scores_sha256': _sha256_file(fold_result / 'c_train_scores.csv'),
            'shuffle_mapping_sha256': _sha256_file(fold_result / 'shuffle_mapping.csv'),
        }
        source_histories[context['key']] = {
            'warmup': _read_npz(context['source_results'] / 'shared_warmup' / 'epoch_010.npz')['epoch'].item(),
            'CE': controls['BASE_CE']['manifest']['final_epoch'],
            'KD': controls['DELAYED_KD_ALL']['manifest']['final_epoch'],
        }
        status.append({
            'fold': fold + 1,
            'target_subject_id': fold + 1,
            'feedback_subject_id': context['feedback'] + 1,
            'train_subject_ids_one_based': [v + 1 for v in sorted(np.unique(
                context['split']['train']['subjects']).astype(int).tolist())],
            'train_uid_sha256': protocol.hash_uids(context['split']['train']['uids']),
            'feedback_uid_sha256': protocol.hash_uids(context['split']['feedback']['uids']),
            'target_uid_sha256': protocol.hash_uids(context['split']['test']['uids']),
            'n_train': int(len(context['split']['train']['y'])),
            'n_feedback': int(len(context['split']['feedback']['y'])),
            'n_target': int(len(context['split']['test']['y'])),
            'split_sha256': context['manifest']['split_sha256'],
            'archived_split_manifest': context['archived_manifest_path'],
            'archived_split_config_sha256': context['manifest'].get('resolved_config_sha256'),
            'current_effective_config_sha256': base_resolved['resolved_config_sha256'],
            'archived_source_config_sha256': context['archived_source_config_sha256'],
            'schedule_sha256': context['schedule_sha256'],
            'warmup_state_sha256': context['warmup']['warmup_state_sha256'],
            'teacher_checkpoint': context['teacher_checkpoint'],
            'teacher_checkpoint_sha256': context['teacher_checkpoint_sha256'],
            'teacher_provenance': context['teacher_provenance'],
            'input_cache': context['input_cache_path'],
            'input_cache_sha256': context['input_cache_sha256'],
            'references': track_audit,
            'probability_audit': {
                'warmup_epochs': [0, 10],
                'stage1_student_epochs': [11, 100],
                'all_probabilities_finite_normalized': True,
                'class_order': ['left_hand', 'right_hand'],
                'CSH_sum_epochs': [1, 100],
                'epoch0_excluded': True,
            },
            'csh': {
                'degenerate': csh['normalization']['degenerate'],
                'c_raw_min': csh['normalization']['c_raw_min'],
                'c_raw_max': csh['normalization']['c_raw_max'],
                'c_norm_min': float(csh['c_norm'].min()),
                'c_norm_max': float(csh['c_norm'].max()),
                'shuffle_seed': SHUFFLE_SEED + fold,
                'shuffle_status_counts': {
                    group_status: sum(1 for row in mapping if row['group_status'] == group_status)
                    for group_status in ('shuffled', 'constant_scores', 'insufficient_group_size')
                },
            },
        })
        print(f'[prepare-ok] {context["key"]} n_train={len(context["split"]["train"]["y"])} '
              f'CSH={csh["normalization"]["c_raw_min"]:.4g}..'
              f'{csh["normalization"]["c_raw_max"]:.4g}', flush=True)

    _atomic_csv(RESULT_ROOT / 'c_train_scores.csv', all_scores)
    _atomic_csv(RESULT_ROOT / 'shuffle_mapping.csv', all_mapping)
    _atomic_json(RESULT_ROOT / 'normalization.json', normalization)
    _atomic_json(RESULT_ROOT / 'trajectory_hashes.json', trajectory_hashes)
    _atomic_json(RESULT_ROOT / 'controls_reuse_audit.json', {
        'status': 'pass',
        'protocol_id': PROTOCOL_ID,
        'source_protocol_id': SOURCE_PROTOCOL_ID,
        'reused_reference_trajectories': 18,
        'reused_teachers': 9,
        'retrained_reference_trajectories': 0,
        'all_nine_folds': status,
        'warmup_comparison': 'shared epoch0–10 probability captures and complete-state hashes',
        'stage1_comparison': 'matching UID sets, class IDs, teacher source, schedule, warm-up, final checkpoints, histories, and epoch11–100 probabilities',
        'source_student_history_epochs': source_histories,
        'target_predictions_opened': False,
    })

    source_reference = {
        'protocol_id': protocol.PROTOCOL_ID,
        'dataset': 'BNCI2014004', 'session': 'session_3',
        'seed': 666, 'student': 'ifnet', 'teacher': 'mirepnet',
        'conditions': {'BASE_CE': 'pure CE after shared 10-epoch CE warm-up',
                       'DELAYED_KD_ALL': 'CE + all-sample logits KD after shared warm-up'},
        'teacher_config': base_resolved['teacher_config'],
        'student_config': base_resolved['student_config'],
        'lambda_kd': 0.5, 'temperature': 2.0, 'batch_size': 16,
        'target_fold_count': 9,
        'source_config_sha256': base_resolved['resolved_config_sha256'],
        'archived_source_config_sha256': next(
            row['archived_source_config_sha256'] for row in status),
        'archived_split_config_sha256': next(
            row['archived_split_config_sha256'] for row in status),
        'source_hashes': base_resolved['source_hashes'],
        'pretrained_checkpoint': base_resolved['pretrained_checkpoint'],
        'execution': _runtime_info(device),
        'git': _git_provenance(),
        'source_cache_roots': {
            'teacher_targets': str(PILOT_CACHE_ROOT),
            'IFNet_model_inputs': str(PILOT_CACHE_ROOT),
            'reference_tracks': str(SOURCE_RESULTS_ROOT),
            'shared_warmup_checkpoints': str(SOURCE_WEIGHT_ROOT),
        },
    }
    _atomic_json(RESULT_ROOT / 'provenance.json', source_reference)
    _atomic_yaml(RESULT_ROOT / 'config_resolved.yaml', {
        'experiment': raw_config,
        'base_resolved_config': base_resolved,
        'runtime': _runtime_info(device),
        'source_reuse': source_reference['conditions'],
        'budget': {
            'new_formal_trajectories': 54,
            'new_conditions_per_fold': 6,
            'folds': 9,
            'epochs_per_new_trajectory': 100,
            'reused_epochs_per_trajectory': 10,
            'new_optimization_epochs': 4860,
            'new_optimizer_steps': 332640,
            'smoke_steps': 840,
            'teacher_retrains': 0,
        },
    })
    spec_path = ROOT / 'docs/tscscd_eeg_implementation_spec.md'
    (RESULT_ROOT / 'implementation_spec.md').write_text(spec_path.read_text())
    _atomic_json(RESULT_ROOT / 'preflight_budget.json', {
        'new_formal_trajectories': 54,
        'conditions_per_fold': 6,
        'folds': 9,
        'recorded_epochs_per_trajectory': 100,
        'reused_shared_ce_warmup_epochs_per_trajectory': 10,
        'newly_optimized_epochs_per_trajectory': 90,
        'sum_train_batches_per_epoch_across_folds': 616,
        'new_optimizer_steps': 616 * 90 * 6,
        'smoke_fold': int(args.smoke_fold) + 1,
        'smoke_conditions': 6,
        'smoke_total_epochs': int(args.smoke_epochs),
        'smoke_new_optimizer_steps': int(args.smoke_epochs - 10) * 70 * 6,
        'historical_cpu_seconds_per_reference_epoch_median': 10.32,
        'formal_estimate_minutes_from_historical_cpu_epoch_median': round(
            4860 * 10.32 / 60.0, 2),
        'device_plan': str(device),
        'other_gpu_jobs_were_left_running': True,
    })
    return {'base_resolved': base_resolved, 'spec': spec,
            'snapshot': snapshot, 'source': source, 'folds': status}


def _read_fixed_scores(context: dict[str, Any]):
    path = RESULT_ROOT / 'folds' / context['key'] / 'c_train_scores.csv'
    if not path.is_file():
        raise FileNotFoundError(f'run prepare before training; missing fixed CSH: {path}')
    rows = list(csv.DictReader(path.open(newline='')))
    expected = context['split']['train']
    by_uid = {}
    for row in rows:
        uid = (int(row['uid_subject_index']), int(row['uid_raw_trial_index']))
        if uid in by_uid:
            raise RuntimeError(f'duplicate UID in fixed CSH table: {uid}')
        by_uid[uid] = row
    ordered = []
    for index, uid in enumerate(expected['uids'].tolist()):
        key = tuple(int(v) for v in uid)
        if key not in by_uid:
            raise RuntimeError(f'fixed CSH table lacks source UID {key}')
        row = by_uid[key]
        if int(row['label_id']) != int(expected['y'][index]):
            raise RuntimeError(f'fixed CSH label mismatch at source UID {key}')
        ordered.append(row)
    if len(ordered) != len(rows):
        raise RuntimeError('fixed CSH table contains non-training UIDs')
    real = np.asarray([float(row['c_norm']) for row in ordered], dtype=np.float32)
    shuffled = np.asarray([float(row['c_shuffle']) for row in ordered], dtype=np.float32)
    if (not np.isfinite(real).all() or not np.isfinite(shuffled).all()
            or (real < 0).any() or (real > 1).any()
            or (shuffled < 0).any() or (shuffled > 1).any()):
        raise RuntimeError('fixed CSH values must be finite and in [0,1]')
    if not np.array_equal(np.sort(real), np.sort(shuffled)):
        raise RuntimeError('fixed real/shuffled CSH margins differ')
    return real, shuffled, path, _sha256_file(path)


def _restore_rng(state: dict[str, Any], device: torch.device, fold: int) -> None:
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    if device.type == 'cuda':
        saved_cuda = state.get('torch_cuda')
        if saved_cuda is not None:
            torch.cuda.set_rng_state(saved_cuda, device)
        else:
            generator = torch.Generator(device=device)
            generator.manual_seed(666 + 10_000 * int(fold))
            torch.cuda.set_rng_state(generator.get_state(), device)


def _capture_rng(device: torch.device) -> dict[str, Any]:
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch_cpu': torch.get_rng_state(),
        'torch_cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
    }


def _run_fingerprint(context: dict[str, Any], condition: str,
                     csh_sha: str, shuffle_sha: str,
                     base_resolved: dict[str, Any], raw_config: dict[str, Any],
                     auxiliary_seed: int) -> str:
    return _sha256_json({
        'protocol_id': PROTOCOL_ID,
        'condition': condition,
        'fold_key': context['key'],
        'train_uid_sha256': protocol.hash_uids(context['split']['train']['uids']),
        'teacher_checkpoint_sha256': context['teacher_checkpoint_sha256'],
        'warmup_state_sha256': context['warmup']['warmup_state_sha256'],
        'schedule_sha256': context['schedule_sha256'],
        'c_train_scores_sha256': csh_sha,
        'shuffle_mapping_sha256': shuffle_sha,
        'resolved_base_config_sha256': base_resolved['resolved_config_sha256'],
        'experiment_config': raw_config,
        'auxiliary_seed': int(auxiliary_seed),
    })


def _condition_settings(condition: str) -> dict[str, Any]:
    if condition not in ALL_CONDITIONS:
        raise ValueError(f'unknown condition {condition!r}')
    return {
        'multihead': condition in method.MULTIHEAD_CONDITIONS,
        'ssc': condition in method.SSC_CONDITIONS,
        'learned_w': condition in method.LEARNABLE_W_CONDITIONS,
        'regularizer': condition in method.REGULARIZED_CONDITIONS,
        'csh_source': ('fixed_shuffled' if condition == 'CSH_SHUFFLE_FULL'
                       else 'fixed_real' if condition in method.SSC_CONDITIONS
                       else 'unused'),
    }


def _head_parameter_summary(bank: method.IFNetHeadBank) -> dict[str, Any]:
    backbone = sum(parameter.numel() for parameter in bank.backbone.parameters())
    auxiliary = sum(parameter.numel() for name, parameter in bank.named_parameters()
                    if not name.startswith('backbone.'))
    return {
        'backbone_parameters': int(backbone),
        'auxiliary_and_W_parameters': int(auxiliary),
        'total_trainable_parameters': int(sum(
            parameter.numel() for parameter in bank.parameters() if parameter.requires_grad)),
        'head_parameter_counts': {
            'shallow_auxiliary': (int(sum(p.numel() for p in bank.shallow_head.parameters()))
                                  if bank.shallow_head is not None else 0),
            'middle_auxiliary': (int(sum(p.numel() for p in bank.middle_head.parameters()))
                                 if bank.middle_head is not None else 0),
            'deep_original_IFNet_fc': int(sum(p.numel() for p in bank.backbone.fc.parameters())),
            'learned_W_v': int(bank.v.numel()) if bank.v is not None else 0,
        },
    }


def _read_ssc_summary(teacher_logits: np.ndarray, labels: np.ndarray,
                      scores: np.ndarray) -> dict[str, Any]:
    q = F.softmax(torch.as_tensor(teacher_logits, dtype=torch.float32) / 2.0, dim=1)
    corrected, diagnostics = method.ssc_correct_probabilities(
        q, torch.as_tensor(scores, dtype=torch.float32),
        torch.as_tensor(labels, dtype=torch.long))
    diagnostics.update({
        'corrected_probability_min': float(corrected.min()),
        'corrected_probability_max': float(corrected.max()),
        'corrected_row_sum_max_abs_error': float((corrected.sum(1) - 1.0).abs().max()),
    })
    return diagnostics


def _history_warmup(warmup: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for row in warmup['history']:
        result.append({
            'epoch': int(row['epoch']),
            'phase': 'shared_CE_warmup',
            'history_origin': 'reused_complete_epoch10_warmup_state',
            'loss': float(row['ce_loss']),
            'classification': float(row['ce_loss']),
            'ce_loss': float(row['ce_loss']),
            'kl_unweighted_loss': 0.0,
            'kl_weighted_loss': 0.0,
            'regularizer_shallow': 0.0,
            'regularizer_deep': 0.0,
            'lr_used': float(row['lr_used']),
            'lr_next': float(row['lr_next']),
        })
    if len(result) != 10 or [row['epoch'] for row in result] != list(range(1, 11)):
        raise RuntimeError('shared warm-up history does not contain CE epochs 1–10')
    return result


def _training_metrics_row(epoch: int, batch_sums: dict[str, float], seen: int,
                          history_probabilities: list[list[np.ndarray]],
                          history_raw_norm: list[list[float]],
                          history_eff_norm: list[list[float]],
                          history_weights: list[list[np.ndarray]],
                          labels: np.ndarray, bank: method.IFNetHeadBank,
                          scheduler: torch.optim.lr_scheduler.LRScheduler,
                          taps: dict[str, tuple[int, ...]], *,
                          gradient_checks: dict[str, float],
                          component: dict[str, Any]) -> dict[str, Any]:
    row = {'epoch': epoch, 'phase': 'method',
           'history_origin': 'new_TSC_EEG_ADAPTED_V1_training',
           'lr_used': float(batch_sums['lr_used']),
           'lr_next': float(scheduler.get_last_lr()[0]),
           'n_train': int(seen)}
    for key in ('loss', 'classification', 'ce', 'kl_unweighted', 'kl_weighted',
                'regularizer_shallow', 'regularizer_deep'):
        name = f'{key}_loss' if key in ('ce', 'kl_unweighted', 'kl_weighted') else key
        row[name] = float(batch_sums[key] / seen)
    names = ('shallow', 'middle', 'deep')[-len(history_weights):]
    for head_index, name in enumerate(names):
        weights = np.stack(history_weights[head_index], axis=0)
        row[f'W_{name}_mean'] = float(weights.mean())
        row[f'W_{name}_min'] = float(weights.min())
        row[f'W_{name}_max'] = float(weights.max())
        row[f'raw_logits_l2_{name}'] = float(np.mean(history_raw_norm[head_index]))
        row[f'effective_logits_l2_{name}'] = float(np.mean(history_eff_norm[head_index]))
        probabilities = np.concatenate(history_probabilities[head_index], axis=0)
        metrics = method.probability_metrics(labels, probabilities)
        row[f'train_accuracy_{name}'] = metrics['accuracy']
        row[f'train_balanced_accuracy_{name}'] = metrics['balanced_accuracy']
        row[f'train_ece_{name}'] = metrics['ece']
        row[f'train_entropy_{name}'] = metrics['mean_entropy']
    if bank.multihead:
        head_probs = [np.concatenate(items, axis=0) for items in history_probabilities]
        ensemble = np.mean(np.stack(head_probs, axis=0), axis=0)
        metrics = method.probability_metrics(labels, ensemble)
    else:
        metrics = method.probability_metrics(
            labels, np.concatenate(history_probabilities[0], axis=0))
    row.update({f'train_{key}_primary': value for key, value in metrics.items()})
    row['W_learned'] = bool(bank.learned_w)
    row['regularizer_enabled'] = bool(component['regularizer'])
    row['tap_shapes_json'] = json.dumps(taps, sort_keys=True)
    row['gradient_checks_json'] = json.dumps(gradient_checks, sort_keys=True)
    return row


def _train_condition(context: dict[str, Any], base_resolved: dict[str, Any],
                     raw_config: dict[str, Any], condition: str, device: torch.device,
                     *, total_epochs: int, resume: bool, smoke: bool = False) -> dict[str, Any]:
    component = _condition_settings(condition)
    fold, fold_key = context['fold'], context['key']
    if (not smoke and device.type == 'cuda'
            and context['warmup']['rng'].get('torch_cuda') is None):
        raise RuntimeError(
            'formal continuation must use CPU: the archived epoch-10 warm-up has no CUDA RNG state')
    result_fold = RESULT_ROOT / ('smoke' if smoke else 'folds') / fold_key
    cell = result_fold / condition
    weight_cell = WEIGHT_ROOT / ('smoke' if smoke else 'folds') / fold_key / condition
    require_external_output(cell).mkdir(parents=True, exist_ok=True)
    require_external_output(weight_cell).mkdir(parents=True, exist_ok=True)
    real_c, shuffled_c, c_path, c_sha = _read_fixed_scores(context)
    used_c = shuffled_c if condition == 'CSH_SHUFFLE_FULL' else real_c
    mapping_path = RESULT_ROOT / 'folds' / fold_key / 'shuffle_mapping.csv'
    if not mapping_path.is_file():
        raise FileNotFoundError(f'missing fixed CSH shuffle map: {mapping_path}')
    mapping_sha = _sha256_file(mapping_path)
    auxiliary_seed = 666_000 + 100 * fold
    fingerprint = _run_fingerprint(
        context, condition, c_sha, mapping_sha, base_resolved,
        raw_config, auxiliary_seed)
    manifest_path = cell / 'manifest.json'
    final_path = weight_cell / 'final.pt'
    resume_path = weight_cell / 'training_state.pt'
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text())
        if (existing.get('run_fingerprint') == fingerprint
                and int(existing.get('final_epoch', -1)) == int(total_epochs)
                and ((not smoke and existing.get('status') == 'complete' and final_path.is_file())
                     or (smoke and existing.get('status') == 'smoke_complete'))):
            if resume_path.exists():
                resume_path.unlink()
            return existing
        raise RuntimeError(f'output namespace already contains another or incomplete run: {cell}')

    adapter = get_adapter('ifnet', device=device, **base_resolved['student_config'])
    backbone = adapter.build(2)
    backbone.load_state_dict(context['warmup']['model'], strict=True)
    bank = method.IFNetHeadBank(
        backbone, 2, multihead=component['multihead'],
        learned_w=component['learned_w'], auxiliary_seed=auxiliary_seed)
    optimizer, scheduler = method.optimizer_from_warmup(bank, context['warmup'])
    optimizer_param_ids = {id(parameter) for group in optimizer.param_groups
                           for parameter in group['params']}
    missing_params = [name for name, parameter in bank.named_parameters()
                      if parameter.requires_grad and id(parameter) not in optimizer_param_ids]
    if missing_params:
        raise RuntimeError(f'new trainable parameters are absent from the optimizer: {missing_params}')
    if trainer.state_hash(context['warmup']['model']) != context['warmup']['warmup_state_sha256']:
        raise RuntimeError('warm-up model state hash mismatch before student construction')

    train_x = torch.as_tensor(context['inputs']['train_x'], dtype=torch.float32, device=device)
    train_y = torch.as_tensor(context['split']['train']['y'], dtype=torch.long, device=device)
    teacher_logits = torch.as_tensor(context['teacher_logits'], dtype=torch.float32, device=device)
    if tuple(teacher_logits.shape) != (len(train_y), 2) or not torch.isfinite(teacher_logits).all():
        raise RuntimeError('source Teacher logits have an invalid shape or non-finite values')
    used_c_tensor = torch.as_tensor(used_c, dtype=torch.float32, device=device)
    if len(used_c_tensor) != len(train_y):
        raise RuntimeError('fixed CSH lookup is not aligned with the source train UIDs')

    for epoch_schedule in context['schedule']:
        scheduled_indices = np.concatenate(epoch_schedule).astype(np.int64, copy=False)
        method.validate_training_partition(
            context['split']['train']['uids'],
            context['split']['feedback']['uids'],
            context['split']['test']['uids'],
            context['split']['train']['uids'][scheduled_indices])

    history = _history_warmup(context['warmup'])
    start_epoch_index = 10
    elapsed_offset = 0.0
    if resume_path.is_file():
        if not resume:
            raise RuntimeError(f'partial run exists; pass --resume to continue: {resume_path}')
        saved = torch.load(resolve_local_file(resume_path), map_location='cpu')
        if saved.get('run_fingerprint') != fingerprint:
            raise RuntimeError('resume fingerprint differs from fixed CSH/UID/Teacher/config')
        if (saved.get('c_train_scores_sha256') != c_sha
                or saved.get('shuffle_mapping_sha256') != mapping_sha):
            raise RuntimeError('resume state is detached from fixed CSH/shuffle mappings')
        bank.load_state_dict(saved['bank_state'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        history = saved['history']
        elapsed_offset = float(saved.get(
            'elapsed_seconds_total', history[-1].get('epoch_elapsed_sec', 0.0)))
        completed_epoch = int(saved['completed_epoch'])
        if completed_epoch < 10 or completed_epoch > total_epochs:
            raise RuntimeError(f'invalid completed epoch in resume state: {completed_epoch}')
        if len(history) != completed_epoch:
            raise RuntimeError('resume history length differs from saved epoch')
        start_epoch_index = completed_epoch
        _restore_rng(saved['rng'], device, fold)
    else:
        _restore_rng(context['warmup']['rng'], device, fold)

    if total_epochs < 11 or total_epochs > 100:
        raise ValueError('training epochs must include epoch 11 and not exceed 100')
    if len(context['schedule']) != 100:
        raise RuntimeError('the fixed source schedule must cover epochs 1–100')

    parameter_summary = _head_parameter_summary(bank)
    taps: dict[str, tuple[int, ...]] = {}
    gradient_checks: dict[str, float] = {}
    started = time.monotonic()
    for epoch_index in range(start_epoch_index, total_epochs):
        epoch_number = epoch_index + 1
        bank.train()
        sums = {key: 0.0 for key in (
            'loss', 'classification', 'ce', 'kl_unweighted', 'kl_weighted',
            'regularizer_shallow', 'regularizer_deep')}
        sums['lr_used'] = float(optimizer.param_groups[0]['lr'])
        seen = 0
        probabilities_by_head: list[list[np.ndarray]] = []
        raw_norm_by_head: list[list[float]] = []
        effective_norm_by_head: list[list[float]] = []
        weights_by_head: list[list[np.ndarray]] = []
        for batch_no, batch_ids in enumerate(context['schedule'][epoch_index]):
            batch_ids = np.asarray(batch_ids, dtype=np.int64)
            xb, yb = train_x[batch_ids], train_y[batch_ids]
            teacher_batch = teacher_logits[batch_ids]
            c_batch = used_c_tensor[batch_ids] if component['ssc'] else None
            optimizer.zero_grad(set_to_none=True)
            raw_logits = bank(xb)
            taps = dict(bank.tap_shapes)
            weights = bank.weights()
            loss, parts = method.tscscd_loss(
                raw_logits, yb, teacher_batch, c_batch,
                ssc=component['ssc'], temperature=float(raw_config['temperature']),
                lambda_kd=float(raw_config['lambda_kd']), sigma1=float(raw_config['sigma1']),
                weights=weights, use_regularizer=component['regularizer'],
                sigma2=float(raw_config['sigma2']), sigma3=float(raw_config['sigma3']))
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite loss at {fold_key}/{condition}/{epoch_number}')
            loss.backward()
            if not gradient_checks:
                required = {
                    'backbone_shallow': bank.backbone.stem.sconv.conv.weight,
                    'backbone_temporal': bank.backbone.stem.tconv[0].conv.weight,
                    'backbone_final_fc': bank.backbone.fc.weight,
                }
                if bank.multihead:
                    required.update({
                        'aux_shallow': bank.shallow_head.weight,
                        'aux_middle': bank.middle_head.weight,
                    })
                if bank.v is not None:
                    required['learned_W_v'] = bank.v
                for name, parameter in required.items():
                    if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                        raise RuntimeError(f'{name} has no finite gradient')
                    gradient_checks[name] = float(parameter.grad.detach().norm().cpu())
            for parameter in bank.parameters():
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError(f'non-finite gradient at {fold_key}/{condition}')
            optimizer.step()
            count = len(batch_ids)
            seen += count
            for key in sums:
                if key != 'lr_used':
                    sums[key] += float(parts[key].detach().cpu()) * count
            for head_index, (raw, effective) in enumerate(
                    zip(raw_logits, parts['effective_logits'])):
                while len(probabilities_by_head) <= head_index:
                    probabilities_by_head.append([])
                    raw_norm_by_head.append([])
                    effective_norm_by_head.append([])
                    weights_by_head.append([])
                probabilities_by_head[head_index].append(
                    torch.softmax(effective.detach(), dim=1).cpu().numpy())
                weights_by_head[head_index].append(
                    weights[head_index].detach().cpu().numpy().copy())
                raw_norm_by_head[head_index].append(
                    float(raw.detach().norm(dim=1).mean().cpu()))
                effective_norm_by_head[head_index].append(
                    float(effective.detach().norm(dim=1).mean().cpu()))
        scheduler.step()
        row = _training_metrics_row(
            epoch_number, sums, seen, probabilities_by_head,
            raw_norm_by_head, effective_norm_by_head, weights_by_head,
            context['split']['train']['y'], bank, scheduler, taps,
            gradient_checks=gradient_checks, component=component)
        row['epoch_elapsed_sec'] = elapsed_offset + time.monotonic() - started
        row['sigma1'] = float(raw_config['sigma1'])
        row['lambda_kd'] = float(raw_config['lambda_kd'])
        row['temperature'] = float(raw_config['temperature'])
        row['teacher_to_student_kl'] = True
        history.append(row)

        resume_payload = {
            'protocol_id': PROTOCOL_ID,
            'run_fingerprint': fingerprint,
            'condition': condition,
            'fold_key': fold_key,
            'completed_epoch': epoch_number,
            'elapsed_seconds_total': row['epoch_elapsed_sec'],
            'bank_state': trainer._to_cpu(bank.state_dict()),
            'optimizer': trainer._to_cpu(optimizer.state_dict()),
            'scheduler': trainer._to_cpu(scheduler.state_dict()),
            'rng': trainer._to_cpu(_capture_rng(device)),
            'history': history,
            'c_train_scores_sha256': c_sha,
            'shuffle_mapping_sha256': mapping_sha,
            'train_uid_sha256': protocol.hash_uids(context['split']['train']['uids']),
            'teacher_checkpoint_sha256': context['teacher_checkpoint_sha256'],
            'warmup_state_sha256': context['warmup']['warmup_state_sha256'],
            'schedule_sha256': context['schedule_sha256'],
        }
        protocol.atomic_torch(resume_path, resume_payload)
        _atomic_csv(cell / 'history.csv', history)
        print(f'[{"smoke" if smoke else "train"}] {fold_key} {condition} '
              f'epoch={epoch_number:03d}/{total_epochs} '
              f'loss={row["loss"]:.5f} ce={row["ce_loss"]:.5f} '
              f'kl={row["kl_unweighted_loss"]:.5f}', flush=True)

    final_payload = None
    if total_epochs == 100:
        final_payload = {
            'protocol_id': PROTOCOL_ID,
            'condition': condition,
            'fold_key': fold_key,
            'final_epoch': total_epochs,
            'run_fingerprint': fingerprint,
            'bank_state': trainer._to_cpu(bank.state_dict()),
            'backbone_state_sha256': trainer.state_hash(bank.backbone.state_dict()),
            'c_train_scores_sha256': c_sha,
            'shuffle_mapping_sha256': mapping_sha,
            'teacher_checkpoint_sha256': context['teacher_checkpoint_sha256'],
            'warmup_state_sha256': context['warmup']['warmup_state_sha256'],
            'train_uid_sha256': protocol.hash_uids(context['split']['train']['uids']),
            'schedule_sha256': context['schedule_sha256'],
            'parameter_summary': parameter_summary,
            'tap_shapes': taps,
            'gradient_checks': gradient_checks,
        }
        protocol.atomic_torch(final_path, final_payload)

    if component['ssc']:
        selected_scores = shuffled_c if condition == 'CSH_SHUFFLE_FULL' else real_c
        diagnostics = _read_ssc_summary(
            context['teacher_logits'], context['split']['train']['y'], selected_scores)
        _atomic_json(cell / 'ssc_diagnostics.json', diagnostics)
    else:
        diagnostics = None

    manifest = {
        'status': 'complete' if total_epochs == 100 else 'smoke_complete',
        'protocol_id': PROTOCOL_ID,
        'condition': condition,
        'fold_key': fold_key,
        'target_subject_id': fold + 1,
        'feedback_subject_id': context['feedback'] + 1,
        'train_subject_ids': [v + 1 for v in sorted(np.unique(
            context['split']['train']['subjects']).astype(int).tolist())],
        'final_epoch': total_epochs,
        'run_fingerprint': fingerprint,
        'c_train_scores_sha256': c_sha,
        'shuffle_mapping_sha256': mapping_sha,
        'teacher_checkpoint': context['teacher_checkpoint'],
        'teacher_checkpoint_sha256': context['teacher_checkpoint_sha256'],
        'teacher_provenance': context['teacher_provenance'],
        'input_cache': context['input_cache_path'],
        'input_cache_sha256': context['input_cache_sha256'],
        'train_uid_sha256': protocol.hash_uids(context['split']['train']['uids']),
        'warmup_checkpoint': context['warmup_path'],
        'warmup_checkpoint_sha256': context['warmup_checkpoint_sha256'],
        'warmup_state_sha256': context['warmup']['warmup_state_sha256'],
        'warmup_history_origin': 'reused complete epoch10 shared CE warm-up state',
        'schedule_sha256': context['schedule_sha256'],
        'component_mapping': component,
        'training_config': {
            'optimizer': 'AdamW', 'lr': float(base_resolved['student_config']['lr']),
            'weight_decay': float(base_resolved['student_config']['weight_decay']),
            'batch_size': 16, 'scheduler': 'CosineAnnealingLR(T_max=100), epoch_end',
            'precision': 'float32', 'amp': False,
            'lambda_kd': float(raw_config['lambda_kd']),
            'temperature': float(raw_config['temperature']),
            'sigma1': float(raw_config['sigma1']),
            'sigma2': float(raw_config['sigma2']),
            'sigma3': float(raw_config['sigma3']),
            'KL_direction': 'Teacher-to-Student: KL(q_target || softmax(z_eff/tau))',
            'KL_reduction': 'sum classes, mean batch',
            'T_squared': True,
        },
        'feature_taps': {
            'shallow': 'stem.sconv post-projection, before parallel temporal branches',
            'middle': 'stem.interFre fused temporal branches, before power pooling',
            'deep': 'IFNet.fc input pooled log-power feature; original fc head',
        },
        'feature_shapes': taps,
        'parameter_summary': parameter_summary,
        'gradient_checks': gradient_checks,
        'ssc_diagnostics': diagnostics,
        'target_data_used': False,
        'feedback_data_used_for_optimization': False,
        'final_checkpoint': str(final_path) if final_payload is not None else None,
        'final_checkpoint_sha256': _sha256_file(final_path) if final_payload is not None else None,
        'elapsed_seconds': elapsed_offset + time.monotonic() - started,
        'runtime': _runtime_info(device),
    }
    _atomic_csv(cell / 'history.csv', history)
    _atomic_json(manifest_path, manifest)
    if resume_path.exists():
        # Keep the last resume state until the completion manifest is durable.
        resume_path.unlink()
    return manifest


def _run_smoke(args, raw_config, device):
    if int(args.smoke_epochs) != 12:
        raise ValueError('the independent state-transition smoke is fixed at 12 total epochs')
    if not 0 <= int(args.smoke_fold) < 9:
        raise ValueError('--smoke-fold must be a zero-based index in [0,8]')
    base_resolved, spec, snapshot, source = _load_source(device)
    context = _runtime_fold_context(source, base_resolved, int(args.smoke_fold), device)
    context['source'] = source
    _assert_disjoint_fold(context)
    audit = json.loads((RESULT_ROOT / 'controls_reuse_audit.json').read_text())
    if audit.get('status') != 'pass':
        raise RuntimeError('prepare audit did not pass; smoke is not allowed')
    rows = []
    for condition in ALL_CONDITIONS:
        manifest = _train_condition(
            context, base_resolved, raw_config, condition, device,
            total_epochs=12, resume=args.resume, smoke=True)
        rows.append({
            'fold': int(args.smoke_fold) + 1,
            'condition': condition,
            'final_epoch': 12,
            'status': manifest['status'],
            'tap_shapes': json.dumps(manifest.get('feature_shapes'), sort_keys=True),
            'gradient_checks': json.dumps(manifest.get('gradient_checks'), sort_keys=True),
            'elapsed_seconds': manifest.get('elapsed_seconds'),
        })
    _atomic_csv(RESULT_ROOT / 'smoke_summary.csv', rows)
    smoke_seconds = float(sum(row.get('elapsed_seconds') or 0.0 for row in rows))
    smoke_steps = int((int(args.smoke_epochs) - 10)
                      * len(context['schedule'][10]) * len(ALL_CONDITIONS))
    steps_per_second = smoke_steps / smoke_seconds if smoke_seconds > 0 else None
    estimate_minutes = (332640 / steps_per_second / 60.0
                        if steps_per_second else None)
    budget_path = RESULT_ROOT / 'preflight_budget.json'
    budget = json.loads(budget_path.read_text())
    budget.update({
        'historical_cpu_seconds_per_reference_epoch_median': 10.32,
        'formal_estimate_minutes_from_historical_cpu_epoch_median': round(
            4860 * 10.32 / 60.0, 2),
        'smoke_measured_seconds': smoke_seconds,
        'smoke_measured_optimizer_steps': smoke_steps,
        'smoke_measured_steps_per_second': steps_per_second,
        'formal_estimate_minutes_from_gpu_smoke': estimate_minutes,
    })
    _atomic_json(budget_path, budget)
    _atomic_json(RESULT_ROOT / 'smoke_complete.json', {
        'status': 'pass', 'fold': int(args.smoke_fold) + 1,
        'total_epochs': 12, 'conditions': rows,
        'warmup_reused': True, 'formal_CSH_used': False,
        'target_data_used': False, 'formal_results_replaced': False,
        'measured_optimizer_steps': smoke_steps,
        'elapsed_seconds': smoke_seconds,
        'formal_estimate_minutes_from_gpu_smoke': estimate_minutes,
    })
    return rows


def _run_training(args, raw_config, device):
    if args.resume and args.folds is None and args.conditions is None:
        progress_path = RESULT_ROOT / 'training_progress.json'
        if (progress_path.is_file()
                and json.loads(progress_path.read_text()).get('complete_formal_matrix')):
            _load_formal_completion()
            audit = json.loads((RESULT_ROOT / 'controls_reuse_audit.json').read_text())
            return [
                json.loads((RESULT_ROOT / 'folds' / _split_key_from_audit(fold)
                            / condition / 'manifest.json').read_text())
                for fold in audit['all_nine_folds']
                for condition in ALL_CONDITIONS
            ]
    base_resolved, spec, snapshot, source = _load_source(device)
    folds = list(range(9)) if args.folds is None else list(args.folds)
    conditions = list(ALL_CONDITIONS) if args.conditions is None else list(args.conditions)
    if len(set(folds)) != len(folds) or any(f < 0 or f > 8 for f in folds):
        raise ValueError('--folds must be unique zero-based indices in [0,8]')
    if len(set(conditions)) != len(conditions):
        raise ValueError('--conditions must not contain duplicates')
    audit = json.loads((RESULT_ROOT / 'controls_reuse_audit.json').read_text())
    if audit.get('status') != 'pass' or audit.get('reused_reference_trajectories') != 18:
        raise RuntimeError('the fixed reference audit must pass before new training')
    training_execution = {
        'device': _runtime_info(device),
        'resume_requested': bool(args.resume),
        'warmup_device': 'cpu',
        'warmup_cuda_rng_state_present': False,
        'formal_rng_policy': (
            'run on CPU and restore the saved epoch-10 Python, NumPy and PyTorch CPU '
            'RNG states exactly; the warm-up has no CUDA RNG state'),
        'target_data_used': False,
        'start_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    _atomic_json(RESULT_ROOT / 'training_execution.json', training_execution)
    resolved_config_path = RESULT_ROOT / 'config_resolved.yaml'
    resolved_config = yaml.safe_load(resolved_config_path.read_text())
    resolved_config['formal_training_runtime'] = training_execution['device']
    resolved_config['formal_rng_policy'] = training_execution['formal_rng_policy']
    _atomic_yaml(resolved_config_path, resolved_config)
    budget_path = RESULT_ROOT / 'preflight_budget.json'
    budget = json.loads(budget_path.read_text())
    budget['formal_device'] = str(device)
    budget['formal_device_reason'] = training_execution['formal_rng_policy']
    _atomic_json(budget_path, budget)
    implementation_spec_path = ROOT / 'docs/tscscd_eeg_implementation_spec.md'
    external_spec_path = require_external_output(RESULT_ROOT / 'implementation_spec.md')
    external_spec_path.write_text(implementation_spec_path.read_text(encoding='utf-8'),
                                  encoding='utf-8')
    results = []
    requested_total = len(folds) * len(conditions)
    for fold in folds:
        context = _runtime_fold_context(source, base_resolved, fold, device)
        context['source'] = source
        _assert_disjoint_fold(context)
        for condition in conditions:
            results.append(_train_condition(
                context, base_resolved, raw_config, condition, device,
                total_epochs=100, resume=args.resume))
            _atomic_json(RESULT_ROOT / 'training_progress.json', {
                'status': 'running',
                'completed_or_skipped_runs': len(results),
                'total_requested_runs': requested_total,
                'requested_folds': [value + 1 for value in folds],
                'requested_conditions': conditions,
                'run_statuses': [row['status'] for row in results],
                'complete_formal_matrix': False,
            })
    complete = (len(folds) == 9 and set(conditions) == set(ALL_CONDITIONS)
                and all(row.get('status') == 'complete' and row.get('final_epoch') == 100
                        for row in results))
    _atomic_json(RESULT_ROOT / 'training_progress.json', {
        'completed_or_skipped_runs': len(results),
        'requested_folds': [fold + 1 for fold in folds],
        'requested_conditions': conditions,
        'run_statuses': [row['status'] for row in results],
        'complete_formal_matrix': complete,
    })
    return results


def _infer_new_condition(context: dict[str, Any], base_resolved: dict[str, Any],
                         condition: str, device: torch.device):
    component = _condition_settings(condition)
    checkpoint_path = WEIGHT_ROOT / 'folds' / context['key'] / condition / 'final.pt'
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    checkpoint = torch.load(resolve_local_file(checkpoint_path), map_location='cpu')
    if checkpoint.get('condition') != condition or checkpoint.get('final_epoch') != 100:
        raise RuntimeError(f'final Student checkpoint identity mismatch: {checkpoint_path}')
    adapter = get_adapter('ifnet', device=device, **base_resolved['student_config'])
    backbone = adapter.build(2)
    bank = method.IFNetHeadBank(
        backbone, 2, multihead=component['multihead'],
        learned_w=component['learned_w'],
        auxiliary_seed=666_000 + 100 * context['fold'])
    bank.load_state_dict(checkpoint['bank_state'], strict=True)
    bank.eval()
    target = context['split']['test']
    target_x = adapter.preprocess(target['x'])
    if not torch.isfinite(target_x).all():
        raise RuntimeError('final target input contains NaN/Inf')
    head_names = ('shallow', 'middle', 'deep') if component['multihead'] else ('deep',)
    output = {f'prob_{name}': [] for name in head_names}
    started = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(target_x), 64):
            raw_logits = bank(target_x[start:start + 64].to(device))
            weights = bank.weights()
            for index, name in enumerate(head_names):
                probs = torch.softmax(raw_logits[index] * weights[index].unsqueeze(0), dim=1)
                output[f'prob_{name}'].append(probs.cpu().numpy().astype(np.float32))
    inference_sec = time.perf_counter() - started
    for key in output:
        output[key] = np.concatenate(output[key], axis=0)
        if not np.isfinite(output[key]).all() or (output[key] < 0).any():
            raise RuntimeError(f'non-finite final target probabilities: {condition}/{key}')
        if not np.allclose(output[key].sum(axis=1), 1.0, atol=1e-6, rtol=1e-5):
            raise RuntimeError(f'final target probabilities do not normalize: {condition}/{key}')
    if component['multihead']:
        head_tensor = torch.as_tensor(np.stack(
            [output[f'prob_{name}'] for name in head_names], axis=0))
        output['prob_ensemble'] = method.ensemble_probabilities(head_tensor).numpy()
    else:
        output['prob_ensemble'] = output['prob_deep'].copy()
    output['prediction_role'] = 'equal_weight_probability_ensemble' if component['multihead'] else 'deep_single_head'
    output['head_names'] = list(head_names)
    output['inference_seconds'] = inference_sec
    output['parameter_summary'] = checkpoint['parameter_summary']
    output['feature_tap_shapes'] = checkpoint['tap_shapes']
    output['checkpoint_path'] = str(checkpoint_path)
    output['checkpoint_sha256'] = _sha256_file(checkpoint_path)
    return output


def _load_historical_predictions(context: dict[str, Any]):
    path = context['source_results'] / 'target_predictions.npz'
    data = _read_npz(path)
    target = context['split']['test']
    aligned = method.align_by_uid(
        data['target_uids'], target['uids'], y=data['target_y'],
        ce=data['ce_probabilities'], kd=data['kd_probabilities'])
    if not np.array_equal(aligned['y'], target['y']):
        raise RuntimeError(f'historical target labels differ from the fixed fold: {path}')
    for name, probabilities in (('BASE_CE', aligned['ce']),
                                ('DELAYED_KD_ALL', aligned['kd'])):
        if (probabilities.shape != (len(target['y']), 2)
                or not np.isfinite(probabilities).all()
                or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6, rtol=1e-5)):
            raise RuntimeError(f'historical target probabilities invalid for {name}: {path}')
    return {
        'BASE_CE': {'prob_deep': aligned['ce'], 'prob_ensemble': aligned['ce'],
                    'head_names': ['deep'], 'prediction_role': 'deep_single_head',
                    'source_path': str(path), 'source_sha256': _sha256_file(path)},
        'DELAYED_KD_ALL': {'prob_deep': aligned['kd'], 'prob_ensemble': aligned['kd'],
                           'head_names': ['deep'], 'prediction_role': 'deep_single_head',
                           'source_path': str(path), 'source_sha256': _sha256_file(path)},
    }


def _load_formal_completion() -> dict[str, Any]:
    progress_path = RESULT_ROOT / 'training_progress.json'
    if not progress_path.is_file():
        raise RuntimeError('formal training progress is absent; complete all 54 runs first')
    progress = json.loads(progress_path.read_text())
    if not progress.get('complete_formal_matrix'):
        raise RuntimeError('formal matrix is incomplete; target evaluation is withheld')
    for fold in range(9):
        audit_fold = json.loads((RESULT_ROOT / 'controls_reuse_audit.json').read_text())['all_nine_folds'][fold]
        context_key = _split_key_from_audit(audit_fold)
        for condition in ALL_CONDITIONS:
            manifest_path = RESULT_ROOT / 'folds' / context_key / condition / 'manifest.json'
            if not manifest_path.is_file():
                raise RuntimeError(f'missing completed formal condition manifest: {manifest_path}')
            manifest = json.loads(manifest_path.read_text())
            if manifest.get('status') != 'complete' or manifest.get('final_epoch') != 100:
                raise RuntimeError(f'formal condition incomplete; target evaluation is withheld: {manifest_path}')
    return progress


def _read_completed_evaluation() -> dict[str, Any] | None:
    marker_path = RESULT_ROOT / 'evaluation_complete.json'
    if not marker_path.is_file():
        return None
    marker = json.loads(marker_path.read_text())
    if (marker.get('status') != 'complete'
            or not marker.get('target_evaluation_started_after_all_54_training_runs')):
        raise RuntimeError(f'invalid evaluation completion marker: {marker_path}')
    summary_path = RESULT_ROOT / 'summary.json'
    required_external = (
        'metrics_by_subject.csv', 'paired_comparisons.csv', 'results.csv',
        'run_health.csv', 'prediction_class_counts.csv', 'inference_times.csv',
        'parameter_counts.csv', 'report.md',
    )
    required_report = ('metrics_by_subject.csv', 'paired_comparisons.csv',
                       'results.csv', 'summary.json', 'report.md')
    missing = [str(RESULT_ROOT / name) for name in required_external
               if not (RESULT_ROOT / name).is_file()]
    missing.extend(str(REPORT_ROOT / name) for name in required_report
                   if not (REPORT_ROOT / name).is_file())
    if not summary_path.is_file():
        missing.append(str(summary_path))
    if missing:
        raise RuntimeError(
            'evaluation is already marked complete, but retained reports are missing; '
            'refusing model inference or retraining: ' + ', '.join(missing))
    summary = json.loads(summary_path.read_text())
    if (summary.get('status') != 'complete'
            or summary.get('new_completed_student_runs') != marker.get('new_completed_runs')):
        raise RuntimeError(f'evaluation summary does not match its completion marker: {summary_path}')
    return summary


def _split_key_from_audit(row: dict[str, Any]) -> str:
    return f'target_{int(row["target_subject_id"]):02d}_feedback_{int(row["feedback_subject_id"]):02d}_seed_666_{row["split_sha256"][:16]}'


def _holm_adjust(pvalues: list[float]) -> list[float]:
    if not pvalues:
        return []
    order = np.argsort(np.asarray(pvalues, dtype=np.float64))
    adjusted = np.ones(len(pvalues), dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (len(pvalues) - rank) * float(pvalues[index])
        running = max(running, candidate)
        adjusted[index] = min(running, 1.0)
    return adjusted.tolist()


def _paired_stats(method_scores: np.ndarray, reference_scores: np.ndarray,
                  seed: int) -> dict[str, Any]:
    from scipy.stats import wilcoxon

    if method_scores.shape != reference_scores.shape or method_scores.ndim != 1:
        raise ValueError('paired scores must be one-dimensional and matched by subject')
    difference = method_scores - reference_scores
    win = int((difference > 0).sum())
    loss = int((difference < 0).sum())
    tie = int((difference == 0).sum())
    rng = np.random.default_rng(int(seed))
    sampled = rng.integers(0, len(difference), size=(BOOTSTRAP_DRAWS, len(difference)))
    bootstrap_means = difference[sampled].mean(axis=1) * 100.0
    mean_pp = float(difference.mean() * 100.0)
    try:
        pvalue = float(wilcoxon(difference, zero_method='wilcox',
                                alternative='two-sided', method='auto').pvalue)
    except ValueError:
        pvalue = 1.0
    return {
        'n_target_subjects': int(len(difference)),
        'mean_delta_pp': mean_pp,
        'bootstrap_95ci_low_pp': float(np.quantile(bootstrap_means, 0.025)),
        'bootstrap_95ci_high_pp': float(np.quantile(bootstrap_means, 0.975)),
        'win': win, 'tie': tie, 'loss': loss,
        'wilcoxon_p_raw': pvalue,
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'bootstrap_seed': int(seed),
    }


def _comparison_rows(primary_ba: dict[str, np.ndarray],
                     deep_ba: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    pairs = [
        ('primary', 'SSC_SSL_FULL', 'KD_MULTIHEAD', 'SSC_SSL_FULL - KD_MULTIHEAD'),
        ('secondary', 'SSC_SINGLE', 'KD_SINGLE_MATCHED', 'SSC_SINGLE - KD_SINGLE_MATCHED'),
        ('secondary', 'KD_MULTIHEAD', 'KD_SINGLE_MATCHED', 'KD_MULTIHEAD - KD_SINGLE_MATCHED'),
        ('secondary', 'SSC_SSL_FULL', 'SSC_MULTIHEAD_NO_REG', 'SSC_SSL_FULL - SSC_MULTIHEAD_NO_REG'),
        ('secondary', 'SSC_SSL_FULL', 'CSH_SHUFFLE_FULL', 'SSC_SSL_FULL - CSH_SHUFFLE_FULL'),
        ('secondary', 'SSC_SSL_FULL', 'BASE_CE', 'SSC_SSL_FULL - BASE_CE'),
        ('secondary', 'SSC_SSL_FULL', 'DELAYED_KD_ALL', 'SSC_SSL_FULL - DELAYED_KD_ALL'),
    ]
    for condition in ('KD_MULTIHEAD', 'SSC_MULTIHEAD_NO_REG',
                      'SSC_SSL_FULL', 'CSH_SHUFFLE_FULL'):
        pairs.append(('secondary', condition, f'{condition}__DEEP',
                      f'{condition} ensemble - deep head'))
    rows, secondary_indices, secondary_p = [], [], []
    for index, (role, method_name, reference_name, label) in enumerate(pairs):
        left = deep_ba[method_name] if method_name.endswith('__DEEP') else primary_ba[method_name]
        right = (deep_ba[reference_name.removesuffix('__DEEP')]
                 if reference_name.endswith('__DEEP') else primary_ba[reference_name])
        stats = _paired_stats(left, right, seed=666 + index)
        row = {
            'comparison_role': role,
            'comparison': label,
            'metric': 'Balanced Accuracy (%)',
            'method': method_name,
            'reference': reference_name,
            **stats,
            'wilcoxon_p_holm_secondary': None,
        }
        rows.append(row)
        if role == 'secondary':
            secondary_indices.append(len(rows) - 1)
            secondary_p.append(stats['wilcoxon_p_raw'])
    adjusted = _holm_adjust(secondary_p)
    for row_index, adjusted_p in zip(secondary_indices, adjusted):
        rows[row_index]['wilcoxon_p_holm_secondary'] = adjusted_p
    return rows


def _prediction_rows(context: dict[str, Any], condition: str,
                     prediction: dict[str, Any]):
    target = context['split']['test']
    subject_id = context['fold'] + 1
    component = _condition_settings(condition) if condition in ALL_CONDITIONS else {
        'multihead': False,
    }
    head_names = list(prediction['head_names'])
    probabilities = {name: prediction[f'prob_{name}'] for name in head_names}
    probabilities['ensemble'] = prediction['prob_ensemble']
    metrics_rows, counts_rows = [], []
    primary_name = 'ensemble' if component['multihead'] else 'deep'
    for name, probs in probabilities.items():
        if name == 'ensemble' and not component['multihead']:
            # The single-head ensemble is identical to the deep output; retain
            # both arrays, while recording one metric row for that prediction.
            continue
        metrics = method.probability_metrics(target['y'], probs)
        metrics_rows.append({
            'condition': condition,
            'target_subject_id': subject_id,
            'prediction_role': name,
            'is_primary_prediction': name == primary_name,
            'n_trials': int(len(target['y'])),
            'accuracy_pct': metrics['accuracy'] * 100.0,
            'balanced_accuracy_pct': metrics['balanced_accuracy'] * 100.0,
            'kappa': metrics['kappa'],
            'nll': metrics['nll'],
            'brier': metrics['brier'],
            'ece': metrics['ece'],
            'mean_confidence': metrics['mean_confidence'],
            'mean_entropy': metrics['mean_entropy'],
            'prediction_source': prediction.get('source_path', prediction.get('checkpoint_path')),
        })
        labels = probs.argmax(axis=1)
        for class_id in range(probs.shape[1]):
            counts_rows.append({
                'condition': condition,
                'target_subject_id': subject_id,
                'prediction_role': name,
                'class_id': class_id,
                'predicted_count': int(np.sum(labels == class_id)),
                'n_trials': int(len(labels)),
                'collapsed_to_one_class': len(np.unique(labels)) == 1,
            })
    return metrics_rows, counts_rows


def _atomic_report_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path = require_report_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    temporary = path.with_name(f'.{path.name}.tmp-{os.getpid()}')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _atomic_report_text(path: Path, content: str) -> None:
    path = require_report_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.tmp-{os.getpid()}')
    temporary.write_text(content, encoding='utf-8')
    os.replace(temporary, path)


def _results_rows(metrics: list[dict[str, Any]], primary_ba: dict[str, np.ndarray]):
    rows = []
    order = list(REFERENCE_CONDITIONS) + list(ALL_CONDITIONS)
    for condition in order:
        subset = [row for row in metrics
                  if row['condition'] == condition and row['is_primary_prediction']]
        by_subject = {int(row['target_subject_id']): row for row in subset}
        if set(by_subject) != set(range(1, 10)):
            raise RuntimeError(f'{condition} does not have one primary row for all nine subjects')
        ba = np.asarray([by_subject[sid]['balanced_accuracy_pct'] for sid in range(1, 10)])
        acc = np.asarray([by_subject[sid]['accuracy_pct'] for sid in range(1, 10)])
        kappa = np.asarray([by_subject[sid]['kappa'] for sid in range(1, 10)])
        ece = np.asarray([by_subject[sid]['ece'] for sid in range(1, 10)])
        nll = np.asarray([by_subject[sid]['nll'] for sid in range(1, 10)])
        row = {
            'student': 'IFNet',
            'method': condition,
            'primary_metric': 'Balanced Accuracy (%)',
            'balanced_accuracy_mean_pct': float(ba.mean()),
            'accuracy_mean_pct': float(acc.mean()),
            'kappa_mean': float(kappa.mean()),
            'ece_mean': float(ece.mean()),
            'nll_mean': float(nll.mean()),
            'n_target_subjects': 9,
            'prediction_aggregation': ('equal-weight mean of three head probabilities'
                                      if condition in method.MULTIHEAD_CONDITIONS
                                      else 'single deep head'),
        }
        for sid in range(1, 10):
            row[f'S{sid:02d}_BA_pct'] = float(by_subject[sid]['balanced_accuracy_pct'])
            row[f'S{sid:02d}_Accuracy_pct'] = float(by_subject[sid]['accuracy_pct'])
            row[f'S{sid:02d}_Kappa'] = float(by_subject[sid]['kappa'])
        rows.append(row)
    return rows


def _report_markdown(results_rows: list[dict[str, Any]],
                     comparisons: list[dict[str, Any]],
                     metrics: list[dict[str, Any]],
                     health_rows: list[dict[str, Any]],
                     reuse_audit: dict[str, Any], device: torch.device,
                     training_elapsed_seconds: float) -> str:
    result_lines = [
        '| Student | Method | Mean BA (%) | Mean Accuracy (%) | Mean Kappa | ' +
        ' | '.join(f'S{sid:02d} BA' for sid in range(1, 10)) + ' |',
        '|---|---:|---:|---:|---:|' + '---:|' * 9,
    ]
    for row in results_rows:
        result_lines.append(
            '| {student} | {method} | {balanced_accuracy_mean_pct:.2f} | '
            '{accuracy_mean_pct:.2f} | {kappa_mean:.3f} | '.format(**row)
            + ' | '.join(f'{row[f"S{sid:02d}_BA_pct"]:.2f}' for sid in range(1, 10))
            + ' |')
    comparison_lines = [
        '| Comparison | Mean BA difference (pp) | 95% paired bootstrap CI (pp) | W/T/L | p | Holm p |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for row in comparisons:
        holm = row.get('wilcoxon_p_holm_secondary')
        comparison_lines.append(
            f'| {row["comparison"]} | {row["mean_delta_pp"]:.2f} | '
            f'[{row["bootstrap_95ci_low_pp"]:.2f}, {row["bootstrap_95ci_high_pp"]:.2f}] | '
            f'{row["win"]}/{row["tie"]}/{row["loss"]} | '
            f'{row["wilcoxon_p_raw"]:.4f} | {holm:.4f} |' if holm is not None else
            f'| {row["comparison"]} | {row["mean_delta_pp"]:.2f} | '
            f'[{row["bootstrap_95ci_low_pp"]:.2f}, {row["bootstrap_95ci_high_pp"]:.2f}] | '
            f'{row["win"]}/{row["tie"]}/{row["loss"]} | '
            f'{row["wilcoxon_p_raw"]:.4f} | — |')
    primary = comparisons[0]
    collapsed = sum(1 for row in health_rows if row['collapsed_any_prediction_head'])
    new_completed = sum(
        1 for row in health_rows
        if row['condition'] not in REFERENCE_CONDITIONS and row['status'] == 'complete')
    execution_path = RESULT_ROOT / 'training_execution.json'
    training_execution = (json.loads(execution_path.read_text())
                          if execution_path.is_file() else {})
    formal_device = training_execution.get('device', {}).get('device', str(device))
    formal_gpu_arg = ' --gpu 2' if formal_device.startswith('cuda:2') else ''
    evaluation_gpu_arg = f' --gpu {device.index}' if device.type == 'cuda' else ''
    lines = [
        '# TSCSCD EEG LOSO result', '',
        'Protocol: `TSCSCD_EEG_ADAPTED_V1`, BNCI2014004 `session_3`, MIRepNet → IFNet, '
        'seed 666, nine held-out subjects. The primary metric is equal-subject mean '
        'Balanced Accuracy (%), with each Student checkpoint fixed at epoch 100.', '',
        '## Main result', '',
        f'The primary comparison `SSC_SSL_FULL - KD_MULTIHEAD` was '
        f'{primary["mean_delta_pp"]:+.2f} pp (95% paired subject bootstrap CI '
        f'{primary["bootstrap_95ci_low_pp"]:+.2f} to '
        f'{primary["bootstrap_95ci_high_pp"]:+.2f} pp; '
        f'Wilcoxon p={primary["wilcoxon_p_raw"]:.4f}; '
        f'W/T/L={primary["win"]}/{primary["tie"]}/{primary["loss"]}). '
        f'Across nine target subjects, the observed mean was '
        f'{"higher" if primary["mean_delta_pp"] > 0 else "not higher"} for the full method.', '',
        '## Per-subject results', '',
        *result_lines, '',
        '## Paired comparisons', '',
        'Differences are method minus reference. Confidence intervals resample the nine '
        'held-out subjects 10,000 times; secondary Wilcoxon p values use Holm correction. '
        'SciPy used its normal approximation for paired tests containing zero differences; '
        'with nine subjects, those p values are exploratory. '
        'The two historical references are included as pipeline comparisons, not pure '
        'component ablations.', '',
        *comparison_lines, '',
        '## Implementation and limits', '',
        '- Eighteen legal stage-one reference trajectories and nine seven-source Teachers '
        'passed split, UID, class-order, warm-up-state, schedule, checkpoint, history, and '
        'epoch 1–100 probability audits. Historical checkpoints and trajectories were read '
        'without modifying their directories.',
        '- CSH used ordinary softmax true-class probabilities from `DELAYED_KD_ALL` as p '
        'and `BASE_CE` as p′ over epochs 1–100. Each fold used source-train-only min–max '
        'normalization. Feedback and target trials did not enter these scores.',
        '- The source tracks and warm-up were originally run on CPU. Their epoch-10 checkpoint '
        'contains Python, NumPy and CPU PyTorch RNG states but no CUDA RNG state. Formal '
        f'continuations ran on `{formal_device}` in FP32 so those saved random streams could '
        'be restored exactly. All new conditions shared the same warm-up state, source order, '
        'minibatch schedule, and dropout stream.',
        '- The available paper abstract supports the broad CSH/SSC/SSL components. The '
        'publisher full text returned 403, no local full paper/supplement was present, and '
        'no author-verified source repository was found. EEG_v1 therefore follows the '
        'specified probability-transfer SSC, bounded diagonal W, averaged three-head loss, '
        'and Teacher-to-Student KL. It is an explicit EEG adaptation, not a claim of exact '
        'author-code reproduction.',
        '- The raw SSC target-probability transfer can be negative before correction. The '
        'fixed eps=1e-6 cap keeps KL inputs nonnegative; this cap and the omission of the '
        'non-target S′ blend are protocol adaptations. Real and shuffled CSH share the '
        'same raw score distribution, while clipping can change their applied delta distributions.',
        '- Nine folds use heavily overlapping source training subjects and only one random '
        'seed. Trials are not treated as independent replicates. The bootstrap and p values '
        'describe this fixed nine-subject run and do not establish broad effectiveness.',
        f'- The 54 new condition trajectories used {training_elapsed_seconds:,.1f} cumulative '
        f'active training seconds ({training_elapsed_seconds / 60:,.1f} minutes), summed from '
        'their manifests across resumes and excluding reused warm-up and idle time.',
        f'- Final health audit: {len(health_rows)} subject-condition runs, '
        f'{collapsed} runs had at least one prediction head collapsed to one class. '
        'Per-head class counts, parameter counts, inference times, calibration, and SSC '
        'risk/truncation statistics are saved in the adjacent CSV/JSON artifacts.', '',
        '## Reproduction commands', '',
        '```bash',
        'conda run -n mirepnet python experiments/distill/run_tscscd_eeg_loso.py --stage prepare --gpu 2',
        'conda run -n mirepnet python experiments/distill/run_tscscd_eeg_loso.py --stage smoke --gpu 2',
        f'conda run -n mirepnet python experiments/distill/run_tscscd_eeg_loso.py --stage train{formal_gpu_arg}',
        f'conda run -n mirepnet python experiments/distill/run_tscscd_eeg_loso.py --stage train --resume{formal_gpu_arg}',
        f'conda run -n mirepnet python experiments/distill/run_tscscd_eeg_loso.py --stage evaluate{evaluation_gpu_arg}',
        '```', '',
        f'Controls audit state: `{reuse_audit["status"]}`; reused '
        f'{reuse_audit["reused_reference_trajectories"]} reference trajectories and '
        f'{reuse_audit["reused_teachers"]} Teachers; new completed trajectories: '
        f'{new_completed}. No commit or push was made.',
    ]
    return '\n'.join(lines) + '\n'


def _evaluate(args, raw_config, device):
    completed_summary = _read_completed_evaluation()
    if completed_summary is not None:
        return completed_summary
    progress = _load_formal_completion()
    if not progress.get('complete_formal_matrix'):
        raise RuntimeError('target evaluation cannot begin before all 54 training runs complete')
    base_resolved, spec, snapshot, source = _load_source(device)
    metrics_rows: list[dict[str, Any]] = []
    counts_rows: list[dict[str, Any]] = []
    health_rows: list[dict[str, Any]] = []
    inference_rows: list[dict[str, Any]] = []
    param_rows: list[dict[str, Any]] = []
    primary_ba = {condition: [] for condition in (*REFERENCE_CONDITIONS, *ALL_CONDITIONS)}
    deep_ba = {condition: [] for condition in (*REFERENCE_CONDITIONS, *ALL_CONDITIONS)}

    for fold in range(9):
        context = _runtime_fold_context(source, base_resolved, fold, device)
        context['source'] = source
        _assert_disjoint_fold(context)
        target = context['split']['test']
        predictions = _load_historical_predictions(context)
        reuse_fold = RESULT_ROOT / 'folds' / context['key']
        protocol.atomic_npz(
            reuse_fold / 'reused_reference_predictions.npz',
            target_uids=target['uids'], target_y=target['y'],
            ce_probabilities=predictions['BASE_CE']['prob_deep'],
            kd_probabilities=predictions['DELAYED_KD_ALL']['prob_deep'])
        _atomic_json(reuse_fold / 'reused_reference_predictions.json', {
            'source_path': predictions['BASE_CE']['source_path'],
            'source_sha256': predictions['BASE_CE']['source_sha256'],
            'target_uid_sha256': protocol.hash_uids(target['uids']),
            'evaluation_epoch': 100,
            'opened_after_all_new_training_completed': True,
        })

        for condition in ALL_CONDITIONS:
            prediction = _infer_new_condition(context, base_resolved, condition, device)
            prediction_path = reuse_fold / condition / 'target_predictions.npz'
            arrays = {
                'target_uids': target['uids'],
                'target_y': target['y'],
                'head_names': np.asarray(prediction['head_names']),
                'prob_ensemble': prediction['prob_ensemble'],
                'pred_ensemble': prediction['prob_ensemble'].argmax(axis=1).astype(np.int64),
                'inference_seconds': np.asarray(prediction['inference_seconds'], dtype=np.float64),
                'final_epoch': np.asarray(100, dtype=np.int16),
                'checkpoint_sha256': np.asarray(prediction['checkpoint_sha256']),
            }
            for name in prediction['head_names']:
                arrays[f'prob_{name}'] = prediction[f'prob_{name}']
                arrays[f'pred_{name}'] = prediction[f'prob_{name}'].argmax(axis=1).astype(np.int64)
            protocol.atomic_npz(prediction_path, **arrays)
            prediction['source_path'] = str(prediction_path)
            prediction['source_sha256'] = _sha256_file(prediction_path)
            prediction['target_uid_sha256'] = protocol.hash_uids(target['uids'])
            predictions[condition] = prediction
            inference_rows.append({
                'fold': fold + 1, 'target_subject_id': fold + 1,
                'condition': condition,
                'inference_seconds': float(prediction['inference_seconds']),
                'checkpoint_sha256': prediction['checkpoint_sha256'],
                'target_prediction_sha256': prediction['source_sha256'],
            })
            for head_name, count in prediction['parameter_summary']['head_parameter_counts'].items():
                param_rows.append({
                    'fold': fold + 1, 'condition': condition,
                    'parameter_group': head_name, 'parameter_count': int(count),
                    'total_trainable_parameters': prediction['parameter_summary']['total_trainable_parameters'],
                })

        for condition in (*REFERENCE_CONDITIONS, *ALL_CONDITIONS):
            prediction = predictions[condition]
            fold_metrics, fold_counts = _prediction_rows(context, condition, prediction)
            metrics_rows.extend(fold_metrics)
            counts_rows.extend(fold_counts)
            primary_role = 'ensemble' if condition in method.MULTIHEAD_CONDITIONS else 'deep'
            primary_row = next(row for row in fold_metrics
                               if row['prediction_role'] == primary_role)
            deep_row = next(row for row in fold_metrics
                            if row['prediction_role'] == 'deep')
            primary_ba[condition].append(primary_row['balanced_accuracy_pct'] / 100.0)
            deep_ba[condition].append(deep_row['balanced_accuracy_pct'] / 100.0)
            selected_counts = [row for row in fold_counts
                               if row['prediction_role'] == primary_role]
            health_rows.append({
                'fold': fold + 1,
                'target_subject_id': fold + 1,
                'condition': condition,
                'status': 'complete',
                'final_epoch': 100,
                'finite_probabilities': True,
                'collapsed_any_prediction_head': any(
                    row['collapsed_to_one_class'] for row in fold_counts
                    if row['condition'] == condition),
                'primary_predicted_class_counts': {
                    str(row['class_id']): row['predicted_count'] for row in selected_counts},
                'prediction_source_sha256': prediction.get('source_sha256'),
            })
    primary_ba = {key: np.asarray(value, dtype=np.float64)
                  for key, value in primary_ba.items()}
    deep_ba = {key: np.asarray(value, dtype=np.float64)
               for key, value in deep_ba.items()}
    comparisons = _comparison_rows(primary_ba, deep_ba)
    results_rows = _results_rows(metrics_rows, primary_ba)
    run_count = sum(1 for row in health_rows
                    if row['condition'] in ALL_CONDITIONS and row['final_epoch'] == 100)
    if run_count != 54:
        raise RuntimeError(f'expected 54 new completed runs, evaluated {run_count}')
    formal_manifests = []
    for path in sorted((RESULT_ROOT / 'folds').glob('target_*/**/manifest.json')):
        manifest = json.loads(path.read_text())
        if manifest.get('condition') in ALL_CONDITIONS and manifest.get('status') == 'complete':
            if manifest.get('final_epoch') != 100:
                raise RuntimeError(f'non-final condition manifest found: {path}')
            formal_manifests.append(manifest)
    if len(formal_manifests) != 54:
        raise RuntimeError(f'expected 54 complete condition manifests, found {len(formal_manifests)}')
    training_elapsed_seconds = sum(float(row['elapsed_seconds']) for row in formal_manifests)

    for relative, rows in (
        ('metrics_by_subject.csv', metrics_rows),
        ('paired_comparisons.csv', comparisons),
        ('results.csv', results_rows),
        ('prediction_class_counts.csv', counts_rows),
        ('run_health.csv', health_rows),
        ('inference_times.csv', inference_rows),
        ('parameter_counts.csv', param_rows),
    ):
        _atomic_csv(RESULT_ROOT / relative, rows)
        _atomic_report_csv(REPORT_ROOT / relative, rows)

    reuse_audit = json.loads((RESULT_ROOT / 'controls_reuse_audit.json').read_text())
    report = _report_markdown(results_rows, comparisons, metrics_rows,
                              health_rows, reuse_audit, device, training_elapsed_seconds)
    (RESULT_ROOT / 'report.md').write_text(report, encoding='utf-8')
    _atomic_report_text(REPORT_ROOT / 'report.md', report)
    summary = {
        'protocol_id': PROTOCOL_ID,
        'status': 'complete',
        'new_completed_student_runs': run_count,
        'new_training_condition_elapsed_seconds': training_elapsed_seconds,
        'new_training_condition_elapsed_minutes': training_elapsed_seconds / 60,
        'reused_reference_student_runs': 18,
        'reused_teacher_folds': 9,
        'dataset': 'BNCI2014004',
        'session': 'session_3',
        'seed': 666,
        'primary_metric': 'Balanced Accuracy (%)',
        'primary_comparison': comparisons[0],
        'mean_metrics_by_method': results_rows,
        'target_data_used_only_after_training_complete': True,
        'device': _runtime_info(device),
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'reports_directory': str(REPORT_ROOT),
    }
    _atomic_json(RESULT_ROOT / 'summary.json', summary)
    report_summary_path = require_report_output(REPORT_ROOT / 'summary.json')
    report_summary_path.parent.mkdir(parents=True, exist_ok=True)
    report_summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False,
                                              allow_nan=False) + '\n', encoding='utf-8')
    _atomic_json(RESULT_ROOT / 'evaluation_complete.json', {
        'status': 'complete',
        'target_evaluation_started_after_all_54_training_runs': True,
        'n_subjects': 9,
        'new_completed_runs': run_count,
        'new_training_condition_elapsed_seconds': training_elapsed_seconds,
        'metrics_by_subject_rows': len(metrics_rows),
        'paired_comparisons': len(comparisons),
        'collapsed_condition_fold_count': sum(
            int(row['collapsed_any_prediction_head']) for row in health_rows),
        'no_target_based_method_or_checkpoint_selection': True,
    })
    return summary


def main() -> None:
    args = parse_args()
    raw_config = _config(args.config)
    device = device_for(args.gpu)
    if args.stage == 'prepare':
        if (RESULT_ROOT / 'controls_reuse_audit.json').exists():
            raise RuntimeError(
                f'prepare already completed at {RESULT_ROOT}; existing run artifacts are protected')
        _prepare(args, raw_config, device)
        print(f'[prepare-complete] results={RESULT_ROOT}', flush=True)
        return
    if args.stage == 'smoke':
        rows = _run_smoke(args, raw_config, device)
        print(f'[smoke-complete] conditions={len(rows)} epochs=12 target_data_used=false', flush=True)
        return
    if args.stage == 'train':
        smoke_path = RESULT_ROOT / 'smoke_complete.json'
        if not smoke_path.is_file() or json.loads(smoke_path.read_text()).get('status') != 'pass':
            raise RuntimeError('the required one-fold 12-epoch smoke must pass before formal training')
        rows = _run_training(args, raw_config, device)
        print(f'[training-finished] completed_or_skipped={len(rows)}', flush=True)
        return
    if args.stage == 'evaluate':
        summary = _evaluate(args, raw_config, device)
        print(f'[evaluation-complete] runs={summary["new_completed_student_runs"]} '
              f'reports={REPORT_ROOT}', flush=True)
        return
    if args.stage == 'all':
        if not (RESULT_ROOT / 'controls_reuse_audit.json').exists():
            _prepare(args, raw_config, device)
        if not (RESULT_ROOT / 'smoke_complete.json').exists():
            _run_smoke(args, raw_config, device)
        args.folds = None
        args.conditions = None
        _run_training(args, raw_config, device)
        summary = _evaluate(args, raw_config, device)
        print(f'[all-complete] runs={summary["new_completed_student_runs"]} '
              f'reports={REPORT_ROOT}', flush=True)
        return
    raise ValueError(f'unsupported stage {args.stage!r}')


if __name__ == '__main__':
    main()

