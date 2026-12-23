"""Persistent, user-controlled parallel queue for explicit distillation trials.

This module imports no training framework until a trial is submitted. The
manager may be stopped and restarted while its independent workers continue.
Only the worker's own child process is managed; external GPU jobs are never
signalled. Queue files contain reports/configuration, never model tensors.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

from experiments.storage import (
    PROJECT_DATA_ROOT, PROJECT_ROOT, REPORTS_ROOT, require_report_output,
)

DEFAULT_ROOT = REPORTS_ROOT / 'loso/distill/queue'
ACTIVE = {'starting', 'running', 'stopping'}
TERMINAL = {'completed', 'failed', 'paused', 'cancelled'}
RETIRED_QUEUE_KINDS = frozenset({
    'dml_ds_hfd_004', 'hfd_fewshot_004', 'hfd_loso_004', 'dml_cross_mcc_loso',
    'adaboost_loso', 'e2_ifnet_distill_boost_ensemble_v1',
    'sample_utility_adaptive_weight', 'afid_fewshot',
    'cbramod_channel_feature_alignment', 'student_aware_diffusion_prior_v1',
    'mcc_diffkd_loso_v1', 'neurogpt_mcc_diffkd_loso_v1',
    'mcc_diffkd_cbramod_loso_v1', 'cbramod_meanpool_mcc_diffkd_loso_v1',
    'mirepnet_t2s_allsets_v1', 'cbramod_t2s_full_feature_loso_v1',
    'cbramod_ifnet_trainable_adapter_loso_v2', 'cbramod_ifnet_dual_adapter_loso_v3',
    'adaboost_loso', 'e2_ifnet_distill_boost_ensemble_v1',
})


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    try:
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path, default=None):
    try:
        with Path(path).open(encoding='utf-8') as stream:
            return json.load(stream)
    except FileNotFoundError:
        return default


def resolve_training_python(preferred=None):
    """Resolve the project's training interpreter for a job assigned to GPU.

    Queue submissions may be created by a CPU-only shell. In that case prefer
    the active non-base Conda env, then the project's mirepnet env. The runner
    itself fails fast if this interpreter cannot access CUDA.
    """
    candidates = []
    override = os.environ.get('BIGSMALLCOLLAB_TRAIN_PYTHON')
    if override:
        candidates.append(override)
    conda_prefix = os.environ.get('CONDA_PREFIX')
    if conda_prefix and Path(conda_prefix).parent.name == 'envs':
        candidates.append(str(Path(conda_prefix) / 'bin' / 'python'))
    executable = Path(sys.executable).resolve()
    for ancestor in executable.parents:
        candidates.append(str(ancestor / 'envs' / 'mirepnet' / 'bin' / 'python'))
    candidates.append(sys.executable)
    if preferred:
        candidates.append(str(preferred))
    seen = set()
    for candidate in candidates:
        candidate = str(Path(candidate).expanduser())
        if candidate in seen:
            continue
        seen.add(candidate)
        if Path(candidate).is_file():
            return candidate
    raise RuntimeError(
        'no training Python interpreter found for this GPU queue; '
        'activate mirepnet or set BIGSMALLCOLLAB_TRAIN_PYTHON')


@contextmanager
def file_lock(path, blocking=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError as exc:
            raise RuntimeError(f'lock is already held: {path}') from exc
        # Closing releases the lock after the final inherited descriptor closes.
        # An explicit LOCK_UN here would release a runner child's inherited lock.
        yield stream


def process_identity(pid=None):
    """Linux boot ID + /proc start ticks prevent accepting a reused PID."""
    pid = os.getpid() if pid is None else int(pid)
    try:
        raw = Path(f'/proc/{pid}/stat').read_text()
        fields = raw[raw.rfind(')') + 2:].split()
        if fields[0] == 'Z':
            return None
        return {'pid': pid, 'start_ticks': fields[19],
                'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
    except (OSError, IndexError, ValueError):
        return None


def process_alive(identity):
    return bool(identity and process_identity(identity['pid']) == identity)


def worker_lock_held(store, job_id):
    try:
        with file_lock(store.job_dir(job_id) / 'worker.lock', blocking=False):
            return False
    except RuntimeError:
        return True


def descendant_of(pid, identity):
    if not process_alive(identity):
        return False
    target = int(identity['pid'])
    seen = set()
    try:
        while int(pid) > 1 and int(pid) not in seen:
            pid = int(pid)
            if pid == target:
                return True
            seen.add(pid)
            raw = Path(f'/proc/{pid}/stat').read_text()
            pid = int(raw[raw.rfind(')') + 2:].split()[1])
    except (OSError, IndexError, ValueError):
        pass
    return False


class QueueStore:
    def __init__(self, root=DEFAULT_ROOT):
        self.root = Path(root)
        self.jobs = self.root / 'jobs'

    def job_dir(self, job_id):
        if not job_id or Path(job_id).name != job_id or job_id.startswith('.'):
            raise ValueError(f'invalid job ID: {job_id!r}')
        return self.jobs / job_id

    def states(self):
        states = []
        for path in self.jobs.glob('*/state.json'):
            state = read_json(path)
            if state is not None:
                states.append(state)
        return sorted(states, key=lambda state: (state.get('priority', 0),
                                                 state['created_at'], state['id']))

    def load(self, job_id):
        state = read_json(self.job_dir(job_id) / 'state.json')
        if state is None:
            raise ValueError(f'unknown job: {job_id}')
        return state

    def save(self, state):
        state['updated_at'] = utc_now()
        atomic_json(self.job_dir(state['id']) / 'state.json', state)

    def lock(self):
        return file_lock(self.root / 'state.lock')

    def control(self):
        return read_json(self.root / 'control.json', {'paused': False})


def validated_root(value=None):
    # require_report_output checks the real checkout results tree and symlinks.
    return require_report_output(Path(value or DEFAULT_ROOT) / 'queue.json').parent


def enqueue_snapshot(snapshot, *, root=DEFAULT_ROOT, argv=None, label=None):
    """Save an immutable resolved trial without loading tensors or starting GPU work."""
    if snapshot.get('kind') in RETIRED_QUEUE_KINDS:
        raise ValueError(f"queue kind {snapshot['kind']!r} has been archived")
    store = QueueStore(validated_root(root))
    canonical = json.dumps(snapshot, ensure_ascii=False, sort_keys=True,
                           separators=(',', ':'))
    identity = hashlib.sha256(canonical.encode()).hexdigest()
    args = snapshot.get('args', {})
    with store.lock():
        for state in store.states():
            if state.get('snapshot_sha256') == identity and state['status'] != 'cancelled':
                print(f"[queue] already registered {state['id']} status={state['status']}")
                return state['id']
        job_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:8]
        folder = store.job_dir(job_id)
        folder.mkdir(parents=True)
        atomic_json(folder / 'spec.json', {
            'schema_version': 1, 'snapshot': snapshot,
            'snapshot_sha256': identity, 'argv': list(argv or []),
            'submitted_at': utc_now(), 'python': sys.executable,
        })
        state = {'id': job_id, 'status': 'pending', 'created_at': utc_now(),
                 'priority': 0, 'attempt': 0, 'snapshot_sha256': identity,
                 'label': label, 'args': args, 'gpu': None,
                 'worker': None, 'child': None, 'launcher': None,
                 'message': 'waiting for an idle GPU'}
        store.save(state)
    print(f'[queue] submitted {job_id}: {folder}')
    return job_id


def enqueue_args(args):
    from experiments.distill.run_distill import freeze_run
    enqueue_snapshot(freeze_run(args), root=getattr(args, 'queue_root', None) or DEFAULT_ROOT,
                     argv=sys.argv[1:])
    return 0


def enqueue_adaptive_weight_args(args):
    """Queue a frozen replay or a content-isolated adaptive-weight tuning run."""
    import yaml

    config_path = Path(args.config).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    raw = yaml.safe_load(config_path.read_text())
    is_tuning = bool(raw.get('tuning_mode', False))
    frozen_config = (config_path.name == 'sample_utility_adaptive_weight_wideband.yaml'
                     and raw.get('protocol_id') == 'sample_utility_adaptive_weight_wideband_v1'
                     and not is_tuning)
    tuning_config = (is_tuning and str(raw.get('protocol_id', '')).startswith(
        'sample_utility_adaptive_weight_tune_v1'))
    if not (frozen_config or tuning_config):
        raise ValueError(
            'expected the frozen adaptive-weight config or a tuning_mode config '
            'with protocol_id starting sample_utility_adaptive_weight_tune_v1')
    seeds = [int(seed) for seed in args.seeds]
    if not seeds or len(set(seeds)) != len(seeds) or any(seed not in (666, 667, 668)
                                                         for seed in seeds):
        raise ValueError('seeds must be a unique non-empty subset of 666, 667, 668')
    configured_seeds = {int(seed) for seed in raw.get('seeds', [])}
    if not set(seeds).issubset(configured_seeds):
        raise ValueError(f'requested seeds {seeds} are not in config seeds {sorted(configured_seeds)}')
    if set(raw.get('conditions', [])) != {'BASE_CE', 'DELAYED_KD_ALL',
                                          'ADAPTIVE_WEIGHT_KD', 'ADAPTIVE_SHUFFLE'}:
        raise ValueError('adaptive-weight queue requires its four registered comparison conditions')
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    for seed in seeds:
        snapshot = {
            'kind': 'sample_utility_adaptive_weight',
            'config': str(config_path), 'config_sha256': digest, 'seed': seed,
            'args': {
                'dataset': 'BNCI2014004', 'teacher': 'mirepnet', 'student': 'ifnet',
                'seeds': [seed], 'methods': ['adaptive_weight_kd'],
                'conditions': list(raw['conditions']),
                'epochs': int(raw['epochs']),
                'warmup_epochs': int(raw['warmup_epochs']),
                'batch_size': 16, 'lr': 0.001,
                'weight_decay': 0.01,
                'lam_kd': float(raw['loss']['lam_kd']),
                'temperature': float(raw['loss']['temperature']),
                'controller': raw['controller'],
                'source_variant': raw['source_variant'],
                'selected_session': raw['selected_session'],
            },
        }
        enqueue_snapshot(snapshot, root=args.root, argv=sys.argv[1:],
                         label=f'wideband adaptive-weight {raw["protocol_id"]} seed={seed}')
    return 0


def enqueue_dml_cross_mcc_args(args):
    """Queue a full validation-selected experiment for each target fold."""
    import yaml

    config_path = Path(args.config).expanduser().resolve()
    if not config_path.is_file():
        raise ValueError(f'configuration not found: {config_path}')
    config = yaml.safe_load(config_path.read_text())
    folds = [int(fold) for fold in args.folds]
    configured = {int(fold) for fold in config['folds']}
    if not folds or len(folds) != len(set(folds)) or not set(folds) <= configured:
        raise ValueError('folds must be a non-empty unique subset of the configured folds')
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    for fold in folds:
        snapshot = {
            'kind': 'dml_cross_mcc_loso', 'config': str(config_path),
            'config_sha256': digest, 'fold': fold, 'stage': args.stage,
            'args': {'dataset': config['dataset'], 'folds': [fold],
                     'seeds': config['seeds'], 'methods': config['conditions']},
        }
        enqueue_snapshot(snapshot, root=args.root, argv=sys.argv[1:],
                         label=f'DML Cross-MCC {args.stage} {config["dataset"]} S{fold+1:02d}')
    return 0


def enqueue_adaboost_loso_args(args):
    """Queue one fixed-teacher AdaBoost learner chain per target fold."""
    config_path = Path(args.config).expanduser().resolve()
    if not config_path.is_file() or config_path.name != 'adaboost_mirepnet_ifnet.yaml':
        raise ValueError(f'expected the fixed AdaBoost LOSO config, got {config_path}')
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    run_id = args.run_id or (
        'adaboost_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        + '_' + digest[:8])
    if not run_id.replace('_', '').isalnum():
        raise ValueError(f'invalid AdaBoost run ID: {run_id}')
    folds = [int(x) for x in args.folds]
    if not folds or len(set(folds)) != len(folds) or any(x < 0 or x > 8 for x in folds):
        raise ValueError('folds must be a unique non-empty subset of zero-based 0..8')
    for fold in folds:
        snapshot = {
            'kind': 'adaboost_loso', 'config': str(config_path),
            'config_sha256': digest, 'run_id': run_id, 'fold': fold,
            'args': {'dataset': 'BNCI2014004', 'teacher': 'mirepnet',
                     'student': 'ifnet', 'protocol': 'loso', 'keys': [fold],
                     'seeds': [666], 'methods': ['adaboost_B1_B2'],
                     'epochs': 100, 'batch_size': 16, 'lr': 0.001,
                     'weight_decay': 0.01},
        }
        enqueue_snapshot(snapshot, root=args.root, argv=sys.argv[1:],
                         label=f'AdaBoost BNCI2014004 S{fold+1:02d} MIRepNet->IFNet '
                               f'run={run_id}')
    print(f'[adaboost] run_id={run_id} folds={folds}; '
          f'queue_root={validated_root(args.root)}', flush=True)
    return 0


def enqueue_e2_ensemble_distill_args(args):
    """Queue one fresh C/K/D student bundle for each fixed E2 LOSO fold."""
    import yaml

    config_path = Path(args.config).expanduser().resolve()
    if (not config_path.is_file()
            or config_path.name != 'e2_ifnet_distill_boost_ensemble_v1.yaml'):
        raise ValueError(f'expected the E2 ensemble-distillation config, got {config_path}')
    exp = yaml.safe_load(config_path.read_text())
    if (exp.get('protocol_id') != 'E2_IFNET_DISTILL_BOOST_ENSEMBLE_LOSO_V1'
            or exp.get('dataset') != 'BNCI2014004'
            or int(exp.get('student_seed', -1)) != 668
            or int(exp.get('teacher_bundle_seed', -1)) != 666):
        raise ValueError('E2 queue requires the locked BNCI2014004 seed-668 pilot config')
    run_id = args.run_id or exp['run_id']
    if not run_id.replace('_', '').isalnum():
        raise ValueError(f'invalid E2 ensemble-distillation run ID: {run_id!r}')
    preflight = (PROJECT_DATA_ROOT / 'results' /
                 exp['artifacts']['results_namespace'] / run_id / 'preflight.json')
    preflight_data = read_json(preflight)
    if (not preflight_data or preflight_data.get('status') != 'passed'
            or preflight_data.get('config_sha256') != _sha256_path(config_path)):
        raise RuntimeError('the matching train-only preflight must pass before queue submission')
    digest = _sha256_path(config_path)
    folds = [int(x) for x in args.folds]
    configured = [int(x) for x in exp['folds']]
    if (not folds or len(set(folds)) != len(folds)
            or any(fold not in configured for fold in folds)):
        raise ValueError(f'folds must be a unique configured subset of {configured}')
    queued = 0
    for fold in folds:
        snapshot = {
            'kind': 'e2_ifnet_distill_boost_ensemble_v1',
            'config': str(config_path), 'config_sha256': digest,
            'run_id': run_id, 'fold': fold, 'folds': folds,
            'seed': int(exp['student_seed']), 'stage': 'train',
            'args': {
                'dataset': exp['dataset'], 'teacher': 'E2_ensemble',
                'student': 'ifnet', 'protocol': 'loso', 'keys': [fold],
                'folds': [fold], 'seeds': [int(exp['student_seed'])],
                'methods': ['NEW_CE', 'B0_KD', 'E2_KD'],
                'epochs': int(exp['training']['epochs']),
                'batch_size': int(exp['training']['batch_size']),
                'lr': float(exp['training']['lr']),
                'weight_decay': float(exp['training']['weight_decay']),
                'lam_kd': float(exp['distillation']['lambda_kd']),
                'temperature': float(exp['distillation']['temperature']),
            },
        }
        enqueue_snapshot(snapshot, root=args.root, argv=sys.argv[1:],
                         label=f'E2 ensemble->IFNet distillation '
                               f'BNCI2014004 S{fold+1:02d} seed=668 run={run_id}')
        queued += 1
    print(f'[e2-ensemble-distill] run_id={run_id} folds={folds} '
          f'new_or_existing_cells={queued}; queue_root={validated_root(args.root)}',
          flush=True)
    return 0


def _sha256_path(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _neurogpt_implementation_sha256():
    paths = (
        PROJECT_ROOT / 'models/neurogpt/neurogpt.py',
        PROJECT_ROOT / 'models/neurogpt/adapter.py',
        PROJECT_ROOT / 'experiments/finetune/run_neurogpt_loso.py',
    )
    payload = {path.name: _sha256_path(path) for path in paths}
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                         separators=(',', ':'), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def enqueue_neurogpt_loso_args(args):
    """Queue independent, resumable NeuroGPT LOSO subject/seed cells."""
    import yaml

    config_path = Path(args.config).expanduser().resolve()
    if not config_path.is_file() or config_path.name != 'neurogpt.yaml':
        raise ValueError(f'expected configs/experiments/loso/neurogpt.yaml, got {config_path}')
    exp = yaml.safe_load(config_path.read_text())
    if exp.get('model') != 'neurogpt' or exp.get('protocol') != 'loso':
        raise ValueError('NeuroGPT queue requires a NeuroGPT LOSO config')
    config_sha = _sha256_path(config_path)
    model_config = PROJECT_ROOT / 'configs/models/neurogpt.yaml'
    model_config_sha = _sha256_path(model_config)
    run_id = args.run_id or exp['run_id']
    if not run_id.replace('_', '').isalnum():
        raise ValueError(f'invalid NeuroGPT run ID: {run_id!r}')
    datasets = list(args.datasets or exp['datasets'])
    unknown = sorted(set(datasets) - set(exp['datasets']))
    if not datasets or unknown:
        raise ValueError(f'datasets must be a non-empty configured subset; unknown={unknown}')
    seeds = [int(seed) for seed in (args.seeds or exp['seeds'])]
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds) - set(map(int, exp['seeds'])):
        raise ValueError(f'seeds must be a unique configured subset of {exp["seeds"]}')
    requested_folds = None if args.folds is None else [int(x) for x in args.folds]
    implementation_sha = _neurogpt_implementation_sha256()
    queued = 0
    for dataset in datasets:
        dataset_config = PROJECT_ROOT / f'configs/datasets/{dataset}.yaml'
        dataset_spec = yaml.safe_load(dataset_config.read_text())
        n_subjects = int(dataset_spec['num_subjects'])
        folds = list(range(n_subjects)) if requested_folds is None else requested_folds
        if (not folds or len(set(folds)) != len(folds)
                or any(fold < 0 or fold >= n_subjects for fold in folds)):
            raise ValueError(
                f'{dataset}: folds must be unique zero-based IDs in [0,{n_subjects - 1}]')
        dataset_sha = _sha256_path(dataset_config)
        for fold in folds:
            for seed in seeds:
                snapshot = {
                    'kind': 'neurogpt_loso',
                    'config': str(config_path),
                    'config_sha256': config_sha,
                    'model_config_sha256': model_config_sha,
                    'dataset_config_sha256': dataset_sha,
                    'implementation_sha256': implementation_sha,
                    'run_id': run_id,
                    'dataset': dataset,
                    'fold': int(fold),
                    'seed': int(seed),
                    'args': {
                        'dataset': dataset, 'model': 'neurogpt', 'protocol': 'loso',
                        'seeds': [int(seed)], 'folds': [int(fold)],
                        'methods': ['encoder_only_full_finetune'],
                        'max_steps': int(exp['training']['max_steps']),
                        'batch_size': int(exp['training']['batch_size']),
                        'source_variant': ('wide_fre_band' if dataset != 'AlexMI'
                                           else 'current_project_protocol'),
                    },
                }
                enqueue_snapshot(
                    snapshot, root=args.root, argv=sys.argv[1:],
                    label=f'NeuroGPT LOSO {dataset} S{fold + 1:02d} '
                          f'seed={seed} run={run_id}')
                queued += 1
    print(f'[neurogpt] run_id={run_id} datasets={datasets} seeds={seeds} '
          f'new_or_existing_cells={queued}; queue_root={validated_root(args.root)}', flush=True)
    return 0


def _neurogpt_ifnet_kd_implementation_sha256():
    paths = (
        PROJECT_ROOT / 'experiments/distill/run_neurogpt_ifnet_kd_loso.py',
        PROJECT_ROOT / 'experiments/finetune/run_neurogpt_loso.py',
        PROJECT_ROOT / 'models/neurogpt/neurogpt.py',
        PROJECT_ROOT / 'models/neurogpt/adapter.py',
        PROJECT_ROOT / 'models/ifnet/adapter.py',
        PROJECT_ROOT / 'collab/distill.py',
        PROJECT_ROOT / 'data/loso_source.py',
    )
    payload = {str(path.relative_to(PROJECT_ROOT)): _sha256_path(path)
               for path in paths}
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                         separators=(',', ':'), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def enqueue_neurogpt_ifnet_kd_args(args):
    """Queue one NeuroGPT-teacher/IFNet-KD training cell per fold and seed."""
    import yaml

    config_path = Path(args.config).expanduser().resolve()
    if not config_path.is_file() or config_path.name != 'neurogpt_ifnet_kd_loso.yaml':
        raise ValueError(
            f'expected configs/experiments/loso/neurogpt_ifnet_kd_loso.yaml, got {config_path}')
    exp = yaml.safe_load(config_path.read_text())
    if (exp.get('teacher') != 'neurogpt' or exp.get('student') != 'ifnet'
            or exp.get('protocol') != 'loso'):
        raise ValueError('queue requires the fixed NeuroGPT -> IFNet LOSO KD config')
    config_sha = _sha256_path(config_path)
    teacher_config = PROJECT_ROOT / exp['teacher_config']
    teacher_model_config = PROJECT_ROOT / exp['teacher_model_config']
    student_model_config = PROJECT_ROOT / exp['student_model_config']
    teacher_config_sha = _sha256_path(teacher_config)
    teacher_model_sha = _sha256_path(teacher_model_config)
    student_model_sha = _sha256_path(student_model_config)
    run_id = args.run_id or exp['run_id']
    if not run_id.replace('_', '').isalnum():
        raise ValueError(f'invalid NeuroGPT->IFNet KD run ID: {run_id!r}')
    datasets = list(args.datasets or exp['datasets'])
    unknown = sorted(set(datasets) - set(exp['datasets']))
    if not datasets or unknown:
        raise ValueError(f'datasets must be a non-empty configured subset; unknown={unknown}')
    seeds = [int(x) for x in (args.seeds or exp['seeds'])]
    if (not seeds or len(set(seeds)) != len(seeds)
            or set(seeds) - set(map(int, exp['seeds']))):
        raise ValueError(f'seeds must be a unique configured subset of {exp["seeds"]}')
    requested_folds = None if args.folds is None else [int(x) for x in args.folds]
    implementation_sha = _neurogpt_ifnet_kd_implementation_sha256()
    queued = 0
    for dataset in datasets:
        dataset_config = PROJECT_ROOT / f'configs/datasets/{dataset}.yaml'
        dataset_spec = yaml.safe_load(dataset_config.read_text())
        n_subjects = int(dataset_spec['num_subjects'])
        folds = list(range(n_subjects)) if requested_folds is None else requested_folds
        if (not folds or len(set(folds)) != len(folds)
                or any(fold < 0 or fold >= n_subjects for fold in folds)):
            raise ValueError(
                f'{dataset}: folds must be unique zero-based IDs in [0,{n_subjects - 1}]')
        dataset_sha = _sha256_path(dataset_config)
        for fold in folds:
            for seed in seeds:
                args_snapshot = {
                    'dataset': dataset, 'datasets': [dataset],
                    'teacher': 'neurogpt', 'student': 'ifnet',
                    'protocol': 'loso', 'keys': [fold], 'folds': [fold],
                    'seeds': [seed], 'methods': ['KD_all'],
                    'epochs': int(exp['student_training']['epochs']),
                    'batch_size': int(exp['student_training']['batch_size']),
                    'lr': float(exp['student_training']['lr']),
                    'weight_decay': float(exp['student_training']['weight_decay']),
                    'lam_kd': float(exp['kd']['lambda_kd']),
                    'temperature': float(exp['kd']['temperature']),
                }
                snapshot = {
                    'kind': 'neurogpt_ifnet_kd_loso',
                    'config': str(config_path), 'config_sha256': config_sha,
                    'teacher_config': str(teacher_config),
                    'teacher_config_sha256': teacher_config_sha,
                    'teacher_model_config': str(teacher_model_config),
                    'teacher_model_sha256': teacher_model_sha,
                    'student_model_config': str(student_model_config),
                    'student_model_sha256': student_model_sha,
                    'dataset_config_sha256': dataset_sha,
                    'implementation_sha256': implementation_sha,
                    'run_id': run_id, 'dataset': dataset,
                    'fold': int(fold), 'seed': int(seed),
                    'args': args_snapshot,
                }
                enqueue_snapshot(
                    snapshot, root=args.root, argv=sys.argv[1:],
                    label=f'NeuroGPT->IFNet KD {dataset} S{fold + 1:02d} '
                          f'seed={seed} run={run_id}')
                queued += 1
    print(f'[neurogpt-ifnet-kd] run_id={run_id} datasets={datasets} seeds={seeds} '
          f'new_or_existing_cells={queued}; queue_root={validated_root(args.root)}', flush=True)
    return 0


def enqueue_fewshot_structure_args(args):
    """Register one few-shot structure-KD job per dataset/teacher/student."""
    from experiments.distill.run_fewshot_structure_kd import enqueue_cli
    return enqueue_cli(args)


def query_gpus():
    """Fail closed: query failures are errors, never a list of empty GPUs."""
    gpu_command = ['nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu',
                   '--format=csv,noheader,nounits']
    process_command = ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                       '--format=csv,noheader,nounits']
    try:
        output = subprocess.run(gpu_command, check=True, text=True, capture_output=True,
                                timeout=15).stdout
        processes = subprocess.run(process_command, check=True, text=True,
                                   capture_output=True, timeout=15).stdout
        result = {}
        for line in output.splitlines():
            parts = [part.strip() for part in line.split(',')]
            if len(parts) != 5:
                raise ValueError(f'bad GPU query line: {line}')
            index, gpu_uuid, used, total, utilization = parts
            result[int(index)] = {'uuid': gpu_uuid, 'used_mb': int(used),
                                  'total_mb': int(total), 'utilization': int(utilization),
                                  'pids': set()}
        by_uuid = {info['uuid']: info for info in result.values()}
        for line in processes.splitlines():
            if not line.strip():
                continue
            parts = [part.strip() for part in line.split(',')]
            if len(parts) != 2 or parts[0] not in by_uuid:
                raise ValueError(f'bad GPU process query line: {line}')
            by_uuid[parts[0]]['pids'].add(int(parts[1]))
        if not result:
            raise ValueError('nvidia-smi returned no GPUs')
        return result
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f'cannot verify GPU availability: {exc}') from exc


def choose_gpu(gpus, states, requested, per_gpu=1, max_used_mb=512,
               max_utilization=10, min_free_mb=2048, allow_shared=False):
    for index in requested:
        info = gpus.get(index)
        if info is None:
            continue
        active = [state for state in states
                  if state['status'] in ACTIVE and state.get('gpu') == index]
        if len(active) >= per_gpu:
            continue
        identities = [identity for state in active
                      for identity in (state.get('worker'), state.get('child')) if identity]
        external = [pid for pid in info['pids']
                    if not any(descendant_of(pid, identity) for identity in identities)]
        if external and not allow_shared:
            continue
        if info['total_mb'] - info['used_mb'] < min_free_mb:
            continue
        if not active and (info['used_mb'] > max_used_mb or
                           info['utilization'] > max_utilization):
            continue
        return index
    return None


def progress_for(store, state):
    progress = read_json(store.job_dir(state['id']) / 'progress.json', {})
    records = progress.get('records', [])
    return progress, len(records) if isinstance(records, (dict, list)) else 0


def neurogpt_result_complete(snapshot):
    """Verify the durable NeuroGPT result when the runner has no progress status."""
    if snapshot.get('kind') != 'neurogpt_loso':
        return False
    dataset = str(snapshot.get('dataset', ''))
    fold = int(snapshot.get('fold', -1))
    seed = int(snapshot.get('seed', -1))
    run_id = str(snapshot.get('run_id', ''))
    if not dataset or not run_id or fold < 0 or seed < 0:
        return False
    cell = (PROJECT_DATA_ROOT / 'results/neurogpt_loso' / run_id / dataset
            / f'subject_{fold + 1:02d}' / f'seed_{seed}')
    manifest = read_json(cell / 'manifest.json', {})
    if (manifest.get('status') != 'complete'
            or manifest.get('run_id') != run_id
            or manifest.get('dataset') != dataset
            or int(manifest.get('test_subject_zero_based', -2)) != fold
            or int(manifest.get('seed', -2)) != seed):
        return False
    identity = manifest.get('identity', {})
    expected_identity = {
        'experiment_yaml_sha256': snapshot.get('config_sha256'),
        'model_yaml_sha256': snapshot.get('model_config_sha256'),
        'dataset_yaml_sha256': snapshot.get('dataset_config_sha256'),
        'implementation_sha256': snapshot.get('implementation_sha256'),
    }
    if any(not value or identity.get(key) != value
           for key, value in expected_identity.items()):
        return False
    prediction = manifest.get('target_prediction_artifact')
    return bool(prediction and Path(prediction).is_file()
                and (cell / 'completed_state.json').is_file())


def neurogpt_ifnet_kd_result_complete(snapshot):
    """Verify the durable source-only teacher cache and target prediction."""
    if snapshot.get('kind') != 'neurogpt_ifnet_kd_loso':
        return False
    dataset = str(snapshot.get('dataset', ''))
    fold = int(snapshot.get('fold', -1))
    seed = int(snapshot.get('seed', -1))
    run_id = str(snapshot.get('run_id', ''))
    if not dataset or not run_id or fold < 0 or seed < 0:
        return False
    cell = (PROJECT_DATA_ROOT / 'results/neurogpt_ifnet_kd_loso' / run_id / dataset
            / f'subject_{fold + 1:02d}' / f'seed_{seed}')
    manifest = read_json(cell / 'manifest.json', {})
    prediction_path = cell / 'student_target_predictions.npz'
    if (manifest.get('status') != 'complete'
            or manifest.get('run_id') != run_id
            or manifest.get('dataset') != dataset
            or int(manifest.get('fold_zero_based', -2)) != fold
            or int(manifest.get('seed', -2)) != seed
            or not manifest.get('identity_sha256')
            or not prediction_path.is_file()):
        return False
    try:
        if _sha256_path(prediction_path) != manifest.get('prediction_sha256'):
            return False
    except OSError:
        return False
    identity = manifest.get('identity', {})
    expected = {
        'experiment_config_sha256': snapshot.get('config_sha256'),
        'teacher_experiment_config_sha256': snapshot.get('teacher_config_sha256'),
        'teacher_model_config_sha256': snapshot.get('teacher_model_sha256'),
        'student_model_config_sha256': snapshot.get('student_model_sha256'),
        'dataset_config_sha256': snapshot.get('dataset_config_sha256'),
        'implementation_sha256': snapshot.get('implementation_sha256'),
    }
    return all(value and identity.get(key) == value for key, value in expected.items())


def register_job_log(store, job_id, force=False):
    """Register completed metrics without changing the training outcome."""
    with store.lock():
        state = store.load(job_id)
        if state['status'] != 'completed':
            return None
        previous = state.get('log_registration', {})
        if not force:
            if previous.get('status') in {'written', 'unchanged', 'skipped'}:
                return previous
            if time.time() < previous.get('retry_after', 0):
                return previous
    try:
        from experiments.distill.experiment_log import register_completed_job
        result = dict(register_completed_job(store.job_dir(job_id)))
    except Exception as exc:
        result = {'status': 'error', 'reason': f'{type(exc).__name__}: {exc}'}
    result['checked_at'] = utc_now()
    if result.get('status') == 'error':
        result['retry_after'] = time.time() + 60
    with store.lock():
        state = store.load(job_id)
        state['log_registration'] = result
        store.save(state)
    print(f"[experiment-log] {job_id} {result.get('status')}: "
          f"{result.get('reason', '')}", flush=True)
    return result


def register_completed_logs(store, job_ids=None, force=False):
    with store.lock():
        for job_id in job_ids or []:
            store.load(job_id)  # An unknown requested ID must not look successful.
        candidates = [state['id'] for state in store.states()
                      if state['status'] == 'completed' and
                      (not job_ids or state['id'] in job_ids)]
    return {job_id: register_job_log(store, job_id, force) for job_id in candidates}


def watch_registration(args):
    """Cover already-running workers without restarting their GPU processes."""
    store = QueueStore(validated_root(args.root))
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)
    with file_lock(store.root / 'registration_watcher.lock', blocking=False):
        atomic_json(store.root / 'registration_watcher.json', {
            'process': process_identity(), 'status': 'running',
            'started_at': utc_now(), 'poll_seconds': args.poll_seconds})
        print(f'[experiment-log] watching completed jobs in {store.root}', flush=True)
        try:
            while not stopping:
                try:
                    with store.lock():
                        reconcile(store)
                    register_completed_logs(store)
                except Exception as exc:
                    print(f'[experiment-log] scan error: {type(exc).__name__}: {exc}', flush=True)
                deadline = time.monotonic() + args.poll_seconds
                while not stopping and time.monotonic() < deadline:
                    time.sleep(min(.25, max(0, deadline - time.monotonic())))
        finally:
            atomic_json(store.root / 'registration_watcher.json', {
                'process': process_identity(), 'status': 'stopped',
                'stopped_at': utc_now()})
    return 0


def reconcile(store):
    """Called under the state lock; orphan live workers/children keep their slot."""
    for state in store.states():
        if state['status'] not in ACTIVE:
            continue
        if process_alive(state.get('worker')) or process_alive(state.get('child')):
            continue
        # The runner inherits this lock before exec. It closes the SIGKILL
        # window between Popen and persisting the child's PID in state.json.
        if worker_lock_held(store, state['id']):
            continue
        if state['status'] == 'starting' and process_alive(state.get('launcher')):
            # Parent may have spawned a worker which has not registered yet.
            if time.time() - state.get('launch_time', 0) < 60:
                continue
        progress, _ = progress_for(store, state)
        if progress.get('status') == 'completed':
            state['status'] = 'completed'
            state['message'] = 'completed result recovered after manager/worker exit'
        elif progress.get('status') == 'failed':
            state['status'] = 'failed'
            state['message'] = 'runner failure recovered; inspect logs and explicitly retry'
        elif (store.job_dir(state['id']) / 'stop').exists():
            state['status'] = 'paused'
            state['message'] = 'paused; completed folds retained'
        else:
            state['status'] = 'pending'
            state['message'] = 'interrupted process exited; queued to resume completed folds'
        state['worker'] = state['child'] = state['launcher'] = None
        store.save(state)


def worker_command(store, state):
    # The manager owns dispatch; use its interpreter for the lightweight
    # worker. The worker separately resolves the CUDA-capable training runtime.
    return [sys.executable, '-B', '-m',
            'experiments.distill.queue', '_worker', '--root', str(store.root),
            '--job', state['id'], '--gpu', str(state['gpu']),
            '--launch-token', state['launch_token']]


def dispatch_one(store, gpu, gpu_uuid=None):
    """Reserve and spawn while holding the state lock to close duplicate races."""
    candidates = [state for state in store.states() if state['status'] == 'pending']
    if not candidates:
        return None
    state = candidates[0]
    state.update(status='starting', gpu=gpu, gpu_uuid=gpu_uuid,
                 launch_token=uuid.uuid4().hex, worker=None, child=None,
                 launcher=process_identity(), launch_time=time.time(),
                 message=f'launching on GPU {gpu}')
    store.save(state)
    folder = store.job_dir(state['id'])
    try:
        with (folder / 'worker.log').open('a', encoding='utf-8') as stream:
            process = subprocess.Popen(worker_command(store, state), cwd=PROJECT_ROOT,
                                       stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True, close_fds=True)
        # The worker also registers itself. Do not overwrite its newer state.
        state = store.load(state['id'])
        if state['status'] == 'starting':
            state['worker'] = process_identity(process.pid)
            store.save(state)
    except Exception as exc:
        state.update(status='failed', message=f'worker launch failed: {exc}')
        store.save(state)
        raise
    return state['id']


def run_manager(args):
    store = QueueStore(validated_root(args.root))
    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    with file_lock(store.root / 'manager.lock', blocking=False):
        atomic_json(store.root / 'manager.json', {
            'process': process_identity(), 'gpus': args.gpus, 'per_gpu': args.per_gpu,
            'allow_shared': args.allow_shared,
            'max_used_mb': args.max_used_mb,
            'max_utilization': args.max_utilization,
            'min_free_mb': args.min_free_mb,
            'started_at': utc_now(), 'status': 'running'})
        last_message = None
        print(f'[queue] manager active, GPUs={args.gpus}, per_gpu={args.per_gpu}, '
              f'allow_shared={args.allow_shared}, max_used_mb={args.max_used_mb}, '
              f'max_utilization={args.max_utilization}, min_free_mb={args.min_free_mb}',
              flush=True)
        try:
            while not stopping:
                try:
                    register_completed_logs(store)
                except Exception as exc:
                    print(f'[experiment-log] registration scan failed: {exc}', flush=True)
                with store.lock():
                    reconcile(store)
                    states = store.states()
                    pending = any(state['status'] == 'pending' for state in states)
                    paused = store.control().get('paused', False)
                message = None
                dispatched = False
                if pending and not paused:
                    try:
                        gpus = query_gpus()
                    except RuntimeError as exc:
                        message = str(exc)
                    else:
                        with store.lock():
                            reconcile(store)
                            if not store.control().get('paused', False):
                                gpu = choose_gpu(gpus, store.states(), args.gpus,
                                                 args.per_gpu, args.max_used_mb,
                                                 args.max_utilization, args.min_free_mb,
                                                 args.allow_shared)
                                if gpu is not None:
                                    job_id = dispatch_one(store, gpu, gpu_uuid=gpus[gpu]['uuid'])
                                    dispatched = job_id is not None
                                    message = f'started {job_id} on GPU {gpu}' if job_id else None
                                else:
                                    message = 'waiting: no verified idle GPU slot'
                elif paused:
                    message = 'scheduling paused; existing workers continue'
                if message and message != last_message:
                    print(f'[queue] {message}', flush=True)
                    last_message = message
                    atomic_json(store.root / 'manager_message.json',
                                {'message': message, 'updated_at': utc_now()})
                if args.once:
                    break
                if dispatched:
                    continue  # Fill other verified GPU slots without an artificial poll delay.
                # Short increments let SIGTERM/keyboard interruption stop promptly.
                deadline = time.monotonic() + args.poll_seconds
                while not stopping and time.monotonic() < deadline:
                    time.sleep(min(0.25, max(0, deadline - time.monotonic())))
        finally:
            atomic_json(store.root / 'manager.json', {
                'process': process_identity(), 'status': 'stopped', 'stopped_at': utc_now()})
            print('[queue] manager stopped; active workers continue independently', flush=True)
    return 0


def run_worker(args):
    store = QueueStore(validated_root(args.root))
    folder = store.job_dir(args.job)
    with file_lock(folder / 'worker.lock', blocking=False) as run_lock:
        state = store.load(args.job)
        if (getattr(args, 'launch_token', None) != state.get('launch_token') or
                state.get('gpu') != args.gpu):
            return 0  # A delayed old worker must not claim a newer reservation.
        gpu_uuid = state.get('gpu_uuid')
        if not gpu_uuid:
            try:
                gpu_uuid = query_gpus()[args.gpu]['uuid']
            except (RuntimeError, KeyError) as exc:
                with store.lock():
                    state = store.load(args.job)
                    state.update(status='failed', message=f'cannot resolve physical GPU UUID: {exc}')
                    store.save(state)
                return 1
        with store.lock():
            state = store.load(args.job)
            if (state['status'] not in ACTIVE or
                    getattr(args, 'launch_token', None) != state.get('launch_token')):
                return 0
            state.update(status='running', gpu=args.gpu, gpu_uuid=gpu_uuid,
                         worker=process_identity(),
                         child=None, launcher=None, attempt=state.get('attempt', 0) + 1,
                         message=f'running on GPU {args.gpu}')
            store.save(state)
        attempt = state['attempt']
        log = folder / f'attempt_{attempt:03d}.log'
        console = folder / f'attempt_{attempt:03d}.console.log'
        spec = read_json(folder / 'spec.json')
        training_python = resolve_training_python(spec.get('python'))
        snapshot = spec.get('snapshot', {})
        if snapshot.get('kind') in RETIRED_QUEUE_KINDS:
            with store.lock():
                state = store.load(args.job)
                state.update(status='failed', worker=None, child=None, launcher=None,
                             message=f"queue kind {snapshot['kind']!r} has been archived")
                store.save(state)
            return 1
        if snapshot.get('kind') == 'dml_ds_hfd_004':
            module = ('experiments.bidir.verify_dml_ds_hfd_preflight'
                      if snapshot.get('stage') == 'smoke' else
                      'experiments.bidir.run_dml_ds_hfd_fewshot')
            command = [training_python, '-B', '-m', module,
                       '--config', snapshot['config'],
                       '--expected-config-sha256', snapshot['config_sha256'],
                       '--expected-implementation-sha256', snapshot['implementation_sha256'],
                       '--subject', str(snapshot['subject']), '--seed', str(snapshot['seed']),
                       '--gpu', '0', '--progress', str(folder / 'progress.json'),
                       '--stop-file', str(folder / 'stop')]
            if snapshot.get('stage') == 'smoke':
                command.extend(['--expected-verifier-sha256', snapshot['verifier_sha256']])
        elif snapshot.get('kind') == 'hfd_fewshot_004':
            module = ('experiments.bidir.verify_hfd_fewshot_preflight'
                      if snapshot.get('stage') == 'smoke' else
                      'experiments.bidir.run_hfd_fewshot')
            command = [training_python, '-B', '-m', module,
                       '--config', snapshot['config'],
                       '--expected-config-sha256', snapshot['config_sha256'],
                       '--expected-implementation-sha256', snapshot['implementation_sha256'],
                       '--pair', snapshot['pair'], '--condition', snapshot['condition'],
                       '--subject', str(snapshot['subject']), '--seed', str(snapshot['seed']),
                       '--gpu', '0', '--progress', str(folder / 'progress.json'),
                       '--stop-file', str(folder / 'stop')]
            if snapshot.get('stage') == 'smoke':
                command.extend(['--expected-verifier-sha256', snapshot['verifier_sha256']])
        elif snapshot.get('kind') == 'hfd_loso_004':
            module = ('experiments.bidir.verify_hfd_preflight'
                      if snapshot.get('stage') == 'smoke' else
                      'experiments.bidir.run_hfd_loso')
            command = [training_python, '-B', '-m',
                       module,
                       '--config', snapshot['config'],
                       '--expected-config-sha256', snapshot['config_sha256'],
                       '--expected-implementation-sha256', snapshot['implementation_sha256'],
                       '--pair', snapshot['pair'], '--condition', snapshot['condition'],
                       '--fold', str(snapshot['fold']), '--seed', str(snapshot['seed']),
                       '--gpu', '0', '--progress', str(folder / 'progress.json'),
                       '--stop-file', str(folder / 'stop')]
            if snapshot.get('stage') == 'smoke':
                command.extend(['--expected-verifier-sha256', snapshot['verifier_sha256']])
        elif snapshot.get('kind') == 'dml_cross_mcc_loso':
            command = [training_python, '-B', '-m',
                       'experiments.bidir.run_dml_cross_mcc',
                       '--config', snapshot['config'], '--expected-config-sha256', snapshot['config_sha256'],
                       '--stage', snapshot['stage'], '--fold', str(snapshot['fold']), '--gpu', '0',
                       '--progress', str(folder / 'progress.json'), '--stop-file', str(folder / 'stop')]
        elif snapshot.get('kind') == 'adaboost_loso':
            command = [training_python, '-B', '-m',
                       'experiments.distill.run_adaboost_loso',
                       '--config', snapshot['config'], '--run-id', snapshot['run_id'],
                       '--folds', str(snapshot['fold']), '--gpu', '0', '--resume',
                       '--progress', str(folder / 'progress.json'),
                       '--stop-file', str(folder / 'stop')]
        elif snapshot.get('kind') == 'e2_ifnet_distill_boost_ensemble_v1':
            command = [training_python, '-B', '-m',
                       'experiments.distill.run_e2_ifnet_distill_boost_ensemble_loso',
                       '--config', snapshot['config'],
                       '--expected-config-sha256', snapshot['config_sha256'],
                       '--run-id', snapshot['run_id'], '--fold', str(snapshot['fold']),
                       '--gpu', '0', '--progress', str(folder / 'progress.json'),
                       '--stop-file', str(folder / 'stop')]
        elif snapshot.get('kind') == 'neurogpt_loso':
            command = [training_python, '-B', '-m',
                       'experiments.finetune.run_neurogpt_loso',
                       '--config', snapshot['config'], '--run-id', snapshot['run_id'],
                       '--dataset', snapshot['dataset'], '--fold', str(snapshot['fold']),
                       '--seed', str(snapshot['seed']), '--gpu', '0', '--resume',
                       '--expected-config-sha256', snapshot['config_sha256'],
                       '--expected-model-config-sha256', snapshot['model_config_sha256'],
                       '--expected-dataset-config-sha256', snapshot['dataset_config_sha256'],
                       '--expected-implementation-sha256', snapshot['implementation_sha256'],
                       '--progress', str(folder / 'progress.json'),
                       '--stop-file', str(folder / 'stop')]
        elif snapshot.get('kind') == 'neurogpt_ifnet_kd_loso':
            command = [training_python, '-B', '-m',
                       'experiments.distill.run_neurogpt_ifnet_kd_loso',
                       '--config', snapshot['config'], '--run-id', snapshot['run_id'],
                       '--dataset', snapshot['dataset'], '--fold', str(snapshot['fold']),
                       '--seed', str(snapshot['seed']), '--gpu', '0', '--resume',
                       '--expected-config-sha256', snapshot['config_sha256'],
                       '--expected-teacher-config-sha256', snapshot['teacher_config_sha256'],
                       '--expected-teacher-model-sha256', snapshot['teacher_model_sha256'],
                       '--expected-student-model-sha256', snapshot['student_model_sha256'],
                       '--expected-dataset-sha256', snapshot['dataset_config_sha256'],
                       '--expected-implementation-sha256', snapshot['implementation_sha256'],
                       '--progress', str(folder / 'progress.json'),
                       '--stop-file', str(folder / 'stop')]
        elif snapshot.get('kind') == 'sample_utility_adaptive_weight':
            command = [training_python, '-B', '-m',
                       'experiments.distill.run_sample_utility_queue_job',
                       '--config', snapshot['config'], '--config-sha256', snapshot['config_sha256'],
                       '--seed', str(snapshot['seed']), '--gpu', '0',
                       '--progress', str(folder / 'progress.json'),
                       '--stop-file', str(folder / 'stop')]
        elif snapshot.get('kind') == 'fewshot_structure_kd':
            command = [training_python, '-B',
                       # Call run_snapshot directly. The module CLI currently
                       # initializes PyTorch inter-op threads in main() and
                       # again in run_snapshot(); on this PyTorch build the
                       # second call aborts the process before training.
                       '-c',
                       ('import sys; '
                        'from experiments.distill.run_fewshot_structure_kd import run_snapshot; '
                        'raise SystemExit(run_snapshot(sys.argv[1], '
                        'progress_path=sys.argv[2], gpu=int(sys.argv[3]), '
                        'stop_file=sys.argv[4]))'),
                       str(folder / 'spec.json'), str(folder / 'progress.json'),
                       '0', str(folder / 'stop')]
        elif snapshot.get('kind') == 'cbramod_channel_feature_alignment':
            command = [training_python, '-B', '-m',
                       'experiments.distill.run_cbramod_channel_feature',
                       '--snapshot', str(folder / 'spec.json'),
                       '--progress', str(folder / 'progress.json'),
                       '--gpu', '0', '--stop-file', str(folder / 'stop')]
        elif snapshot.get('kind') == 'student_aware_diffusion_prior_v1':
            command = [training_python, '-B', '-m',
                       'experiments.distill.run_student_aware_diffusion_loso',
                       '--config', snapshot['config'], '--run-id', snapshot['run_id'],
                       '--expected-config-sha256', snapshot['config_sha256'],
                       '--gpu', '0', '--progress', str(folder / 'progress.json'),
                       '--stop-file', str(folder / 'stop')]
            if snapshot.get('stage') == 'smoke':
                command.append('--smoke')
            elif snapshot.get('stage') == 'evaluate':
                command.append('--evaluate')
            else:
                command.extend(['--fold', str(snapshot['fold'])])
        elif snapshot.get('kind') == 'mcc_diffkd_loso_v1':
            command = [training_python, '-B', '-m',
                       'experiments.distill.run_mcc_diffkd_loso',
                       '--config', snapshot['config'], '--run-id', snapshot['run_id'],
                       '--expected-config-sha256', snapshot['config_sha256'],
                       '--gpu', '0', '--progress', str(folder / 'progress.json'),
                       '--stop-file', str(folder / 'stop'), '--folds',
                       *[str(fold) for fold in snapshot['folds']]]
            if snapshot.get('stage') == 'smoke':
                command.append('--smoke')
            elif snapshot.get('stage') == 'evaluate':
                command.append('--evaluate')
        elif snapshot.get('kind') == 'neurogpt_mcc_diffkd_loso_v1':
            command = [training_python, '-B', '-m',
                       'experiments.distill.run_neurogpt_ifnet_mcc_diffkd_loso',
                       '--config', snapshot['config'],
                       '--expected-config-sha256', snapshot['config_sha256'],
                       '--run-id', snapshot['run_id'], '--seed', str(snapshot['seed']),
                       '--fold', str(snapshot['fold']), '--gpu', '0',
                       '--progress', str(folder / 'progress.json'),
                       '--stop-file', str(folder / 'stop')]
            if snapshot.get('stage') == 'smoke':
                command.append('--smoke')
        elif snapshot.get('kind') == 'mcc_diffkd_cbramod_loso_v1':
            # Configure both PyTorch thread pools before importing experiment
            # packages, some of which import NumPy/SciPy and may start pools.
            bootstrap = (
                'import torch,sys; torch.set_num_threads(1); '
                'from experiments.distill.run_cbramod_mcc_diffkd_loso import main; '
                'raise SystemExit(main(sys.argv[1:]))')
            command = [training_python, '-B', '-c', bootstrap,
                       '--config', snapshot['config'], '--seed', str(snapshot['seed']),
                       '--run-id', snapshot['run_id'], '--gpu', '0', '--progress',
                       str(folder / 'progress.json'), '--stop-file', str(folder / 'stop'),
                       '--folds', *[str(fold) for fold in snapshot['folds']]]
            if snapshot.get('stage') == 'smoke':
                command.append('--smoke')
        elif snapshot.get('kind') == 'cbramod_meanpool_mcc_diffkd_loso_v1':
            bootstrap = (
                'import torch,sys; torch.set_num_threads(1); '
                'from experiments.distill.run_cbramod_meanpool_mcc_diffkd_loso import main; '
                'raise SystemExit(main(sys.argv[1:]))')
            command = [training_python, '-B', '-c', bootstrap,
                       '--config', snapshot['config'], '--seed', str(snapshot['seed']),
                       '--run-id', snapshot['run_id'], '--gpu', '0', '--progress',
                       str(folder / 'progress.json'), '--stop-file', str(folder / 'stop'),
                       '--folds', *[str(fold) for fold in snapshot['folds']]]
            if snapshot.get('stage') == 'smoke':
                command.append('--smoke')
        elif snapshot.get('kind') == 'mirepnet_t2s_allsets_v1':
            command = [training_python, '-B', '-m',
                       'experiments.distill.run_mirepnet_t2s_loso',
                       '--config', snapshot['config'], '--resolved', snapshot['resolved'],
                       '--mode', snapshot['stage'], '--dataset', snapshot['dataset'],
                       '--seed', str(snapshot['seed']), '--fold', str(snapshot['fold']),
                       '--gpu', '0', '--progress', str(folder / 'progress.json'),
                       '--stop-file', str(folder / 'stop'),
                       '--expected-config-sha256', snapshot['config_sha256'],
                       '--expected-resolved-sha256', snapshot['resolved_sha256'],
                       '--expected-implementation-sha256', snapshot['implementation_sha256']]
        elif snapshot.get('kind') == 'cbramod_t2s_full_feature_loso_v1':
            bootstrap = (
                'import torch,sys; torch.set_num_threads(1); '
                'from experiments.distill.run_cbramod_t2s_full_feature_loso import main; '
                'raise SystemExit(main(sys.argv[1:]))')
            command = [training_python, '-B', '-c', bootstrap,
                       '--config', snapshot['config'], '--seed', str(snapshot['seed']),
                       '--run-id', snapshot['run_id'], '--gpu', '0', '--progress',
                       str(folder / 'progress.json'), '--stop-file', str(folder / 'stop'),
                       '--folds', *[str(fold) for fold in snapshot['folds']]]
            if snapshot.get('stage') == 'smoke':
                command.append('--smoke')
        elif snapshot.get('kind') == 'cbramod_ifnet_trainable_adapter_loso_v2':
            command = [training_python, '-B', '-m',
                       'experiments.distill.run_cbramod_ifnet_trainable_adapter_loso',
                       '--config', snapshot['config'],
                       '--config-sha256', snapshot['config_sha256'],
                       '--run-id', snapshot['run_id'],
                       '--run-id-prefix', snapshot['run_id_prefix'],
                       '--seed', str(snapshot['seed']), '--fold', str(snapshot['fold']),
                       '--gpu', '0', '--progress', str(folder / 'progress.json'),
                       '--stop-file', str(folder / 'stop')]
            if snapshot.get('stage') == 'smoke':
                command.append('--smoke')
            elif snapshot.get('stage') == 'evaluate':
                command = [training_python, '-B', '-m',
                           'experiments.distill.run_cbramod_ifnet_trainable_adapter_loso',
                           '--config', snapshot['config'],
                           '--config-sha256', snapshot['config_sha256'],
                           '--run-id-prefix', snapshot['run_id_prefix'],
                           '--gpu', '0', '--progress', str(folder / 'progress.json'),
                           '--stop-file', str(folder / 'stop'), '--evaluate']
        elif snapshot.get('kind') == 'cbramod_ifnet_dual_adapter_loso_v3':
            command = [training_python, '-B', '-m',
                       'experiments.distill.run_cbramod_ifnet_dual_adapter_loso',
                       '--config', snapshot['config'],
                       '--config-sha256', snapshot['config_sha256'],
                       '--run-id-prefix', snapshot['run_id_prefix'],
                       '--gpu', '0', '--progress', str(folder / 'progress.json'),
                       '--stop-file', str(folder / 'stop')]
            if snapshot.get('stage') == 'evaluate':
                command.append('--evaluate')
            else:
                command.extend(['--run-id', snapshot['run_id'],
                                '--seed', str(snapshot['seed']),
                                '--fold', str(snapshot['fold'])])
                if snapshot.get('stage') == 'smoke':
                    command.append('--smoke')
        else:
            command = [training_python, '-B', '-m',
                       'experiments.distill.run_distill', '--snapshot', str(folder / 'spec.json'),
                       '--progress', str(folder / 'progress.json'),
                       '--out_csv', str(folder / 'results.csv'), '--log_file', str(log),
                       '--gpu', '0', '--stop-file', str(folder / 'stop'), '--resume']
        child_environment = os.environ.copy()
        if snapshot.get('kind') in {
                'dml_ds_hfd_004', 'hfd_fewshot_004', 'hfd_loso_004', 'dml_cross_mcc_loso', 'adaboost_loso', 'sample_utility_adaptive_weight', 'fewshot_structure_kd',
                'e2_ifnet_distill_boost_ensemble_v1',
                'neurogpt_loso', 'neurogpt_ifnet_kd_loso',
                'neurogpt_mcc_diffkd_loso_v1',
                'cbramod_channel_feature_alignment', 'student_aware_diffusion_prior_v1',
                'mcc_diffkd_loso_v1', 'mcc_diffkd_cbramod_loso_v1',
                'cbramod_meanpool_mcc_diffkd_loso_v1',
                'cbramod_t2s_full_feature_loso_v1', 'mirepnet_t2s_allsets_v1',
                 'cbramod_ifnet_trainable_adapter_loso_v2',
                 'cbramod_ifnet_dual_adapter_loso_v3'}:
            # Keep this pilot GPU-bound and avoid oversubscribing the shared
            # host while several LOSO seeds are queued concurrently.
            for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                         'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
                         'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                         'BIGSMALLCOLLAB_CPU_THREADS', 'TORCH_NUM_INTEROP_THREADS'):
                child_environment[name] = '1'
            child_environment['TORCH_NUM_THREADS'] = '1'
        # Pin the physical GPU by UUID. CUDA ordinal zero then refers to that
        # same device in both the student and its teacher-cache subprocesses.
        child_environment['CUDA_VISIBLE_DEVICES'] = gpu_uuid
        child_environment['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        atomic_json(folder / f'attempt_{attempt:03d}.json', {
            'command': command, 'started_at': utc_now(), 'gpu': args.gpu,
            'gpu_uuid': gpu_uuid, 'python': training_python,
            'cpu_thread_limit': child_environment.get('BIGSMALLCOLLAB_CPU_THREADS'),
            'snapshot_sha256': state['snapshot_sha256']})

        def request_stop(signum, frame):
            # Never relay signals to a GPU process: request a clean fold boundary.
            (folder / 'stop').touch()

        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, request_stop)
        child = None
        try:
            with console.open('a', encoding='utf-8') as stream:
                child = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=stream,
                                         stderr=subprocess.STDOUT, start_new_session=True,
                                         env=child_environment,
                                         pass_fds=(run_lock.fileno(),))
                with store.lock():
                    state = store.load(args.job)
                    state['child'] = process_identity(child.pid)
                    store.save(state)
                returncode = child.wait()
            progress, _ = progress_for(store, state)
            if (returncode == 0 and snapshot.get('kind') == 'neurogpt_ifnet_kd_loso'
                    and neurogpt_ifnet_kd_result_complete(snapshot)):
                status = 'completed'
                message = 'identity-matched NeuroGPT source cache and IFNet target predictions completed'
            elif (returncode == 0 and snapshot.get('kind') == 'neurogpt_loso'
                    and neurogpt_result_complete(snapshot)):
                status = 'completed'
                message = 'identity-matched NeuroGPT manifest and predictions completed'
            elif progress.get('status') == 'completed' and returncode == 0:
                status, message = 'completed', 'all requested folds completed'
            elif returncode == 75 or progress.get('status') == 'paused':
                status, message = 'paused', 'paused after current fold; resume preserves completed folds'
            else:
                status = 'failed'
                message = f'runner exited {returncode}; see {console.name} and {log.name}'
        except Exception as exc:
            if child is not None and child.poll() is None:
                # Leave the independently running child visible. The inherited
                # job lock also protects it if even this state write fails.
                with store.lock():
                    state = store.load(args.job)
                    state.update(status='running', worker=None,
                                 child=process_identity(child.pid),
                                 message=f'worker exited while child continues: {exc}')
                    store.save(state)
                return 1
            returncode = -1
            status, message = 'failed', f'worker error: {type(exc).__name__}: {exc}'
        with store.lock():
            state = store.load(args.job)
            state.update(status=status, message=message, returncode=returncode,
                         child=None, worker=None, launcher=None)
            if status == 'completed' and snapshot.get('kind') in {
                    'dml_ds_hfd_004', 'hfd_fewshot_004', 'hfd_loso_004', 'dml_cross_mcc_loso', 'adaboost_loso', 'sample_utility_adaptive_weight', 'fewshot_structure_kd',
                    'e2_ifnet_distill_boost_ensemble_v1',
                    'neurogpt_loso', 'neurogpt_ifnet_kd_loso',
                    'neurogpt_mcc_diffkd_loso_v1',
                    'cbramod_channel_feature_alignment', 'student_aware_diffusion_prior_v1',
                    'mcc_diffkd_loso_v1', 'mcc_diffkd_cbramod_loso_v1',
                    'cbramod_meanpool_mcc_diffkd_loso_v1',
                    'cbramod_t2s_full_feature_loso_v1', 'mirepnet_t2s_allsets_v1',
                    'cbramod_ifnet_trainable_adapter_loso_v2',
                    'cbramod_ifnet_dual_adapter_loso_v3'}:
                state['log_registration'] = {
                    'status': 'skipped',
                    'reason': (
                        'DML-DS+HFD few-shot has a dedicated paired report'
                        if snapshot.get('kind') == 'dml_ds_hfd_004' else
                        'HFD few-shot has a dedicated paired report'
                        if snapshot.get('kind') == 'hfd_fewshot_004' else
                        'HFD LOSO has a dedicated paired report'
                        if snapshot.get('kind') == 'hfd_loso_004' else
                        'DML Cross-MCC has a dedicated report and is not an exp_log tuning row'
                        if snapshot.get('kind') == 'dml_cross_mcc_loso' else
                        'AdaBoost LOSO uses one experiment seed and is not entered in the three-seed tuning log'
                        if snapshot.get('kind') == 'adaboost_loso' else
                        'few-shot results are kept separate from the LOSO docs/exp_log.csv'
                        if snapshot.get('kind') == 'fewshot_structure_kd' else
                        'NeuroGPT LOSO is summarized separately and is not an exp_log tuning row'
                        if snapshot.get('kind') == 'neurogpt_loso' else
                        'NeuroGPT->IFNet KD has a dedicated report and is not an exp_log tuning row'
                        if snapshot.get('kind') == 'neurogpt_ifnet_kd_loso' else
                        'NeuroGPT MCC+DiffKD LOSO has a dedicated report; not an exp_log tuning row'
                        if snapshot.get('kind') == 'neurogpt_mcc_diffkd_loso_v1' else
                        'CBraMod channel-feature results are not tuning-log entries'
                        if snapshot.get('kind') == 'cbramod_channel_feature_alignment' else
                        'single-seed MCC-DiffKD LOSO is summarized separately, not registered in the three-seed tuning log'
                        if snapshot.get('kind') == 'mcc_diffkd_loso_v1' else
                        'CBraMod MCC-DiffKD LOSO is summarized separately, not registered in docs/exp_log.csv'
                        if snapshot.get('kind') == 'mcc_diffkd_cbramod_loso_v1' else
                        'CBraMod mean-pool feature alignment is summarized with its paired three-channel ablation'
                        if snapshot.get('kind') == 'cbramod_meanpool_mcc_diffkd_loso_v1' else
                        'CBraMod full-feature T2S LOSO has a dedicated report; it is not an exp_log tuning row'
                        if snapshot.get('kind') == 'cbramod_t2s_full_feature_loso_v1' else
                        'CBraMod trainable-adapter V2 has a dedicated report; it is not an exp_log tuning row'
                        if snapshot.get('kind') == 'cbramod_ifnet_trainable_adapter_loso_v2' else
                        'CBraMod dual-adapter V3 has a dedicated report; it is not an exp_log tuning row'
                        if snapshot.get('kind') == 'cbramod_ifnet_dual_adapter_loso_v3' else
                        'E2 ensemble-to-IFNet pilot has a dedicated report; it is not an exp_log tuning row'
                        if snapshot.get('kind') == 'e2_ifnet_distill_boost_ensemble_v1' else
                        'MIRepNet T2S has a dedicated paired baseline report'
                        if snapshot.get('kind') == 'mirepnet_t2s_allsets_v1' else
                        'student-aware diffusion LOSO is summarized by its dedicated post-training evaluator'
                        if snapshot.get('kind') == 'student_aware_diffusion_prior_v1' else
                        'adaptive pilot is registered after all requested seeds are summarized')}
            store.save(state)
        if status == 'completed':
            if snapshot.get('kind') == 'dml_cross_mcc_loso' and snapshot.get('stage') == 'preflight':
                try:
                    import yaml

                    config_bytes = Path(snapshot['config']).read_bytes()
                    if hashlib.sha256(config_bytes).hexdigest() != snapshot['config_sha256']:
                        raise ValueError('configuration changed after preflight')
                    config = yaml.safe_load(config_bytes)
                    enqueue_dml_cross_mcc_args(argparse.Namespace(
                        config=snapshot['config'], folds=config['folds'],
                        stage='all', root=str(store.root)))
                except Exception as exc:
                    print(f'[dml-cross-mcc] unable to queue full experiment: {exc}', flush=True)
            elif snapshot.get('kind') == 'dml_cross_mcc_loso' and snapshot.get('stage') == 'all':
                try:
                    import yaml

                    config_bytes = Path(snapshot['config']).read_bytes()
                    if hashlib.sha256(config_bytes).hexdigest() != snapshot['config_sha256']:
                        raise ValueError('configuration changed before reporting')
                    expected_folds = set(yaml.safe_load(config_bytes)['folds'])
                    with store.lock():
                        completed_folds = set()
                        for sibling in store.states():
                            spec_value = read_json(store.job_dir(sibling['id']) / 'spec.json', {})
                            sibling_snapshot = spec_value.get('snapshot', {})
                            if (sibling_snapshot.get('kind') == 'dml_cross_mcc_loso'
                                    and sibling_snapshot.get('stage') == 'all'
                                    and sibling_snapshot.get('config_sha256') == snapshot['config_sha256']
                                    and sibling['status'] == 'completed'):
                                completed_folds.add(sibling_snapshot['fold'])
                    if completed_folds == expected_folds:
                        with (folder / 'summary.log').open('a', encoding='utf-8') as stream:
                            subprocess.run(
                                [training_python, '-B', '-m',
                                 'experiments.bidir.summarize_dml_cross_mcc',
                                 '--config', snapshot['config']], cwd=PROJECT_ROOT,
                                check=True, env=child_environment, stdout=stream,
                                stderr=subprocess.STDOUT, timeout=600)
                        with store.lock():
                            state = store.load(args.job)
                            state['summary'] = {'status': 'completed', 'log': str(folder / 'summary.log')}
                            store.save(state)
                except Exception as exc:
                    with store.lock():
                        state = store.load(args.job)
                        state['summary'] = {'status': 'failed', 'reason': str(exc)}
                        store.save(state)
                    print(f'[dml-cross-mcc-summary] summary failed: {exc}', flush=True)
            elif snapshot.get('kind') == 'e2_ifnet_distill_boost_ensemble_v1':
                try:
                    with store.lock():
                        siblings = []
                        for sibling in store.states():
                            spec_value = read_json(store.job_dir(sibling['id']) / 'spec.json', {})
                            sibling_snapshot = spec_value.get('snapshot', {})
                            if (sibling_snapshot.get('kind') == 'e2_ifnet_distill_boost_ensemble_v1'
                                    and sibling_snapshot.get('run_id') == snapshot['run_id']):
                                siblings.append(sibling)
                        expected_folds = sorted(int(x) for x in snapshot.get('folds', []))
                        completed_folds = sorted(
                            int(item.get('args', {}).get('folds', [-1])[0])
                            for item in siblings if item.get('status') == 'completed')
                        all_done = (len(siblings) == len(expected_folds)
                                    and completed_folds == expected_folds
                                    and all(item.get('status') == 'completed' for item in siblings))
                    if all_done:
                        evaluation_log = folder / 'post_evaluation.log'
                        with evaluation_log.open('a', encoding='utf-8') as stream:
                            subprocess.run(
                                [training_python, '-B', '-m',
                                 'experiments.distill.run_e2_ifnet_distill_boost_ensemble_loso',
                                 '--config', snapshot['config'],
                                 '--expected-config-sha256', snapshot['config_sha256'],
                                 '--run-id', snapshot['run_id'], '--evaluate'],
                                cwd=PROJECT_ROOT, check=True, env=child_environment,
                                stdout=stream, stderr=subprocess.STDOUT, timeout=3600)
                except Exception as exc:
                    print(f'[e2-ensemble-evaluation] training folds completed; '
                          f'post-training evaluation failed: {exc}', flush=True)
            elif snapshot.get('kind') == 'fewshot_structure_kd':
                try:
                    subprocess.run(
                        [training_python, '-B', '-m',
                         'experiments.distill.summarize_fewshot_structure_kd',
                         '--run-dir', snapshot['output_dir']],
                        cwd=PROJECT_ROOT, check=True, env=child_environment,
                        stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                        timeout=600)
                except Exception as exc:
                    print(f'[fewshot-summary] completed job retained; summary refresh '
                          f'failed: {exc}', flush=True)
            elif snapshot.get('kind') == 'neurogpt_loso':
                try:
                    # Each queue record is one cell. Refresh the shared report
                    # when no queued or active NeuroGPT cell remains for this run.
                    with store.lock():
                        pending = False
                        for sibling in store.states():
                            spec_value = read_json(store.job_dir(sibling['id']) / 'spec.json', {})
                            sibling_snapshot = spec_value.get('snapshot', {})
                            if (sibling_snapshot.get('kind') == 'neurogpt_loso'
                                    and sibling_snapshot.get('run_id') == snapshot['run_id']
                                    and sibling['status'] in {'pending', 'starting', 'running', 'stopping'}):
                                pending = True
                                break
                    if not pending:
                        subprocess.run(
                            [training_python, '-B', '-m',
                             'experiments.finetune.run_neurogpt_loso',
                             '--config', snapshot['config'], '--run-id', snapshot['run_id'],
                             '--summarize'], cwd=PROJECT_ROOT, check=True,
                            env=child_environment, stdout=subprocess.DEVNULL,
                            stderr=subprocess.STDOUT, timeout=600)
                except Exception as exc:
                    print(f'[neurogpt-summary] completed cell retained; summary refresh '
                          f'failed: {exc}', flush=True)
            elif snapshot.get('kind') == 'neurogpt_ifnet_kd_loso':
                try:
                    with store.lock():
                        pending = False
                        for sibling in store.states():
                            spec_value = read_json(store.job_dir(sibling['id']) / 'spec.json', {})
                            sibling_snapshot = spec_value.get('snapshot', {})
                            if (sibling_snapshot.get('kind') == 'neurogpt_ifnet_kd_loso'
                                    and sibling_snapshot.get('run_id') == snapshot['run_id']
                                    and sibling['status'] in {'pending', 'starting', 'running', 'stopping'}):
                                pending = True
                                break
                    if not pending:
                        subprocess.run(
                            [training_python, '-B', '-m',
                             'experiments.distill.run_neurogpt_ifnet_kd_loso',
                             '--config', snapshot['config'], '--run-id', snapshot['run_id'],
                             '--summarize'], cwd=PROJECT_ROOT, check=True,
                            env=child_environment, stdout=subprocess.DEVNULL,
                            stderr=subprocess.STDOUT, timeout=600)
                except Exception as exc:
                    print(f'[neurogpt-ifnet-kd-summary] completed cell retained; summary refresh '
                          f'failed: {exc}', flush=True)
            elif (snapshot.get('kind') == 'neurogpt_mcc_diffkd_loso_v1'
                  and snapshot.get('stage') != 'smoke'):
                try:
                    with store.lock():
                        siblings = []
                        for sibling in store.states():
                            spec_value = read_json(store.job_dir(sibling['id']) / 'spec.json', {})
                            sibling_snapshot = spec_value.get('snapshot', {})
                            if (sibling_snapshot.get('kind') == 'neurogpt_mcc_diffkd_loso_v1'
                                    and sibling_snapshot.get('run_group') == snapshot.get('run_group')
                                    and sibling_snapshot.get('stage') != 'smoke'):
                                siblings.append(sibling)
                        expected = {(int(seed), int(fold))
                                    for seed in snapshot.get('seeds', [])
                                    for fold in snapshot.get('folds', [])}
                        actual = {(int(item.get('args', {}).get('seed', -1)),
                                   int(item.get('args', {}).get('folds', [-1])[0]))
                                  for item in siblings if item.get('status') == 'completed'}
                        all_done = (len(siblings) == len(expected)
                                    and actual == expected
                                    and all(item.get('status') == 'completed' for item in siblings))
                    if all_done:
                        summary_log = folder / 'summary.log'
                        with summary_log.open('a', encoding='utf-8') as stream:
                            subprocess.run(
                                [training_python, '-B', '-m',
                                 'experiments.distill.run_neurogpt_ifnet_mcc_diffkd_loso',
                                 '--config', snapshot['config'],
                                 '--expected-config-sha256', snapshot['config_sha256'],
                                 '--summarize'], cwd=PROJECT_ROOT, check=True,
                                env=child_environment, stdout=stream,
                                stderr=subprocess.STDOUT, timeout=1800)
                except Exception as exc:
                    print(f'[neurogpt-mcc-diffkd-summary] folds completed; report refresh '
                          f'failed: {exc}', flush=True)
            elif snapshot.get('kind') not in {
                    'dml_ds_hfd_004', 'hfd_fewshot_004', 'hfd_loso_004', 'dml_cross_mcc_loso', 'sample_utility_adaptive_weight',
                    'e2_ifnet_distill_boost_ensemble_v1',
                    'cbramod_channel_feature_alignment',
                    'neurogpt_mcc_diffkd_loso_v1',
                    'student_aware_diffusion_prior_v1', 'mcc_diffkd_loso_v1',
                    'mcc_diffkd_cbramod_loso_v1', 'cbramod_meanpool_mcc_diffkd_loso_v1',
                    'cbramod_t2s_full_feature_loso_v1', 'mirepnet_t2s_allsets_v1',
                    'neurogpt_ifnet_kd_loso',
                     'cbramod_ifnet_trainable_adapter_loso_v2',
                     'cbramod_ifnet_dual_adapter_loso_v3'}:
                try:
                    register_job_log(store, args.job)
                except Exception as exc:
                    print(f'[experiment-log] registration failed; training completed: {exc}', flush=True)
        return 0 if status in {'completed', 'paused'} else 1


def mutate_job(store, action, job_ids):
    with store.lock():
        reconcile(store)
        if action in {'pause', 'resume'} and not job_ids:
            atomic_json(store.root / 'control.json', {'paused': action == 'pause',
                                                     'updated_at': utc_now()})
            return
        if not job_ids:
            raise ValueError(f'{action} requires at least one job ID')
        for job_id in job_ids:
            state = store.load(job_id)
            folder = store.job_dir(job_id)
            if action in {'retry', 'resume'}:
                if state['status'] not in {'failed', 'paused'}:
                    raise ValueError(f"cannot {action} {job_id}: status={state['status']}")
                (folder / 'stop').unlink(missing_ok=True)
                state.update(status='pending', message='queued to resume retained completed folds')
            elif action == 'stop':
                (folder / 'stop').touch()
                if state['status'] in ACTIVE:
                    state.update(status='stopping', message='stop requested; waiting for fold boundary')
                elif state['status'] == 'pending':
                    state.update(status='paused', message='paused before starting')
            elif action == 'cancel':
                if state['status'] in ACTIVE:
                    raise ValueError('stop the running job first; cancel does not kill processes')
                state.update(status='cancelled', message='cancelled by user; artifacts preserved')
            elif action == 'move':
                if state['status'] != 'pending':
                    raise ValueError('only pending jobs can be moved to the front')
                state['priority'] = min([s.get('priority', 0) for s in store.states()] or [0]) - 1
            store.save(state)


def show_status(store, as_json=False):
    with store.lock():
        reconcile(store)
        states = store.states()
        control = store.control()
    entries = []
    for state in states:
        progress, done = progress_for(store, state)
        entry = dict(state)
        spec = read_json(store.job_dir(state['id']) / 'spec.json', {})
        snapshot = spec.get('snapshot', {})
        if snapshot.get('kind') in {'neurogpt_loso', 'neurogpt_ifnet_kd_loso'}:
            expected = 1
            result_ok = (neurogpt_result_complete(snapshot)
                         if snapshot.get('kind') == 'neurogpt_loso'
                         else neurogpt_ifnet_kd_result_complete(snapshot))
            if state.get('status') == 'completed' and result_ok:
                done = 1
        entry['completed_cells'] = done
        expected = progress.get('total_cells')
        if expected is None:
            args = snapshot.get('args', {})
            keys = args.get('keys')
            if keys is None:
                datasets = snapshot.get('dataset_configs', {})
                fold_count = sum(int(cfg.get('num_subjects', 0)) for cfg in datasets.values())
            else:
                fold_count = len(keys)
            if snapshot.get('kind') == 'neurogpt_loso':
                fold_count = 1
            if fold_count and args.get('seeds') and args.get('methods'):
                expected = fold_count * len(args['seeds']) * len(args['methods'])
        entry['total_cells'] = expected
        entries.append(entry)
    manager = read_json(store.root / 'manager.json', {})
    manager_live = manager.get('status') == 'running' and process_alive(manager.get('process'))
    if as_json:
        print(json.dumps({'manager_running': manager_live, 'scheduling_paused': control['paused'],
                          'jobs': entries}, ensure_ascii=False, indent=2))
        return
    print(f"manager={'running' if manager_live else 'stopped'} scheduling={'paused' if control['paused'] else 'enabled'} root={store.root}")
    for state in entries:
        a = state.get('args', {})
        dataset = a.get('datasets') or a.get('dataset')
        teacher = a.get('teachers') or a.get('teacher')
        student = a.get('students') or a.get('student')
        parameters = ' '.join(f'{key}={a.get(key)}' for key in
                              ('seeds', 'methods', 'epochs', 'batch_size', 'lr',
                               'weight_decay', 'lam_kd', 'temperature', 'lam_mmd'))
        if (a.get('model') == 'neurogpt' and progress.get('steps')
                and progress.get('step') is not None):
            parameters += f" step={progress['step']}/{progress['steps']}"
        print(f"{state['id']} {state['status']:9s} GPU={state.get('gpu')} "
              f"UUID={state.get('gpu_uuid') or '-'} "
              f"folds={state['completed_cells']}/{state['total_cells'] or '?'} "
              f"{dataset} {teacher}->{student} {parameters}")
        if state['status'] == 'completed':
            registration = state.get('log_registration', {})
            print(f"  exp_log={registration.get('status', 'pending')} "
                  f"{registration.get('reason', '')}")
        if state.get('message'):
            print('  ' + state['message'])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    run = subparsers.add_parser(
        'run', help='dispatch trials when GPUs are idle or explicitly approved for sharing')
    run.add_argument('--root', '--queue-root', default=str(DEFAULT_ROOT))
    run.add_argument('--gpus', nargs='+', required=True, type=int)
    run.add_argument('--per-gpu', type=int, default=1)
    run.add_argument('--poll-seconds', type=float, default=15)
    run.add_argument('--max-used-mb', type=int, default=512)
    run.add_argument('--max-utilization', type=int, default=10)
    run.add_argument('--min-free-mb', type=int, default=2048)
    run.add_argument('--allow-shared', action='store_true',
                     help='allow external GPU processes only when configured load and free-memory limits pass')
    run.add_argument('--once', action='store_true', help=argparse.SUPPRESS)
    adaptive = subparsers.add_parser(
        'enqueue-adaptive-weight',
        help='queue the fixed replay or a YAML-configured adaptive-weight tuning run')
    adaptive.add_argument('--config', default=str(
        PROJECT_ROOT / 'configs/experiments/loso/sample_utility_adaptive_weight_wideband.yaml'))
    adaptive.add_argument('--seeds', nargs='+', type=int, default=[666, 667, 668])
    adaptive.add_argument('--root', '--queue-root', default=str(DEFAULT_ROOT))
    dml = subparsers.add_parser('enqueue-dml-cross-mcc',
                                help='queue validation-selected DML Cross-MCC LOSO folds')
    dml.add_argument('--config', default=str(
        PROJECT_ROOT / 'configs/experiments/loso/dml_cross_mcc.yaml'))
    dml.add_argument('--stage', choices=('preflight', 'all'), default='all')
    dml.add_argument('--folds', nargs='+', type=int, default=list(range(9)))
    dml.add_argument('--root', '--queue-root', default=str(DEFAULT_ROOT))
    adaboost = subparsers.add_parser(
        'enqueue-adaboost-loso',
        help='queue the fixed nine-fold MIRepNet-to-IFNet AdaBoost experiment')
    adaboost.add_argument('--config', default=str(
        PROJECT_ROOT / 'configs/experiments/loso/adaboost_mirepnet_ifnet.yaml'))
    adaboost.add_argument('--folds', nargs='+', type=int, default=list(range(9)),
                          help='zero-based target folds; default all nine')
    adaboost.add_argument('--run-id', default=None,
                          help='reuse an existing run ID; generated automatically by default')
    adaboost.add_argument('--root', '--queue-root', default=str(DEFAULT_ROOT))
    e2_distill = subparsers.add_parser(
        'enqueue-e2-ensemble-distill',
        help='queue fresh C/K/D IFNet students for E2 ensemble distillation')
    e2_distill.add_argument('--config', default=str(
        PROJECT_ROOT / 'configs/experiments/loso/e2_ifnet_distill_boost_ensemble_v1.yaml'))
    e2_distill.add_argument('--folds', nargs='+', type=int, default=list(range(9)),
                            help='zero-based target folds; default all nine')
    e2_distill.add_argument('--run-id', default=None)
    e2_distill.add_argument('--root', '--queue-root', default=str(DEFAULT_ROOT))
    neurogpt = subparsers.add_parser(
        'enqueue-neurogpt-loso',
        help='queue resumable author-checkpoint NeuroGPT LOSO cells')
    neurogpt.add_argument('--config', default=str(
        PROJECT_ROOT / 'configs/experiments/loso/neurogpt.yaml'))
    neurogpt.add_argument('--run-id', default=None)
    neurogpt.add_argument('--datasets', nargs='+')
    neurogpt.add_argument('--seeds', nargs='+', type=int)
    neurogpt.add_argument('--folds', nargs='+', type=int,
                          help='zero-based target subject IDs; default all per dataset')
    neurogpt.add_argument('--root', '--queue-root', default=str(DEFAULT_ROOT))
    neurogpt_kd = subparsers.add_parser(
        'enqueue-neurogpt-ifnet-kd',
        help='queue NeuroGPT teacher fine-tuning followed by IFNet vanilla KD')
    neurogpt_kd.add_argument('--config', default=str(
        PROJECT_ROOT / 'configs/experiments/loso/neurogpt_ifnet_kd_loso.yaml'))
    neurogpt_kd.add_argument('--run-id', default=None)
    neurogpt_kd.add_argument('--datasets', nargs='+')
    neurogpt_kd.add_argument('--seeds', nargs='+', type=int)
    neurogpt_kd.add_argument('--folds', nargs='+', type=int,
                             help='zero-based target subject IDs; default all per dataset')
    neurogpt_kd.add_argument('--root', '--queue-root', default=str(DEFAULT_ROOT))
    fewshot = subparsers.add_parser(
        'enqueue-fewshot-structure',
        help='queue the three calibration-only few-shot structure-KD methods')
    fewshot.add_argument('--config', default=str(
        PROJECT_ROOT / 'configs/experiments/fewshot/structure_kd.yaml'))
    fewshot.add_argument('--datasets', nargs='+')
    fewshot.add_argument('--teachers', nargs='+')
    fewshot.add_argument('--students', nargs='+')
    fewshot.add_argument('--seeds', nargs='+', type=int)
    fewshot.add_argument('--methods', nargs='+', choices=(
        'kd_proto', 'kd_relation', 'ea_kd'))
    fewshot.add_argument('--subjects', nargs='+', type=int,
                         help='zero-based subject IDs; default all subjects')
    fewshot.add_argument('--root', '--queue-root', default=str(DEFAULT_ROOT))
    status = subparsers.add_parser('status')
    status.add_argument('--root', '--queue-root', default=str(DEFAULT_ROOT))
    status.add_argument('--json', action='store_true')
    register = subparsers.add_parser('register', help='register complete results in docs/exp_log.csv')
    register.add_argument('jobs', nargs='*')
    register.add_argument('--root', '--queue-root', default=str(DEFAULT_ROOT))
    register.add_argument('--watch', action='store_true',
                          help='watch completed jobs without restarting the training manager')
    register.add_argument('--poll-seconds', type=float, default=15)
    for name in ('pause', 'resume', 'retry', 'stop', 'cancel', 'move'):
        command = subparsers.add_parser(name)
        command.add_argument('jobs', nargs='*')
        command.add_argument('--root', '--queue-root', default=str(DEFAULT_ROOT))
    worker = subparsers.add_parser('_worker', help=argparse.SUPPRESS)
    worker.add_argument('--root', required=True)
    worker.add_argument('--job', required=True)
    worker.add_argument('--gpu', type=int, required=True)
    worker.add_argument('--launch-token', required=True)
    args = parser.parse_args(argv)
    if args.command == 'register' and (not math.isfinite(args.poll_seconds) or
                                       args.poll_seconds <= 0):
        parser.error('poll-seconds must be positive and finite')
    if args.command == 'run' and (args.per_gpu < 1 or args.poll_seconds <= 0 or
                                  args.min_free_mb < 0 or args.max_used_mb < 0 or
                                  not 0 <= args.max_utilization <= 100 or
                                  any(gpu < 0 for gpu in args.gpus) or
                                  len(set(args.gpus)) != len(args.gpus)):
        parser.error('invalid concurrency, polling interval or GPU thresholds')
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        if args.command == 'run':
            return run_manager(args)
        if args.command == 'enqueue-dml-cross-mcc':
            return enqueue_dml_cross_mcc_args(args)
        if args.command == 'enqueue-adaptive-weight':
            return enqueue_adaptive_weight_args(args)
        if args.command == 'enqueue-adaboost-loso':
            return enqueue_adaboost_loso_args(args)
        if args.command == 'enqueue-e2-ensemble-distill':
            return enqueue_e2_ensemble_distill_args(args)
        if args.command == 'enqueue-neurogpt-loso':
            return enqueue_neurogpt_loso_args(args)
        if args.command == 'enqueue-neurogpt-ifnet-kd':
            return enqueue_neurogpt_ifnet_kd_args(args)
        if args.command == 'enqueue-fewshot-structure':
            return enqueue_fewshot_structure_args(args)
        if args.command == '_worker':
            return run_worker(args)
        if args.command == 'register' and args.watch:
            if args.jobs:
                raise ValueError('register --watch scans the entire queue; omit job IDs')
            return watch_registration(args)
        store = QueueStore(validated_root(args.root))
        if args.command == 'status':
            show_status(store, args.json)
        elif args.command == 'register':
            results = register_completed_logs(store, args.jobs, force=True)
            if not results:
                print('[experiment-log] no completed jobs selected', flush=True)
            return 1 if any(r and r.get('status') == 'error' for r in results.values()) else 0
        else:
            mutate_job(store, args.command, args.jobs)
            show_status(store)
        return 0
    except (ValueError, RuntimeError) as exc:
        print(f'[queue] error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
