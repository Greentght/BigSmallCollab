"""Verified Universal Brain EEG AP-FT pilot; no training is implicit in validation.

Run with the dedicated universal_brain Python. Subject arguments are zero-based.
See docs/universal_brain_apft.md for explicit differences from continuous NeuralBench.
"""
from __future__ import annotations

import os
for _thread in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_thread] = '1'

import argparse
import csv
from dataclasses import replace
import fcntl
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import sys
import tempfile
import time

# Support direct invocation without shadowing third-party modules in this directory.
_SCRIPT = Path(__file__).resolve()
sys.path = [p for p in sys.path if Path(p).resolve() != _SCRIPT.parent]
if str(_SCRIPT.parents[2]) not in sys.path:
    sys.path.insert(0, str(_SCRIPT.parents[2]))

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score
from neuralset.events.transforms.splitting import SklearnSplit

import config
from data import loso_source
from experiments.distill.run_fewshot_structure_kd import _split_subject
from experiments.storage import (PROJECT_ROOT, RESULTS_ROOT, REPORTS_ROOT, DATA_CACHE_ROOT,
                                 require_external_output, require_report_output)
from models.universal_brain.adapter import UniversalBrainAdapter, enforce_threads
from models.universal_brain.model import checkpoint_status
from models.universal_brain.montage import DATASET_CHANNELS, verify_montages, canonical_names

DATASETS = tuple(DATASET_CHANNELS)
EXT_DATASETS = ('BNCI2014001-4', 'BNCI2014004')
PILOT = 'universal_brain_pilot_v1'
ARTIFACT_ROOT = RESULTS_ROOT / PILOT
CACHE_ROOT = DATA_CACHE_ROOT / PILOT
REPORT_ROOT = REPORTS_ROOT / PILOT
PROTOCOL_FILE = PROJECT_ROOT / 'configs/protocols/fewshot_fixed.yaml'
CODE_FILES = ('experiments/finetune/run_universal_brain.py',
              'models/universal_brain/__init__.py', 'models/universal_brain/model.py',
              'models/universal_brain/adapter.py', 'models/universal_brain/montage.py',
              'models/universal_brain/preprocessing.py', 'configs/models/universal_brain.yaml',
              'models/universal_brain/compat.py',
              'data/loso_source.py', 'data/eeg_dataset.py', 'data/split.py', 'data/channels.py',
              'experiments/distill/run_fewshot_structure_kd.py',
              'experiments/finetune/labram_alexmi_broadband.py',
              'experiments/storage.py', 'config.py', 'configs/protocols/fewshot_fixed.yaml')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


RECIPE_OVERRIDES = ('lr', 'probe_epochs', 'probe_lr', 'weight_decay', 'label_smoothing',
                    'reference', 'bandpass_hz')


def resolved_config(args, dataset):
    """Omitted overrides preserve the exact original resolved dictionary."""
    cfg = config.load_model_config('universal_brain', dataset, args.protocol)
    for key in ('epochs', 'batch_size', *RECIPE_OVERRIDES):
        value = getattr(args, key, None)
        if value is not None:
            cfg[key] = None if key == 'reference' and value == 'none' else value
    if args.action == 'smoke':
        if args.epochs is None:
            cfg['epochs'] = 4
        cfg['batch_size'] = min(cfg['batch_size'], 2)
    return cfg


def execution_code_hashes():
    return {name: sha256(PROJECT_ROOT / name) for name in CODE_FILES}


def identity_code_hashes(args):
    """Verified additive CLI compatibility for the frozen schema-1 pilot.

    Only explicitly reviewed byte hashes can use the historical fingerprint.
    Actual execution hashes are always retained outside the numerical identity.
    New override flags use their actual source identity, even at default values.
    """
    hashes = execution_code_hashes()
    if not any(getattr(args, key, None) is not None for key in RECIPE_OVERRIDES):
        ledger = json.loads((PROJECT_ROOT / 'configs/models/universal_brain_identity_v1.json').read_text())
        # Keep the original frozen ledger byte-for-byte intact. This supplemental
        # ledger approves only reviewed additive parameter-support source bytes.
        extension = PROJECT_ROOT / 'configs/models/universal_brain_identity_tune_001_v1.json'
        entries = dict(ledger['additive_compatibility'])
        if extension.is_file():
            entries.update(json.loads(extension.read_text())['additive_compatibility'])
        for name, entry in entries.items():
            if hashes[name] in entry['approved_execution_sha256']:
                hashes[name] = entry['pilot_v1_sha256']
    return hashes


def write_json(path, value, *, report=False):
    path = require_report_output(path) if report else require_external_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
        temporary = stream.name
    os.replace(temporary, path)


def safe_component(value):
    if not value or Path(value).name != value or value in ('.', '..'):
        raise ValueError('tag must be one nonempty path component')
    return value


def protocol_settings():
    value = yaml.safe_load(PROTOCOL_FILE.read_text())
    expected = {'seeds': [666, 667, 668], 'calibration_fraction': .3,
                'test_fraction': .7, 'sample_rate': 250, 'time_seconds': 4.,
                'cpu_threads': 1, 'dataloader_workers': 0}
    for key, item in expected.items():
        if value.get(key) != item:
            raise ValueError(f'fewshot_fixed protocol changed: {key}')
    return value


def neuralbench_subject_split():
    # Actual installed implementation, including string sorting and adjusted val ratio.
    subjects = pd.DataFrame({'subject': [str(x) for x in range(1, 10)],
                             'timeline': [str(x) for x in range(1, 10)],
                             'type': 'Stimulus', 'start': 0., 'duration': 1.})
    result = SklearnSplit(split_by='subject', valid_split_ratio=.2,
                          test_split_ratio=.2, valid_random_state=33,
                          test_random_state=33)._run(subjects)
    return {split: sorted(int(x) - 1 for x in result.loc[result['split'] == split, 'subject'])
            for split in ('train', 'val', 'test')}


def source_root(dataset):
    name = 'BNCI2014001' if dataset == 'BNCI2014001-4' else dataset
    return Path('/data1/llx') / name / 'wide_fre_band'


def audit_source(dataset):
    """Read and hash the original export, without mutating it or caching EEG."""
    root = source_root(dataset)
    manifest_path = root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    loso_source._verify_files(root, manifest, ('X.npy', 'labels.npy', 'trials.csv'), dataset)
    for name in ('meta.csv', 'legacy_row_mapping.csv'):
        if name in manifest.get('files', {}):
            loso_source._verify_files(root, manifest, (name,), dataset)
    x = np.load(root / 'X.npy', mmap_mode='r', allow_pickle=False)
    trials = pd.read_csv(root / 'trials.csv', dtype={'trial_uid': str})
    labels = np.load(root / 'labels.npy', allow_pickle=False).astype(str)
    shape = manifest.get('source_shape', manifest.get('shape'))
    if list(x.shape) != shape or len(x) != len(trials) or len(x) != len(labels):
        raise ValueError('source shape/count mismatch')
    if not np.array_equal(labels, trials['class_name'].astype(str)):
        raise ValueError('source labels and trials disagree')
    if trials['trial_uid'].duplicated().any() or not np.array_equal(trials['source_row'], np.arange(len(x))):
        raise ValueError('source trial UIDs/row order invalid')
    fs = float(manifest.get('sampling_rate_hz', manifest.get('native_fs_hz', 0)))
    if fs <= 0 or x.shape[1] != len(DATASET_CHANNELS[dataset]):
        raise ValueError('native sample rate/channel count mismatch')
    names = manifest.get('channels')
    if isinstance(names, list) and canonical_names(names) != canonical_names(DATASET_CHANNELS[dataset]):
        raise ValueError('native channel order differs from source manifest')
    if 'native_fs_hz' in trials and set(trials['native_fs_hz']) != {fs}:
        raise ValueError('mixed source sample rates')
    tmin = float(manifest.get('moabb_tmin_s', manifest.get('paradigm_tmin_s', 0)))
    if 'epoch_tmin_s' in trials and set(trials['epoch_tmin_s']) != {tmin}:
        raise ValueError('mixed epoch starts')
    band = manifest.get('source_filter_hz')
    if band is None:
        record = manifest.get('source_filter', {})
        band = [record.get('fmin_hz'), record.get('fmax_hz')]
    if dataset == 'AlexMI':
        if manifest.get('preprocessing_order', [None])[0] != 'continuous_raw_0.1_to_75_Hz_order4_butterworth_iir_zero_phase':
            raise ValueError('AlexMI broadband filter provenance missing')
        band = [.1, 75.]
    expected_band = [0., 120.] if dataset == 'BNCI2014004' else [.1, 75.]
    if band != expected_band or tmin != 0.:
        raise ValueError('unverified broadband source band/epoch start')
    unit = manifest.get('source_unit', manifest.get('unit', ''))
    if 'microvolt' not in unit:
        raise ValueError('source unit is not documented as microvolts')
    info = {'directory': str(root), 'manifest_sha256': sha256(manifest_path),
            'shape': list(x.shape), 'sampling_rate_hz': fs,
            'epoch_post_cue_inclusive_s': [tmin, tmin + (x.shape[-1] - 1) / fs],
            'source_band_hz': band, 'unit_evidence': unit,
            'channel_order': canonical_names(DATASET_CHANNELS[dataset]),
            'channel_order_evidence': ('manifest channels' if isinstance(names, list) else
                                       'native MOABB BNCI channel order; manifest records channel count only'),
            'sessions': sorted(trials['session'].astype(str).unique().tolist()),
            'subject_trial_counts': {str(k): int(v) for k, v in trials.groupby('subject').size().items()}}
    return info, x, trials, manifest


def paper_window(dataset, audit):
    if dataset not in EXT_DATASETS:
        raise ValueError('neuralbench_ext supports only Tangermann 4-class and Leeb 2-class')
    start, duration = .5, (3. if dataset == 'BNCI2014001-4' else 4.)
    epoch_start, epoch_end = audit['epoch_post_cue_inclusive_s']
    if start < epoch_start or start + duration > epoch_end + 1e-10:
        raise ValueError(f'paper window [{start}, {start + duration}) exceeds source [{epoch_start}, {epoch_end}]')
    fs = audit['sampling_rate_hz']
    lo, hi = round((start - epoch_start) * fs), round((start + duration - epoch_start) * fs)
    return {'post_cue_half_open_s': [start, start + duration], 'slice': [lo, hi],
            'samples_200hz': round(duration * 200), 'duration': duration,
            'boundary_difference': None}


def load_paper(dataset):
    audit, x, trials, manifest = audit_source(dataset)
    window = paper_window(dataset, audit)
    if set(trials['subject']) != set(range(1, 10)):
        raise ValueError('paper protocol requires all nine subjects')
    expected_sessions = ({'0train', '1test'} if dataset == 'BNCI2014001-4'
                         else {'0train', '1train', '2train', '3test', '4test'})
    if set(audit['sessions']) != expected_sessions:
        raise ValueError('paper protocol requires all native sessions')
    classes = {'left_hand': 0, 'right_hand': 1}
    if dataset == 'BNCI2014001-4':
        classes.update(feet=2, tongue=3)
    if manifest['class_map'] != classes:
        raise ValueError('unexpected class labels')
    y = np.array([classes[name] for name in trials['class_name']], dtype=np.int64)
    if not np.array_equal(y, trials['label_id']):
        raise ValueError('source label_id mismatch')
    subjects = trials['subject'].to_numpy(dtype=np.int64) - 1
    uid = np.column_stack((subjects, trials.groupby('subject').cumcount()))
    split = neuralbench_subject_split()
    lo, hi = window['slice']
    payload = {}
    for role in ('train', 'val', 'test'):
        rows = np.flatnonzero(np.isin(subjects, split[role]))
        payload[role] = {'x': np.asarray(x[rows, :, lo:hi], dtype=np.float32), 'y': y[rows],
                         'uid': uid[rows], 'trial_uid': trials['trial_uid'].to_numpy()[rows]}
    return payload, {'source': audit, 'window': window, 'subjects_zero_based': split}


def load_fewshot(dataset, subject, seed):
    fixed = protocol_settings()
    source = loso_source.load_dataset_subjects(dataset, [subject])
    audit, _, _, _ = audit_source(dataset)
    if dataset == 'AlexMI':
        # Preserve the canonical splitter's identifiers and ordering, but replace
        # unverifiable legacy EEG with the existing verified broadband variant.
        # A checked physical legacy->broadband mapping makes this explicit.
        from experiments.finetune.labram_alexmi_broadband import load_alexmi_broadband
        from mne.filter import resample
        broadband = load_alexmi_broadband()
        root = source_root(dataset)
        mapping = pd.read_csv(root / 'legacy_row_mapping.csv')
        if not mapping['paired_verified'].astype(str).str.lower().eq('true').all():
            raise ValueError('AlexMI physical trial pairing is not verified')
        expected_rows = mapping.loc[(mapping['subject'] == subject + 1)
                                    & mapping['class_name'].isin(['feet', 'right_hand'])]
        selected = np.flatnonzero(broadband.subjects == subject)
        if (not np.array_equal(expected_rows['source_row'], expected_rows['legacy_raw_row'])
                or not np.array_equal(source.y, broadband.y[selected])):
            raise ValueError('AlexMI broadband/canonical row pairing differs')
        raw = resample(broadband.x[selected], up=125, down=256, axis=2,
                       n_jobs=1, verbose=False)[..., :750]
        raw = np.concatenate((raw, raw[..., :250]), axis=2).astype(np.float32)
        source = replace(source, x=raw, source_manifest_sha256=audit['manifest_sha256'],
                         identity=dict(source.identity, broadband_source=audit,
                                       canonical_uids_preserved=True))
    split = _split_subject(source, dataset, subject, seed,
                           fixed['calibration_fraction'], fixed['test_fraction'])
    payload = {role: {'x': split[f'x_{part}_raw'], 'y': split[f'y_{part}'],
                      'uid': split[f'uid_{part}'], 'trial_uid': split[f'trial_uid_{part}']}
               for role, part in (('train', 'cal'), ('test', 'test'))}
    return payload, {'source': audit, 'canonical_source_identity': source.identity,
                     'canonical_manifest_sha256': source.source_manifest_sha256,
                     'window': {'duration': 4., 'samples_200hz': 800,
                                'alexmi_repeat_first_second': dataset == 'AlexMI'},
                     'protocol_sha256': sha256(PROTOCOL_FILE)}


def overlap_disclosure(dataset, protocol):
    study = {'BNCI2014001': 'Tangermann2012Review', 'BNCI2014001-4': 'Tangermann2012Review',
             'BNCI2014004': 'Leeb2007Brain'}.get(dataset)
    return {'status': 'potential_overlap_unverified_release_membership',
            'study_in_public_pretraining_recipe': study,
            'release_caveat': 'v0.1 base uses a subset; config.json does not identify training subjects',
            'evaluation_caveat': ('Upstream intends to exclude NeuralBench test subjects; not independently verified for this release.'
                                  if protocol == 'neuralbench_ext' else
                                  'Within-subject random test trials are not covered by NeuralBench subject holdouts; pretraining overlap cannot be excluded.'),
            'unseen_pretraining_test_claim': False}


def runtime_evidence():
    import neuralbench.modules
    import neuralbench.pl_module
    import neuralbench.utils
    import neuraltrain.optimizers.base
    import neuralset.extractors.neuro
    import neuralset.extractors.channels
    import neuralset.events.transforms.splitting
    import neuraltrain.pretrain.encoder
    import universal_brain.checkpoints
    from models.universal_brain.compat import needs_compatibility
    modules = (neuralbench.modules, neuralbench.pl_module, neuralbench.utils,
               neuraltrain.optimizers.base, neuralset.extractors.neuro,
               neuralset.extractors.channels, neuralset.events.transforms.splitting,
               neuraltrain.pretrain.encoder, universal_brain.checkpoints)
    return {'versions': {name: version(name) for name in ('universal-brain', 'neuralbench',
                                                        'neuraltrain', 'neuralset', 'torch',
                                                        'numpy', 'mne', 'scikit-learn')},
            'upstream_sha256': {m.__name__: sha256(m.__file__) for m in modules},
            'encoder_backend': 'torch26_sdpa_compatible_titan' if needs_compatibility() else 'upstream_titan',
            'cpu_threads': 1, 'dataloader_workers': 0}


def wait_for_gpu(gpu):
    """Use the shared utilization/memory/worker gates before CUDA registration."""
    from experiments.bidir.gpu_dispatch import snapshot, eligible_gpus, settings
    from experiments.bidir.queue_nine_tuning import RESOURCE_LOCK, workers
    policy = settings()
    RESOURCE_LOCK.parent.mkdir(parents=True, exist_ok=True)
    while True:
        with RESOURCE_LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            active = workers()
            active.pop(os.getpid(), None)
            # Include pilot workers before they register CUDA, too.
            for path in Path('/proc').glob('[0-9]*/cmdline'):
                try:
                    argv = path.read_bytes().decode().split('\0')
                    if int(path.parent.name) == os.getpid() or '--gpu' not in argv:
                        continue
                    if ('experiments.finetune.run_universal_brain' in argv
                            or str(_SCRIPT) in argv):
                        active[int(path.parent.name)] = {'gpu': int(argv[argv.index('--gpu') + 1])}
                except (OSError, ValueError, UnicodeDecodeError):
                    continue
            devices = snapshot()
            choices = eligible_gpus(devices, active, policy, preferred_gpu=gpu)
            if len(active) < policy['shared_workers_limit'] and choices:
                # Keep the common lock until this process appears to nvidia-smi.
                torch.cuda.set_device(gpu)
                torch.empty(1, device=f'cuda:{gpu}')
                torch.cuda.synchronize(gpu)
                return {'policy': policy, 'selected': choices[0], 'shared_workers_before': len(active)}
        print(f'waiting for GPU {gpu}: utilization/process/memory/shared-worker policy', flush=True)
        time.sleep(10)


def metrics(y, prediction):
    return {'accuracy_pct': float(np.mean(y == prediction) * 100),
            'balanced_accuracy_pct': float(balanced_accuracy_score(y, prediction) * 100),
            'kappa': float(cohen_kappa_score(y, prediction)) if len(np.unique(y)) > 1 else None,
            'n': len(y)}


def export_artifact(path, *, feats, logits, block, protocol):
    path = require_external_output(path)
    # Prediction/feature caches physically live in the cache tree.
    if DATA_CACHE_ROOT.resolve() not in path.parents:
        raise ValueError('Hub artifacts must be under the external cache tree')
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('wb', dir=path.parent, delete=False) as stream:
        np.savez_compressed(stream, feats=feats.astype(np.float32), logits=logits.astype(np.float32),
                            y=block['y'], uid=block['uid'], sample_uid=block['uid'],
                            trial_uid=block['trial_uid'].astype(str),
                            split_policy=np.asarray('stratified_random_subject_30_70' if protocol == 'fewshot'
                                                    else 'neuralbench_subject_60_20_20'))
        temporary = stream.name
    os.replace(temporary, path)
    return {'path': str(path), 'sha256': sha256(path)}


def verify_completion(record, expected_identity=None):
    if digest_json(record['identity']) != record['identity_sha256']:
        raise ValueError('completion identity digest mismatch')
    if expected_identity is not None and record['identity'] != expected_identity:
        raise ValueError('completed experiment identity mismatch; choose a separate tag')
    for role, entry in record['artifacts'].items():
        path = require_external_output(entry['path'])
        if not path.is_file() or sha256(path) != entry['sha256']:
            raise ValueError(f'completed {role} predictions missing/changed; refusing retraining')
        with np.load(path, allow_pickle=False) as arrays:
            if (arrays['logits'].ndim != 2 or arrays['feats'].ndim != 2
                    or len(arrays['logits']) != len(arrays['y'])
                    or len(arrays['feats']) != len(arrays['y'])
                    or not np.isfinite(arrays['logits']).all()
                    or not np.isfinite(arrays['feats']).all()):
                raise ValueError('completed logits/features have invalid shape or non-finite values')
            if (not np.array_equal(arrays['uid'], record['identity']['splits'][role]['uid'])
                    or not np.array_equal(arrays['y'], record['identity']['splits'][role]['y'])
                    or arrays['trial_uid'].tolist() != record['identity']['splits'][role]['trial_uid']):
                raise ValueError('completed prediction UID/label mismatch')
    with np.load(record['artifacts']['test']['path'], allow_pickle=False) as arrays:
        observed = metrics(arrays['y'], arrays['logits'].argmax(1))
        if 'subject_metrics' in record:
            per_subject = []
            for subject in sorted(set(arrays['uid'][:, 0])):
                mask = arrays['uid'][:, 0] == subject
                per_subject.append({'subject': int(subject),
                                    **metrics(arrays['y'][mask], arrays['logits'].argmax(1)[mask])})
            if record['subject_metrics'] != per_subject:
                raise ValueError('subject metrics disagree with retained predictions')
        if 'predictions' in record:
            expected = {'trial_uid': arrays['trial_uid'].tolist(), 'uid': arrays['uid'].tolist(),
                        'y_true': arrays['y'].tolist(), 'y_pred': arrays['logits'].argmax(1).tolist()}
            if record['predictions'] != expected:
                raise ValueError('JSON predictions disagree with retained Hub artifact')
    if observed != record['metrics']:
        raise ValueError('retained predictions disagree with completed metrics')


def run_cell(args, dataset, subject, seed, device):
    payload, source = (load_fewshot(dataset, subject, seed) if args.protocol == 'fewshot'
                       else load_paper(dataset))
    if args.action == 'smoke':
        payload = {role: {k: value[:2] for k, value in block.items()}
                   for role, block in payload.items()}
    cfg = resolved_config(args, dataset)
    checkpoint = Path(config.weight_path('universal_brain'))
    status = checkpoint_status(checkpoint)
    if not status['ready']:
        print(json.dumps({'status': 'waiting_for_weights', **status}), flush=True)
        return
    all_uids = [set(block['trial_uid']) for block in payload.values()]
    if any(len(block['trial_uid']) != len(set(block['trial_uid'])) for block in payload.values()):
        raise ValueError('duplicate split trial UID')
    if any(a & b for i, a in enumerate(all_uids) for b in all_uids[i + 1:]):
        raise ValueError('overlapping train/validation/test UIDs')
    identity = {'schema': 1, 'model': 'universal_brain', 'dataset': dataset,
                'protocol': args.protocol, 'subject': subject, 'seed': seed,
                'smoke': args.action == 'smoke', 'training': cfg, 'source': source,
                'pretrained_sha256': sha256(checkpoint / 'model.safetensors'),
                'pretrained_config_sha256': sha256(checkpoint / 'config.json'),
                'code_sha256': identity_code_hashes(args),
                'dataset_config_sha256': sha256(PROJECT_ROOT / f'configs/datasets/{dataset}.yaml'),
                'runtime': {**runtime_evidence(), 'device_type': device.type,
                            'precision': cfg['precision_cuda'] if device.type == 'cuda' else cfg['precision_cpu'],
                            'gpu_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else None},
                'splits': {role: {key: block[key].tolist() for key in ('uid', 'trial_uid', 'y')}
                           for role, block in payload.items()}}
    identity_hash = digest_json(identity)
    cell = f'subject{subject + 1:02d}' if subject is not None else 'subject_split'
    tag = ('smoke_' if args.action == 'smoke' else '') + args.tag
    relative = Path(tag) / args.protocol / dataset / cell / f'seed{seed}'
    root = require_external_output(ARTIFACT_ROOT / relative)
    cache = require_external_output(CACHE_ROOT / relative)
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'cell.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        completion = root / 'completed.json'
        if completion.exists():
            verify_completion(json.loads(completion.read_text()), identity)
            # Recover a process interrupted after completion but before cleanup.
            for temporary in (root / 'training_state.pt', root / 'best.pt'):
                if temporary.is_file():
                    temporary.unlink()
            print(f'verified completed: {completion}', flush=True)
            return
        resume_path = root / 'training_state.pt'
        if (cache.exists() or (root / 'best.pt').exists()) and not resume_path.is_file():
            raise ValueError('pilot artifacts lack completion/resume identity; refusing retraining')
        if (resume_path.exists() or (root / 'best.pt').exists() or cache.exists()) and not args.resume:
            raise ValueError('interrupted cell exists; use --resume or a separate tag')
        random.seed(seed)
        np.random.seed(seed)
        torch.default_generator.manual_seed(seed)
        if device.type == 'cuda':
            torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        adapter = UniversalBrainAdapter(
            device=str(device), **dict(cfg, dataset_name=dataset, seed=seed,
                                       protocol=args.protocol, checkpoint_dir=str(checkpoint),
                                       source_band=source['source']['source_band_hz'],
                                       duration=source['window']['duration']))
        started = time.monotonic()
        # Test EEG is not preprocessed and never fits statistics until fitting ends.
        train_x = adapter.fit_preprocess(payload['train']['x'])
        validation = ((adapter.preprocess(payload['val']['x']), payload['val']['y'])
                      if 'val' in payload else None)
        model = adapter.build(config.load_dataset_config(dataset)['num_classes'])
        if args.protocol == 'fewshot':
            # For a single model, this is the fixed protocol's independent model
            # stream: DataLoader already owns its separate shuffle generator.
            dropout_seed = seed + int(protocol_settings()['model_dropout_seed_offset'])
            torch.default_generator.manual_seed(dropout_seed)
            if device.type == 'cuda':
                torch.cuda.manual_seed(dropout_seed)
        adapter.finetune(model, train_x, payload['train']['y'],
                         config.load_dataset_config(dataset)['num_classes'],
                         validation=validation, preprocessed=True, checkpoint_path=resume_path,
                         resume=args.resume and resume_path.exists(), identity_sha256=identity_hash)
        artifacts = {}
        subject_metrics = []
        predictions = None
        for role, block in payload.items():
            features, logits = adapter.predict_preprocessed(
                model, train_x if role == 'train' else adapter.preprocess(block['x']))
            hub_subject = subject if subject is not None else 'subject_split'
            hub_split = 'cal' if role == 'train' else role
            hub_path = cache / dataset / 'universal_brain' / f'{hub_subject}_{seed}_{hub_split}.npz'
            artifacts[role] = export_artifact(hub_path, feats=features,
                                              logits=logits, block=block, protocol=args.protocol)
            if role == 'test':
                score = metrics(block['y'], logits.argmax(1))
                predictions = {'trial_uid': block['trial_uid'].tolist(), 'uid': block['uid'].tolist(),
                               'y_true': block['y'].tolist(), 'y_pred': logits.argmax(1).tolist()}
                for key in sorted(set(block['uid'][:, 0])):
                    mask = block['uid'][:, 0] == key
                    subject_metrics.append({'subject': int(key), **metrics(block['y'][mask], logits.argmax(1)[mask])})
        record = {'identity': identity, 'identity_sha256': identity_hash, 'metrics': score,
                  'execution_code_sha256': execution_code_hashes(),
                  'encoder_backend': model.encoder_backend,
                  'predictions': predictions,
                  'subject_metrics': subject_metrics, 'artifacts': artifacts,
                  'preprocessing': adapter.preprocessor.provenance(),
                  'history': adapter.history, 'selected_epoch': adapter.selected_epoch,
                  'elapsed_seconds': time.monotonic() - started,
                  'pretraining_overlap': overlap_disclosure(dataset, args.protocol)}
        verify_completion(record, identity)
        write_json(completion, record)
        # Only this new pilot's temporary resume/best states are retired, after
        # retained prediction and completion validation. No existing model touched.
        for path in (resume_path, root / 'best.pt'):
            if path.is_file():
                path.unlink()
        print(json.dumps({'completed': str(completion), **score}), flush=True)


def summarize(args):
    rows, records, seen, recipes = [], [], set(), {}
    root = require_external_output(ARTIFACT_ROOT / safe_component(args.tag) / args.protocol)
    for path in sorted(root.glob('*/**/completed.json')):
        record = json.loads(path.read_text())
        identity = record['identity']
        if identity['dataset'] not in args.datasets or identity['smoke']:
            continue
        if identity['seed'] not in args.seeds:
            continue
        if args.subjects is not None and identity['subject'] not in args.subjects:
            continue
        verify_completion(record)
        recipe = {'training': identity['training'], 'pretrained_sha256': identity['pretrained_sha256'],
                  'code_sha256': identity['code_sha256'],
                  'source_manifest_sha256': identity['source']['source']['manifest_sha256']}
        if identity['dataset'] in recipes and recipes[identity['dataset']] != recipe:
            raise ValueError('cannot aggregate different recipes/source/code within one dataset')
        recipes[identity['dataset']] = recipe
        key = (identity['dataset'], identity['subject'], identity['seed'])
        if key in seen:
            raise ValueError('duplicate completed experiment cell')
        seen.add(key)
        records.append({'completion_path': str(path), 'identity_sha256': record['identity_sha256'],
                        'source': identity['source'], 'training': identity['training'],
                        'pretraining_overlap': record['pretraining_overlap']})
        for item in record['subject_metrics']:
            rows.append({'dataset': identity['dataset'], 'protocol': args.protocol,
                         'seed': identity['seed'], **item})
    aggregates = []
    for dataset in args.datasets:
        keys = (args.subjects if args.subjects is not None else
                list(range(config.load_dataset_config(dataset)['num_subjects'])))
        if args.protocol == 'neuralbench_ext':
            keys = neuralbench_subject_split()['test']
        entries = [row for row in rows if row['dataset'] == dataset]
        expected = {(seed, subject) for seed in args.seeds for subject in keys}
        observed = {(row['seed'], row['subject']) for row in entries}
        complete = expected == observed
        result = {'dataset': dataset, 'complete_requested_grid': complete,
                  'missing_seed_subjects': [list(pair) for pair in sorted(expected - observed)],
                  'seeds': args.seeds, 'subjects_zero_based': keys,
                  'accuracy_pct': None, 'balanced_accuracy_pct': None, 'kappa': None}
        if complete:
            for metric in ('accuracy_pct', 'balanced_accuracy_pct', 'kappa'):
                means = [np.mean([row[metric] for row in entries if row['seed'] == seed
                                  and row[metric] is not None]) for seed in args.seeds]
                result[metric] = float(np.mean(means)) if np.isfinite(means).all() else None
        aggregates.append(result)
    destination = require_report_output(
        REPORT_ROOT / safe_component(args.tag) / args.protocol / 'summary.json').parent
    destination.mkdir(parents=True, exist_ok=True)
    notes = ('Accuracy and balanced accuracy are percentages; kappa is unscaled. '
             'Equal-weight subject mean within each seed, then equal-weight seed mean. '
             'Incomplete requested grids have blank aggregates. Subject IDs are zero-based. '
             'NeuralBench pooled-window scores are retained in each external completion record. '
             'Potential pretraining overlap is unverified; fewshot test trials are not protected by upstream subject holdouts.')
    summary = {'aggregation': notes, 'aggregates': aggregates, 'per_subject': rows, 'sources': records}
    write_json(destination / 'summary.json', summary, report=True)
    for filename, table, fields in (
        ('per_subject.csv', rows, ['dataset', 'protocol', 'seed', 'subject', 'accuracy_pct', 'balanced_accuracy_pct', 'kappa', 'n']),
        ('summary.csv', aggregates, ['dataset', 'complete_requested_grid', 'seeds', 'subjects_zero_based',
                                    'accuracy_pct', 'balanced_accuracy_pct', 'kappa', 'missing_seed_subjects'])):
        output = require_report_output(destination / filename)
        with output.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in table:
                writer.writerow({key: (f'{value:.2f}' if key.endswith('_pct') and value is not None else value)
                                 for key, value in row.items()})
    lines = ['# Universal Brain AP-FT pilot', '', notes, '',
             '| Dataset | Complete | Accuracy (%) | Balanced accuracy (%) | Kappa |',
             '|---|---|---|---|---|']
    for row in aggregates:
        values = ['' if row[k] is None else f'{row[k]:.2f}' for k in ('accuracy_pct', 'balanced_accuracy_pct', 'kappa')]
        lines.append(f"| {row['dataset']} | {row['complete_requested_grid']} | " + ' | '.join(values) + ' |')
    lines.extend(['', 'Pretraining recipe includes Tangermann2012Review and Leeb2007Brain. '
                  'Released base checkpoint membership and subject exclusions are not independently verified. '
                  'See summary.json for each source identity and disclosure.'])
    require_report_output(destination / 'summary.md').write_text('\n'.join(lines) + '\n')
    print(f'reports: {destination}', flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action', choices=('validate', 'smoke', 'train', 'summarize'), default='validate')
    parser.add_argument('--protocol', choices=('neuralbench_ext', 'fewshot'), default='fewshot')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS)
    parser.add_argument('--subjects', nargs='+', type=int, help='zero-based; fewshot only, defaults to all')
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--folder', help=argparse.SUPPRESS)  # shared-queue process reservation only
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--probe-epochs', type=int)
    parser.add_argument('--probe-lr', type=float)
    parser.add_argument('--weight-decay', type=float)
    parser.add_argument('--label-smoothing', type=float)
    parser.add_argument('--reference', choices=('none', 'car'), default=None,
                        help='optional per-trial CAR before notch/bandpass/resampling/scaling')
    parser.add_argument('--bandpass', dest='bandpass_hz', nargs=2, type=float,
                        metavar=('LOW', 'HIGH'), default=None,
                        help='MNE zero-phase FIR Hz; omitted preserves source-aware 0.1–75 Hz')
    parser.add_argument('--tag', default='pilot')
    args = parser.parse_args(argv)
    args.datasets = args.datasets or list(EXT_DATASETS if args.protocol == 'neuralbench_ext' else DATASETS)
    args.seeds = args.seeds or ([0, 1, 2] if args.protocol == 'neuralbench_ext' else [666, 667, 668])
    safe_component(args.tag)
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error('datasets and nonnegative seeds must be unique')
    if args.protocol == 'neuralbench_ext' and (any(x not in EXT_DATASETS for x in args.datasets) or args.subjects is not None):
        parser.error('neuralbench_ext needs all nine subjects of 001-4/004; --subjects is fewshot only')
    for dataset in args.datasets:
        if args.subjects is not None and (not args.subjects or len(set(args.subjects)) != len(args.subjects)
                or min(args.subjects) < 0 or max(args.subjects) >= config.load_dataset_config(dataset)['num_subjects']):
            parser.error(f'invalid zero-based subjects for {dataset}')
    if (args.epochs is not None and args.epochs <= 0) or (args.batch_size is not None and args.batch_size <= 0):
        parser.error('epochs and batch size must be positive')
    for key in ('lr', 'probe_lr', 'weight_decay', 'label_smoothing'):
        value = getattr(args, key)
        if value is not None and (not np.isfinite(value) or value < 0):
            parser.error(f'{key} must be finite and nonnegative')
    if any(getattr(args, key) == 0 for key in ('lr', 'probe_lr')):
        parser.error('learning rates must be positive')
    if args.probe_epochs is not None and args.probe_epochs < 0:
        parser.error('probe epochs must be nonnegative')
    if args.bandpass_hz is not None and (not np.isfinite(args.bandpass_hz).all()
            or not 0 < args.bandpass_hz[0] < args.bandpass_hz[1] < 125):
        parser.error('bandpass must satisfy 0 < LOW < HIGH < 125 Hz')
    if args.label_smoothing is not None and args.label_smoothing > 1:
        parser.error('label smoothing must be in [0, 1]')
    if args.protocol == 'neuralbench_ext' and args.epochs is not None and args.epochs > 40:
        parser.error('neuralbench_ext allows at most 40 epochs')
    return args


def main(argv=None):
    args = parse_args(argv)
    enforce_threads()
    if args.action == 'summarize':
        summarize(args)
        return
    if args.action == 'validate':
        findings = {'protocol': args.protocol, 'montages': verify_montages(),
                    'runtime': runtime_evidence(), 'sources': {},
                    'checkpoint': checkpoint_status(config.weight_path('universal_brain')),
                    'subject_split': neuralbench_subject_split() if args.protocol == 'neuralbench_ext' else None,
                    'overlap': {dataset: overlap_disclosure(dataset, args.protocol) for dataset in args.datasets}}
        for dataset in args.datasets:
            audit, _, _, _ = audit_source(dataset)
            findings['sources'][dataset] = audit
            if args.protocol == 'neuralbench_ext':
                findings['sources'][dataset]['paper_window'] = paper_window(dataset, audit)
            else:
                protocol_settings()
                # Verify the real canonical split and identities without training.
                subject = args.subjects[0] if args.subjects else 0
                payload, evidence = load_fewshot(dataset, subject, args.seeds[0])
                findings['sources'][dataset]['split_validation'] = {
                    'subject': subject, 'seed': args.seeds[0], 'identity': evidence,
                    'counts': {role: len(block['y']) for role, block in payload.items()},
                    'uid_hashes': {role: digest_json(block['uid'].tolist()) for role, block in payload.items()}}
        output = require_report_output(REPORT_ROOT / args.tag / args.protocol / 'validation.json')
        write_json(output, findings, report=True)
        print(json.dumps({'validated': str(output), 'checkpoint': findings['checkpoint']}, indent=2))
        return
    if not checkpoint_status(config.weight_path('universal_brain'))['ready']:
        print('waiting_for_weights: validation and synthetic unit tests remain available', flush=True)
        return
    device = torch.device('cpu' if args.gpu is None else f'cuda:{args.gpu}')
    if device.type == 'cuda':
        if args.folder is None:
            # Existing controllers count --folder/--gpu processes under results/bidir.
            # Advertise a resource-only reservation in argv without creating data there.
            reservation = RESULTS_ROOT / 'bidir/universal_brain_reservations' / str(os.getpid())
            os.execv(sys.executable, [sys.executable, '-B', '-m',
                     'experiments.finetune.run_universal_brain', *sys.argv[1:],
                     '--folder', str(reservation)])
        if not torch.cuda.is_available():
            raise RuntimeError('requested CUDA is unavailable')
        resource = wait_for_gpu(args.gpu)
        resource_path = (ARTIFACT_ROOT / (('smoke_' if args.action == 'smoke' else '') + args.tag)
                         / args.protocol / 'resource_dispatch.json')
        if resource_path.exists():
            # Extending a historical tag must preserve its original resource log.
            resource_path = resource_path.with_name(f'resource_dispatch_{os.getpid()}.json')
        write_json(resource_path, resource)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError('AP-FT requires CUDA bf16-mixed support')
    # Smoke is bounded to one cell and two examples per role, always separately tagged.
    datasets = args.datasets[:1] if args.action == 'smoke' else args.datasets
    seeds = args.seeds[:1] if args.action == 'smoke' else args.seeds
    for dataset in datasets:
        subjects = (args.subjects or list(range(config.load_dataset_config(dataset)['num_subjects'])))
        if args.protocol == 'neuralbench_ext':
            subjects = [None]
        elif args.action == 'smoke':
            subjects = subjects[:1]
        for subject in subjects:
            for seed in seeds:
                run_cell(args, dataset, subject, seed, device)


if __name__ == '__main__':
    main()
