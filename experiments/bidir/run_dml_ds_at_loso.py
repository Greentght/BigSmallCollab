"""Matched CE, DML-DS and online bidirectional AT on four-class LOSO.

No fixed-teacher checkpoints/targets are read. Source input caches are read-only.
Default CLI action resolves configuration; training requires --execute and --gpu.
"""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
             'TORCH_NUM_THREADS', 'TORCH_NUM_INTEROP_THREADS'):
    os.environ[_key] = '1'

import argparse
from contextlib import contextmanager
import csv
import fcntl
import hashlib
import io
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score

import config
from collab.attention_transfer_all import AttentionTransferAll, LAYERS
from collab.dcm import mutual_losses
from collab.dml_ds_heads import build_heads
from experiments.distill.mirepnet_t2s_data import load_inputs
from experiments.storage import (PROJECT_ROOT, LOSO_CACHE_ROOT, require_external_output,
                                 require_report_output, resolve_local_file)
from models import get_adapter

DEFAULT_CONFIG = PROJECT_ROOT / 'configs/experiments/loso/dml_ds_at.yaml'
CONDITIONS = ('none', 'ds_only', 'dml_kl', 'dml_ds', 'dml_ds_at')
NAMES = ('mirepnet', 'eegnet')
CODE_FILES = (
    'experiments/bidir/run_dml_ds_at_loso.py',
    'collab/dcm.py', 'collab/dml_ds_heads.py', 'collab/attention_transfer_all.py',
    'collab/cross_domain_features.py', 'config.py', 'experiments/storage.py',
    'data/loso_source.py', 'data/preproc.py', 'data/channels.py', 'models/base.py',
    'experiments/distill/mirepnet_t2s_data.py',
    'experiments/finetune/prepare_loso_alignment_inputs.py',
    'models/mirepnet/adapter.py', 'models/mirepnet/mlm.py',
    'models/eegnet/adapter.py', 'models/eegnet/residual_eegnet.py',
    'configs/models/mirepnet.yaml', 'configs/models/eegnet.yaml',
    'configs/datasets/BNCI2014001-4.yaml',
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def file_sha(path):
    result = hashlib.sha256()
    with Path(resolve_local_file(path)).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def state_sha(module):
    result = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        result.update(name.encode()); result.update(str(array.dtype).encode())
        result.update(str(array.shape).encode()); result.update(array.tobytes())
    return result.hexdigest()


def atomic_bytes(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    try:
        with temporary.open('wb') as stream:
            stream.write(value); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_bytes(require_report_output(path),
                 (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode())


def save_state(path, value):
    path = require_external_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    try:
        torch.save(value, temporary); os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def run_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def read_config(path=DEFAULT_CONFIG):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text())
    if (cfg['dataset'] != 'BNCI2014001-4' or cfg['pair'] != 'mirepnet_eegnet'
            or cfg['protocol'] != 'transductive_loso' or cfg['selected_session'] != '0train'
            or cfg['test_ea_policy'] != 'all_unlabeled_held_out_subject_trials'
            or cfg['evaluation'] != 'fixed_final_epoch_once_original_classifiers'
            or cfg['model_config_protocol'] != 'loso'
            or cfg['model_initialization'] != 'official_pretrained_big_random_small'):
        raise ValueError('Unexpected dataset, pair or LOSO protocol')
    if cfg['folds'] != list(range(9)) or cfg['seeds'] != [666, 667, 668]:
        raise ValueError('Formal scope requires all nine folds and seeds 666,667,668')
    if (not cfg['conditions'] or len(set(cfg['conditions'])) != len(cfg['conditions'])
            or not set(cfg['conditions']) <= set(CONDITIONS)):
        raise ValueError('Invalid or duplicate conditions')
    for name in ('epochs', 'batch_size', 'checkpoint_interval', 'ramp_epochs',
                 'expected_trials_per_subject'):
        if type(cfg[name]) is not int or cfg[name] <= 0:
            raise ValueError(f'{name} must be a positive integer')
    if cfg['batch_size'] < 2 or cfg['warmup_epochs'] < 0:
        raise ValueError('Invalid batch size or warmup')
    for name in ('temperature', 'alpha', 'lambda', 'at_weight', 'gradient_clip_norm'):
        if not math.isfinite(float(cfg[name])) or float(cfg[name]) < 0:
            raise ValueError(f'Invalid {name}')
    if cfg['temperature'] == 0 or cfg['gradient_clip_norm'] == 0:
        raise ValueError('Temperature and gradient clipping must be positive')
    if cfg['cpu_threads'] != 1 or cfg['num_workers'] != 0:
        raise ValueError('Use one CPU thread and zero loader workers')
    for role in ('teacher_training', 'student_training'):
        options = cfg[role]
        if (options['optimizer'] not in ('adam', 'adamw') or
                not math.isfinite(float(options['lr'])) or float(options['lr']) <= 0 or
                not math.isfinite(float(options['weight_decay'])) or float(options['weight_decay']) < 0):
            raise ValueError(f'Invalid {role}')
    if cfg['scheduling']['policy'] != 'memory_first':
        raise ValueError('GPU scheduling must be memory_first')
    if any(cfg['scheduling'][k] <= 0 for k in ('workers', 'min_free_gpu_mb', 'poll_seconds')):
        raise ValueError('Invalid scheduling limits')
    cfg['artifact_root'] = str(require_external_output(cfg['artifact_root']))
    cfg['report_root'] = str(require_report_output(Path(cfg['report_root']) / 'config_resolved.json').parent)
    cfg['_config_path'] = str(path)
    cfg['_config_sha256'] = file_sha(path)
    return cfg


def resolved_spec(cfg):
    """Read metadata and hashes only; no tensor inputs, writes or model builds."""
    options = []
    for name, key in zip(NAMES, ('teacher_training', 'student_training')):
        model = config.load_model_config(name, cfg['dataset'], 'loso')
        model.update(cfg[key])
        model.update(epochs=cfg['epochs'], batch_size=cfg['batch_size'], samples=1000,
                     in_channels=45 if name == 'mirepnet' else 22,
                     dataset_name=cfg['dataset'], skip_preprocess=True,
                     optimizer=cfg[key]['optimizer'], warmup_epochs=0,
                     lr_schedule='epoch_cosine', schedule_update='epoch_end')
        options.append(model)
    source = config.load_loso_dataset_config(cfg['dataset'])
    if (Path(source['source_directory']).resolve() != Path('/data/llx/BNCI2014001/wide_fre_band').resolve()
            or source['selected_session'] != cfg['selected_session']):
        raise ValueError('Source must be the canonical broadband 0train view')
    weight = Path(resolve_local_file(config.weight_path('mirepnet')))
    options[0]['pretrain'] = str(weight)
    input_manifests = {}
    for name in NAMES:
        path = LOSO_CACHE_ROOT / 'model_inputs' / cfg['dataset'] / name / 'manifest.json'
        input_manifests[name] = {'path': str(path), 'sha256': file_sha(path) if path.is_file() else None}
    spec = {'config': cfg, 'model_options': options,
            'code_sha256': {p: file_sha(PROJECT_ROOT / p) for p in CODE_FILES},
            'pretrained': {'path': str(weight), 'sha256': file_sha(weight)},
            'source_manifest_sha256': file_sha(Path(source['source_directory']) / 'manifest.json'),
            'input_manifests': input_manifests,
            'runtime': {'torch': str(torch.__version__), 'numpy': np.__version__,
                        'cuda_build': torch.version.cuda, 'python': sys.version.split()[0]},
            'layers': {name: list(LAYERS[name]) for name in NAMES},
            'evaluation_regime': 'transductive_loso', 'test_selection': False,
            'teacher_target_cache': 'unused_online_mutual_learning'}
    spec['sha256'] = digest(spec)
    return spec


def cell_paths(cfg, condition, fold, seed, smoke=False, smoke_tag="preflight"):
    if condition not in cfg['conditions'] or fold not in cfg['folds'] or seed not in cfg['seeds']:
        raise ValueError('Cell outside configured scope')
    if not smoke_tag.isalnum():
        raise ValueError('Smoke tag must be alphanumeric')
    suffix = (Path('smoke') / smoke_tag if smoke else Path('runs')) / condition / f'fold_{fold}' / f'seed_{seed}'
    artifact = require_external_output(Path(cfg['artifact_root']) / suffix)
    report = require_report_output(Path(cfg['report_root']) / suffix / 'evaluation.json').parent
    return artifact, report


def partition(subjects, uids, labels, fold, expected_count):
    subjects, uids, labels = np.asarray(subjects), np.asarray(uids).astype(str), np.asarray(labels)
    if len(subjects) != len(uids) or len(labels) != len(uids) or len(set(uids)) != len(uids):
        raise ValueError('Duplicate UIDs or inconsistent input lengths')
    if set(subjects.tolist()) != set(range(9)) or not 0 <= fold < 9:
        raise ValueError('Expected the complete nine-subject LOSO set')
    for subject in range(9):
        selected = subjects == subject
        if selected.sum() != expected_count or set(labels[selected].tolist()) != {0, 1, 2, 3}:
            raise ValueError('Incomplete subject trials or four-class labels')
    train = np.flatnonzero(subjects != fold)
    test = np.flatnonzero(subjects == fold)
    if set(uids[train]) & set(uids[test]):
        raise ValueError('Train/test UID overlap')
    return train, test


def load_data(cfg, spec, fold):
    big, small = load_inputs(cfg['dataset'], 'eegnet', auto_prepare=False)
    if big.source_manifest_sha256 != spec['source_manifest_sha256']:
        raise ValueError('Input source differs from the frozen broadband source')
    if [big.input_manifest_sha256, small.input_manifest_sha256] != [
            spec['input_manifests'][name]['sha256'] for name in NAMES]:
        raise ValueError('Model-input manifests differ from frozen provenance')
    train, test = partition(small.subjects, small.trial_uid, small.y, fold,
                            cfg['expected_trials_per_subject'])
    if tuple(big.x.shape[1:]) != (45, 1000) or tuple(small.x.shape[1:]) != (22, 1000):
        raise ValueError('Unexpected full-trial model-ready input shapes')
    identity = {'source_manifest_sha256': big.source_manifest_sha256,
                'input_manifest_sha256': [big.input_manifest_sha256, small.input_manifest_sha256],
                'input_identity': [big.identity, small.identity],
                'train_uid_sha256': digest(small.trial_uid[train].tolist()),
                'test_uid_sha256': digest(small.trial_uid[test].tolist()),
                'train_label_sha256': digest(small.y[train].tolist()),
                'test_label_sha256': digest(small.y[test].tolist()),
                'n_train': len(train), 'n_test': len(test),
                'train_subjects': sorted(set(small.subjects[train].tolist())),
                'test_subject': fold}
    # These are already model-ready inputs. Never repeat EA/filtering on the
    # concatenated source subjects, or call the adapters' preprocessing again.
    x = [torch.as_tensor(np.asarray(view.x[train]).copy(), dtype=torch.float32) for view in (big, small)]
    return {'train_x': x, 'train_y': torch.as_tensor(small.y[train], dtype=torch.long),
            'test_views': (big.x, small.x), 'test_rows': test,
            'test_y': np.asarray(small.y[test]), 'test_uid': np.asarray(small.trial_uid[test]),
            'train_uid': np.asarray(small.trial_uid[train]), 'identity': identity}


class ModelRNG:
    """Independent backbone/head dropout streams, also retained on resume."""
    def __init__(self, seed, device):
        self.device = torch.device(device)
        self.cpu = torch.Generator().manual_seed(seed).get_state()
        self.cuda = (torch.Generator(device=self.device).manual_seed(seed).get_state()
                     if self.device.type == 'cuda' else None)

    @contextmanager
    def use(self):
        devices = [self.device.index] if self.device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.set_rng_state(self.cpu)
            if self.cuda is not None:
                torch.cuda.set_rng_state(self.cuda, self.device)
            try:
                yield
            finally:
                self.cpu = torch.get_rng_state()
                if self.cuda is not None:
                    self.cuda = torch.cuda.get_rng_state(self.device)

    def state(self):
        return {'cpu': self.cpu, 'cuda': self.cuda}

    def load(self, state):
        self.cpu, self.cuda = state['cpu'], state['cuda']


def build(cfg, spec, seed, device, condition):
    adapters, models, heads, streams, head_streams, optimizers = [], [], [], [], [], []
    for name, options, model_seed in zip(NAMES, spec['model_options'], (seed, seed + 2017)):
        torch.manual_seed(model_seed)
        if device.type == 'cuda':
            torch.cuda.manual_seed_all(model_seed)
        adapter = get_adapter(name, device=device, **options)
        model = adapter.build(4)
        torch.manual_seed(model_seed + 50021)
        if device.type == 'cuda':
            torch.cuda.manual_seed_all(model_seed + 50021)
        head = build_heads(model, name, 4).to(device)
        params = list(model.parameters())
        if condition in ('ds_only', 'dml_ds', 'dml_ds_at'):
            params += list(head.parameters())
        optimizer = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[options['optimizer']](
            params, lr=float(options['lr']), weight_decay=float(options['weight_decay']))
        adapters.append(adapter); models.append(model); heads.append(head); optimizers.append(optimizer)
        streams.append(ModelRNG(model_seed + 40001, device))
        head_streams.append(ModelRNG(model_seed + 60013, device))
    return adapters, models, heads, optimizers, streams, head_streams


def at_ramp(epoch, cfg):
    return min(1., max(0., (epoch - cfg['warmup_epochs']) / cfg['ramp_epochs']))


def directional_losses(outputs, labels, condition, cfg):
    if condition == 'ds_only':
        return [F.cross_entropy(side[0], labels) + cfg['alpha'] * torch.stack([
            F.cross_entropy(z, labels) for z in side[1:]]).mean() for side in outputs]
    return mutual_losses(outputs, labels, 'dml_ds' if condition == 'dml_ds_at' else condition,
                         cfg['temperature'], cfg['alpha'], cfg['lambda'])


def check_at_gradients(maps, losses):
    for side in range(2):
        gradients = torch.autograd.grad(losses[side], maps[side] + maps[1-side],
                                        retain_graph=True, allow_unused=True)
        own, peer = gradients[:3], gradients[3:]
        if (any(g is None or not torch.isfinite(g).all() for g in own)
                or not any(g.abs().sum() > 0 for g in own)
                or any(g is not None for g in peer)):
            raise RuntimeError('AT gradient isolation failed')


def rng_state(device, generator, streams, head_streams):
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
            'generator': generator.get_state(), 'models': [s.state() for s in streams],
            'heads': [s.state() for s in head_streams]}


def restore_rng(saved, device, generator, streams, head_streams):
    random.setstate(saved['python']); np.random.set_state(saved['numpy'])
    torch.set_rng_state(saved['torch']); generator.set_state(saved['generator'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state(saved['cuda'], device)
    for stream, value in zip(streams, saved['models']): stream.load(value)
    for stream, value in zip(head_streams, saved['heads']): stream.load(value)


def batches(order, size):
    chunks = list(order.split(size))
    # Retain every trial while avoiding singleton BatchNorm batches.
    if len(chunks) > 1 and len(chunks[-1]) == 1:
        chunks[-2:] = [torch.cat(chunks[-2:])]
    return chunks


def train(cfg, spec, data, condition, fold, seed, device, artifact, report,
          *, smoke=False, stop_after=None, zero_at=False, stop_file=None, smoke_tag="preflight"):
    """One restartable cell; toy tests use this same training/evaluation loop."""
    device = torch.device(device)
    epochs = 2 if smoke else cfg['epochs']
    identity = {'spec_sha256': spec['sha256'], 'dataset': cfg['dataset'], 'pair': cfg['pair'],
                'condition': condition, 'fold': fold, 'seed': seed, 'smoke': smoke,
                'epochs': epochs, 'zero_at': zero_at, 'protocol': cfg['protocol'],
                'smoke_tag': smoke_tag if smoke else None,
                **data['identity']}
    saved_result = read_completed(cfg, spec, condition, fold, seed, smoke=smoke,
                                  expected_identity=identity, smoke_tag=smoke_tag)
    if saved_result is not None:
        return saved_result
    artifact.mkdir(parents=True, exist_ok=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    adapters, models, heads, opts, streams, head_streams = build(cfg, spec, seed, device, condition)
    feature = None
    try:
        initial = {'models': [state_sha(m) for m in models], 'heads': [state_sha(h) for h in heads]}
        if condition == 'dml_ds_at':
            feature = AttentionTransferAll(*models, *NAMES).to(device)
            if list(feature.parameters()): raise RuntimeError('AT must not add parameters')
        generator = torch.Generator().manual_seed(seed + 100003)
        state_path = artifact / 'training_state.pt'
        start, history = 0, []
        if state_path.exists():
            saved = torch.load(state_path, map_location='cpu', weights_only=False)
            if saved['identity'] != identity or saved['initial'] != initial:
                raise ValueError('Resume identity or initialization differs')
            for objects, key in ((models, 'models'), (heads, 'heads'), (opts, 'optimizers')):
                for obj, value in zip(objects, saved[key]): obj.load_state_dict(value)
            restore_rng(saved['rng'], device, generator, streams, head_streams)
            start, history = saved['epoch'], saved['history']
            if len(history) != start or not 0 <= start <= epochs:
                raise ValueError('Incomplete resume epoch history')
        with_ds = condition in ('ds_only', 'dml_ds', 'dml_ds_at')
        batch_size = cfg['batch_size']
        started = time.monotonic()
        for epoch in range(start, epochs):
            for module in models + heads: module.train()
            if feature: feature.train()
            ramp = (1. if smoke else at_ramp(epoch + 1, cfg)) if feature else 0.
            weight = 0. if zero_at else float(cfg['at_weight']) * ramp
            order = torch.randperm(len(data['train_y']), generator=generator)
            if smoke: order = order[:min(len(order), batch_size * 2)]
            sums, seen = np.zeros(4), 0
            shape_info, grad_checked = None, False
            used_lrs = [opt.param_groups[0]['lr'] for opt in opts]
            for batch_index, rows in enumerate(batches(order, batch_size)):
                labels = data['train_y'][rows].to(device)
                for opt in opts: opt.zero_grad(set_to_none=True)
                if feature: feature.clear()
                outputs = []
                for side, (adapter, model, head, x) in enumerate(zip(adapters, models, heads, data['train_x'])):
                    with streams[side].use():
                        _, logits = adapter.forward(model, x[rows].to(device))
                    with head_streams[side].use():
                        auxiliary = head(len(rows)) if with_ds else []
                    if not with_ds: head.features.clear()
                    outputs.append([logits] + auxiliary)
                if any(z.shape != (len(rows), 4) for side in outputs for z in side):
                    raise ValueError('Expected one four-class output per complete trial')
                losses = directional_losses(outputs, labels, condition, cfg)
                aux = [losses[0].new_zeros(()), losses[1].new_zeros(())]
                if feature:
                    maps = feature.take(len(rows))
                    shape_info = [[list(x.shape) for x in side] for side in maps]
                    if weight:
                        aux = [direction(maps[i], maps[1-i])[0]
                               for i, direction in enumerate(feature.directions)]
                        if batch_index == 0:
                            check_at_gradients(maps, aux); grad_checked = True
                loss = sum(losses) + weight * sum(aux)
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite mutual/AT loss')
                loss.backward()
                for opt in opts:
                    norm = torch.nn.utils.clip_grad_norm_(opt.param_groups[0]['params'],
                                                         cfg['gradient_clip_norm'], error_if_nonfinite=True)
                    if not torch.isfinite(norm): raise FloatingPointError('Nonfinite gradient')
                    opt.step()
                sums += np.asarray([x.detach().item() for x in losses + aux]) * len(rows)
                seen += len(rows)
                if feature: del maps
            for opt, options in zip(opts, spec['model_options']):
                for group in opt.param_groups:
                    group['lr'] = float(options['lr']) * .5 * (1 + math.cos(math.pi * (epoch + 1) / epochs))
            history.append({'epoch': epoch + 1, 'mean_losses': (sums / seen).tolist(),
                            'at_weight': weight, 'at_gradient_checked': grad_checked,
                            'feature_shapes': shape_info, 'learning_rates': used_lrs,
                            'batch_order_sha256': digest(data['train_uid'][order.numpy()].tolist()),
                            'examples_seen': seen})
            should_stop = (stop_after == epoch + 1 or (stop_file is not None and Path(stop_file).exists()))
            if (epoch + 1) % cfg['checkpoint_interval'] == 0 or epoch + 1 == epochs or should_stop:
                save_state(state_path, {'identity': identity, 'initial': initial, 'epoch': epoch + 1,
                    'history': history, 'models': [m.state_dict() for m in models],
                    'heads': [h.state_dict() for h in heads], 'optimizers': [o.state_dict() for o in opts],
                    'rng': rng_state(device, generator, streams, head_streams)})
            write_json(report / 'progress.json', {'identity': identity, 'epoch': epoch + 1,
                                                 'epochs': epochs, 'device': str(device)})
            print(f'{condition} fold={fold} seed={seed} epoch={epoch+1}/{epochs} losses={sums/seen}', flush=True)
            if should_stop: return None
        # Close all hooks before final inference: each model predicts independently.
        final_hashes = {'models': [state_sha(m) for m in models], 'heads': [state_sha(h) for h in heads]}
        for head in heads: head.close()
        if feature: feature.close()
        terminal_rng = rng_state(device, generator, streams, head_streams)
        if smoke:
            evaluation_x = data['train_x']
            evaluation_rows = np.arange(min(batch_size * 2, len(data['train_y'])))
            truth = data['train_y'][evaluation_rows].numpy()
            uids = data['train_uid'][evaluation_rows]
        else:
            evaluation_x, evaluation_rows = data['test_views'], data['test_rows']
            truth, uids = data['test_y'], data['test_uid']
        predictions = []
        with torch.no_grad():
            for adapter, model, x in zip(adapters, models, evaluation_x):
                model.eval(); parts = []
                for rows in np.array_split(evaluation_rows, max(1, math.ceil(len(evaluation_rows) / batch_size))):
                    batch = torch.as_tensor(np.asarray(x[rows]), dtype=torch.float32, device=device)
                    parts.append(adapter.forward(model, batch)[1].argmax(1).cpu().numpy())
                predictions.append(np.concatenate(parts))
        text = io.StringIO()
        writer = csv.writer(text); writer.writerow(['trial_uid', 'y_true', 'big_pred', 'small_pred'])
        writer.writerows(zip(uids.tolist(), truth.tolist(), predictions[0].tolist(), predictions[1].tolist()))
        prediction_path = require_report_output(report / 'predictions.csv')
        atomic_bytes(prediction_path, text.getvalue().encode())
        training = {'identity': identity, 'initial': initial, 'final': final_hashes, 'history': history}
        write_json(report / 'training.json', training)
        completion_path = artifact / 'completed_state.pt'
        save_state(completion_path, {'identity': identity, 'terminal_rng': terminal_rng,
                                    'initial': initial, 'final': final_hashes})
        result = {'identity': identity, 'initial': initial, 'final': final_hashes,
                  'evaluation_split': 'source_train_smoke' if smoke else 'held_out_subject',
                  'spec_sha256': spec['sha256'], 'prediction_count': len(truth),
                  'evaluation_uid_sha256': digest(uids.tolist()),
                  'predictions_sha256': file_sha(prediction_path),
                  'training_sha256': file_sha(report / 'training.json'),
                  'completed_state_sha256': file_sha(completion_path),
                  'runtime_seconds_this_attempt': time.monotonic() - started}
        for role, prediction in zip(('big', 'small'), predictions):
            result[role] = {'accuracy_pct': accuracy_score(truth, prediction) * 100.,
                            'balanced_accuracy_pct': balanced_accuracy_score(truth, prediction) * 100.,
                            'kappa': cohen_kappa_score(truth, prediction)}
        write_json(report / 'evaluation.json', result)
        read_completed(cfg, spec, condition, fold, seed, smoke=smoke, expected_identity=identity, smoke_tag=smoke_tag)
        state_path.unlink(missing_ok=True)
        return result
    finally:
        for head in heads: head.close()
        if feature: feature.close()


def read_completed(cfg, spec, condition, fold, seed, *, smoke=False, expected_identity=None, smoke_tag="preflight"):
    """Read complete metrics without model weights. Partial completions never retrain."""
    artifact, report = cell_paths(cfg, condition, fold, seed, smoke, smoke_tag)
    path = report / 'evaluation.json'
    if not path.exists():
        if (artifact / 'completed_state.pt').exists() or (report / 'training.json').exists():
            raise ValueError(f'Incomplete completion record; audit instead of retraining: {report}')
        return None
    result = json.loads(path.read_text())
    identity = result['identity']
    expected = (cfg['dataset'], cfg['pair'], condition, fold, seed, smoke, spec['sha256'])
    actual = tuple(identity[k] for k in ('dataset', 'pair', 'condition', 'fold', 'seed', 'smoke', 'spec_sha256'))
    if actual != expected or identity.get('smoke_tag') != (smoke_tag if smoke else None) or (expected_identity is not None and identity != expected_identity):
        raise ValueError('Completed result identity mismatch; refusing retraining')
    if (identity['epochs'] != (2 if smoke else cfg['epochs']) or
            identity['protocol'] != cfg['protocol'] or (not smoke and identity['zero_at'])):
        raise ValueError('Completed evaluation protocol or epoch budget differs')
    if (identity['n_test'] != cfg['expected_trials_per_subject'] or
            identity['n_train'] != 8 * cfg['expected_trials_per_subject'] or
            identity['train_subjects'] != sorted(set(range(9)) - {fold}) or
            identity['test_subject'] != fold):
        raise ValueError('Completed subject partition differs from the full LOSO fold')
    for file, expected_sha in ((report / 'predictions.csv', result['predictions_sha256']),
                              (report / 'training.json', result['training_sha256']),
                              (artifact / 'completed_state.pt', result['completed_state_sha256'])):
        if not file.is_file() or file_sha(file) != expected_sha:
            raise ValueError(f'Missing or changed completion dependency: {file}')
    with (report / 'predictions.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if (len(rows) != result['prediction_count'] or not rows or
            len({r['trial_uid'] for r in rows}) != len(rows) or
            digest([r['trial_uid'] for r in rows]) != result['evaluation_uid_sha256']):
        raise ValueError('Invalid prediction UID coverage')
    if not smoke and (len(rows) != identity['n_test'] or
                      result['evaluation_uid_sha256'] != identity['test_uid_sha256'] or
                      result['evaluation_split'] != 'held_out_subject'):
        raise ValueError('Evaluation is not the complete held-out subject')
    truth = np.asarray([int(r['y_true']) for r in rows])
    if not smoke and digest(truth.tolist()) != identity['test_label_sha256']:
        raise ValueError('Held-out prediction labels differ')
    for role in ('big', 'small'):
        pred = np.asarray([int(r[f'{role}_pred']) for r in rows])
        if not set(pred.tolist()) <= {0, 1, 2, 3} or not set(truth.tolist()) <= {0, 1, 2, 3}:
            raise ValueError('Prediction labels are outside the four-class task')
        metrics = {'accuracy_pct': accuracy_score(truth, pred) * 100.,
                   'balanced_accuracy_pct': balanced_accuracy_score(truth, pred) * 100.,
                   'kappa': cohen_kappa_score(truth, pred)}
        if not all(np.isfinite(result[role][key]) and np.isclose(value, result[role][key], rtol=0, atol=1e-9)
                   for key, value in metrics.items()):
            raise ValueError('Saved metrics differ from predictions')
    return result


def execute(cfg, spec, condition, fold, seed, gpu, *, smoke=False, stop_after=None,
            zero_at=False, stop_file=None, smoke_tag="preflight"):
    if (stop_after is not None or zero_at) and not smoke:
        raise ValueError('Diagnostic switches are smoke-only')
    if stop_after is not None and stop_after not in (1, 2):
        raise ValueError('Smoke stop epoch must be 1 or 2')
    artifact, report = cell_paths(cfg, condition, fold, seed, smoke, smoke_tag)
    with run_lock(artifact / 'run.lock'):
        done = read_completed(cfg, spec, condition, fold, seed, smoke=smoke, smoke_tag=smoke_tag)
        if done is not None:
            if done['identity']['zero_at'] != zero_at:
                raise ValueError('Completed smoke has a different zero-AT setting; use another smoke tag')
            return done
        if not torch.cuda.is_available() or not 0 <= gpu < torch.cuda.device_count():
            raise RuntimeError('A visible CUDA GPU is required; refusing CPU fallback')
        device = torch.device(f'cuda:{gpu}'); torch.cuda.set_device(device)
        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1: torch.set_num_interop_threads(1)
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
        data = load_data(cfg, spec, fold)
        return train(cfg, spec, data, condition, fold, seed, device, artifact, report,
                     smoke=smoke, stop_after=stop_after, zero_at=zero_at, stop_file=stop_file, smoke_tag=smoke_tag)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--condition', choices=CONDITIONS)
    parser.add_argument('--fold', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--smoke-tag', default='preflight')
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--zero-at', action='store_true')
    parser.add_argument('--stop-file', type=Path)
    parser.add_argument('--expected-spec', help='Reject changes after queue submission')
    args = parser.parse_args(argv)
    cfg = read_config(args.config); spec = resolved_spec(cfg)
    if args.expected_spec and args.expected_spec != spec['sha256']:
        raise ValueError('Frozen queued configuration, source, weights or training code changed')
    if not args.execute:
        print(json.dumps(spec, indent=2, sort_keys=True)); return
    if any(getattr(args, key) is None for key in ('condition', 'fold', 'seed', 'gpu')):
        parser.error('--execute requires --condition, --fold, --seed and --gpu')
    result = execute(cfg, spec, args.condition, args.fold, args.seed, args.gpu,
                     smoke=args.smoke, stop_after=args.stop_after, zero_at=args.zero_at,
                     stop_file=args.stop_file, smoke_tag=args.smoke_tag)
    if result is None: raise SystemExit(75)


if __name__ == '__main__':
    main()
