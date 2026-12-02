"""Matched CE and DML-DS for additional four-class LOSO model pairs.

Default action is metadata-only resolution. Training requires --execute.
"""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
             'TORCH_NUM_THREADS', 'TORCH_NUM_INTEROP_THREADS'):
    os.environ[_key] = '1'

import argparse
import csv
import io
import json
import math
from pathlib import Path
import random
import time
import sys

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score

import config
from collab.dcm import mutual_losses
from collab.dml_ds_heads import build_heads
from data import loso_source
from data.channels import BNCI2014001_chn_names
from experiments.distill.mirepnet_t2s_data import ensure_uid_alignment
from experiments.storage import (PROJECT_ROOT, LOSO_CACHE_ROOT, require_external_output,
                                 require_report_output, resolve_local_file)
from experiments.bidir.run_dml_ds_at_loso import (
    digest, file_sha, state_sha, atomic_bytes, write_json, save_state, run_lock,
    cell_paths, partition, ModelRNG, rng_state, restore_rng, batches, read_completed,
)
from models import get_adapter

DEFAULT_CONFIG = PROJECT_ROOT / 'configs/experiments/loso/dml_ds_pairs.yaml'
CONDITIONS = ('none', 'dml_ds')
TEACHERS = ('mirepnet', 'cbramod', 'neurogpt')
STUDENTS = ('ifnet', 'eegnet', 'adfcnn')
PAIRS = tuple(f'{big}_{small}' for big in TEACHERS for small in STUDENTS
              if (big, small) != ('mirepnet', 'eegnet'))
MATRIX_SHA = 'a29357ce87f4dcaf757628b67f12728ac442d28a82da1807f171454de78e40a2'


def names(cfg):
    return tuple(cfg['pair'].split('_'))


def read_config(path=DEFAULT_CONFIG, pair=None):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text())
    if pair not in PAIRS or pair not in cfg['pairs']:
        raise ValueError(f'Select one configured additional pair: {PAIRS}')
    if (cfg['dataset'] != 'BNCI2014001-4' or cfg['protocol'] != 'transductive_loso'
            or cfg['selected_session'] != '0train'
            or cfg['evaluation'] != 'fixed_final_epoch_once_original_classifiers'
            or cfg['folds'] != list(range(9)) or cfg['seeds'] != [666, 667, 668]
            or cfg['conditions'] != list(CONDITIONS)):
        raise ValueError('Expected matched four-class LOSO, all 9 folds, 3 seeds, none and dml_ds')
    big, small = pair.split('_')
    cfg.update(pair=pair, teacher_training=cfg['teacher_training'][big],
               student_training=cfg['student_training'][small])
    for key in ('epochs', 'batch_size', 'checkpoint_interval', 'expected_trials_per_subject'):
        if type(cfg[key]) is not int or cfg[key] <= 0: raise ValueError(f'Invalid {key}')
    if cfg['batch_size'] < 2 or cfg['cpu_threads'] != 1 or cfg['num_workers'] != 0:
        raise ValueError('Use batch >=2, one CPU thread and zero loader workers')
    for key in ('temperature', 'gradient_clip_norm', 'alpha', 'lambda'):
        value = float(cfg[key])
        if not math.isfinite(value) or value < 0 or (key in ('temperature', 'gradient_clip_norm') and value == 0):
            raise ValueError(f'Invalid {key}')
    for key in ('teacher_training', 'student_training'):
        opt = cfg[key]
        if opt['optimizer'] not in ('adam', 'adamw') or not math.isfinite(float(opt['lr'])) or float(opt['lr']) <= 0:
            raise ValueError(f'Invalid optimizer/lr: {key}')
        if not math.isfinite(float(opt['weight_decay'])) or float(opt['weight_decay']) < 0:
            raise ValueError(f'Invalid weight_decay: {key}')
    if cfg['scheduling']['policy'] != 'memory_first' or any(
            cfg['scheduling'][key] <= 0 for key in ('workers', 'min_free_gpu_mb', 'poll_seconds')):
        raise ValueError('Invalid memory-first scheduling limits')
    cfg['artifact_root'] = str(require_external_output(Path(cfg['artifact_root']) / pair))
    cfg['report_root'] = str(require_report_output(Path(cfg['report_root']) / pair / 'config_resolved.json').parent)
    cfg['_config_path'] = str(path); cfg['_config_sha256'] = file_sha(path)
    return cfg


def code_files(cfg):
    common = ['experiments/bidir/run_dml_ds_pairs_loso.py',
              'experiments/bidir/run_dml_ds_at_loso.py',
              'experiments/distill/mirepnet_t2s_data.py',
              'collab/dcm.py', 'collab/dml_ds_heads.py', 'config.py',
              'experiments/storage.py', 'data/loso_source.py', 'data/preproc.py',
              'data/channels.py', 'models/base.py', 'models/__init__.py',
              'configs/datasets/BNCI2014001-4.yaml']
    for name in names(cfg):
        common.append(f'configs/models/{name}.yaml')
        common.extend(str(p.relative_to(PROJECT_ROOT)) for p in
                      sorted((PROJECT_ROOT / 'models' / name).rglob('*.py')))
    return common


def resolved_spec(cfg):
    """Hash metadata/weights without loading EEG, building models or writing files."""
    big, small = names(cfg)
    source = config.load_loso_dataset_config(cfg['dataset'])
    directory = Path(source['source_directory'])
    if directory.resolve() != Path('/data/llx/BNCI2014001/wide_fre_band').resolve() or source['selected_session'] != '0train':
        raise ValueError('Expected the canonical broadband 0train source')
    source_manifest = json.loads((directory / 'manifest.json').read_text())
    options, inputs = [], {}
    weight = Path(resolve_local_file(config.weight_path(big)))
    for name, key in zip((big, small), ('teacher_training', 'student_training')):
        opt = (config.load_model_config(name) if name == 'neurogpt' else
               config.load_model_config(name, cfg['dataset'], 'loso'))
        opt.update(cfg[key])
        opt.update(epochs=cfg['epochs'], batch_size=cfg['batch_size'], samples=1000,
                   in_channels=45 if name == 'mirepnet' else 22,
                   dataset_name=cfg['dataset'], skip_preprocess=True, warmup_epochs=0,
                   lr_schedule='epoch_cosine', schedule_update='epoch_end')
        if name == big: opt['pretrain'] = str(weight)
        if name == 'neurogpt':
            if [str(c).upper() for c in source_manifest['channels']] != BNCI2014001_chn_names:
                raise ValueError('NeuroGPT official montage requires verified source channel order')
            opt.update(input_channels=22, channel_order_verified=True,
                       channel_matrix='/data/llx/pre_weight/neurogpt/tMatrix_value.npy',
                       head_dropout=0.5)
            if file_sha(opt['channel_matrix']) != MATRIX_SHA:
                raise ValueError('NeuroGPT official channel matrix hash mismatch')
        path = LOSO_CACHE_ROOT / 'model_inputs' / cfg['dataset'] / name / 'manifest.json'
        # Foundation model preprocessing (EA/patching) must come from verified caches.
        if name in ('mirepnet', 'cbramod') and not path.is_file():
            raise FileNotFoundError(f'Required prepared model input missing: {path}')
        inputs[name] = {'path': str(path), 'sha256': file_sha(path) if path.is_file() else None}
        options.append(opt)
    spec = {'config': cfg, 'names': [big, small], 'model_options': options,
            'code_sha256': {p: file_sha(PROJECT_ROOT / p) for p in code_files(cfg)},
            'pretrained': {'path': str(weight), 'sha256': file_sha(weight)},
            'channel_matrix_sha256': MATRIX_SHA if big == 'neurogpt' else None,
            'source_manifest_sha256': file_sha(directory / 'manifest.json'),
            'input_manifests': inputs,
            'input_transforms': {big: 'per_trial_channel_zscore' if big == 'neurogpt' else 'verified_prepared_cache_identity',
                                 small: 'adapter_filterbank_once' if small == 'ifnet' else 'source_reader_bandpass_once_adapter_identity'},
            'runtime': {'torch': str(torch.__version__), 'numpy': np.__version__,
                        'cuda_build': torch.version.cuda, 'python': sys.version.split()[0]},
            'evaluation_regime': 'transductive_loso', 'test_selection': False,
            'teacher_target_cache': 'unused_online_mutual_learning'}
    spec['sha256'] = digest(spec)
    return spec


def load_data(cfg, spec, fold):
    big_name, small_name = names(cfg)
    big = loso_source.load_dataset(cfg['dataset'], big_name)
    small = loso_source.load_dataset(cfg['dataset'], small_name)
    big, small = ensure_uid_alignment(big, small)
    if big.source_manifest_sha256 != spec['source_manifest_sha256']:
        raise ValueError('Input source differs from the frozen broadband source')
    if [big.input_manifest_sha256, small.input_manifest_sha256] != [
            spec['input_manifests'][name]['sha256'] for name in names(cfg)]:
        raise ValueError('Model-input manifests differ from frozen provenance')
    train_rows, test = partition(small.subjects, small.trial_uid, small.y, fold,
                                 cfg['expected_trials_per_subject'])
    identity = {'source_manifest_sha256': big.source_manifest_sha256,
                'input_manifest_sha256': [big.input_manifest_sha256, small.input_manifest_sha256],
                'input_identity': [big.identity, small.identity],
                'train_uid_sha256': digest(small.trial_uid[train_rows].tolist()),
                'test_uid_sha256': digest(small.trial_uid[test].tolist()),
                'train_label_sha256': digest(small.y[train_rows].tolist()),
                'test_label_sha256': digest(small.y[test].tolist()),
                'n_train': len(train_rows), 'n_test': len(test),
                'train_subjects': sorted(set(small.subjects[train_rows].tolist())), 'test_subject': fold}
    x = []
    for name, view, opt in zip(names(cfg), (big, small), spec['model_options']):
        shape = (45, 1000) if name == 'mirepnet' else (22, 4, 200) if name == 'cbramod' else (22, 1000)
        if tuple(view.x.shape[1:]) != shape:
            raise ValueError(f'{name}: expected raw/prepared view {shape}, got {view.x.shape}')
        adapter = get_adapter(name, device='cpu', **opt)
        # Only source trials enter preprocessing before training. IFNet filters
        # once; NeuroGPT normalizes each trial; prepared views are tensorized.
        x.append(adapter.preprocess(np.asarray(view.x[train_rows]).copy()))
    return {'train_x': x, 'train_y': torch.as_tensor(small.y[train_rows], dtype=torch.long),
            'test_views': (big.x, small.x), 'test_rows': test,
            'test_y': np.asarray(small.y[test]), 'test_uid': np.asarray(small.trial_uid[test]),
            'train_uid': np.asarray(small.trial_uid[train_rows]), 'identity': identity}


def build(cfg, spec, seed, device, condition):
    adapters, models, heads, streams, head_streams, optimizers = [], [], [], [], [], []
    for name, options, model_seed in zip(names(cfg), spec['model_options'], (seed, seed + 2017)):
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
        if condition == 'dml_ds':
            params += list(head.parameters())
        optimizer = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[options['optimizer']](
            params, lr=float(options['lr']), weight_decay=float(options['weight_decay']))
        adapters.append(adapter); models.append(model); heads.append(head); optimizers.append(optimizer)
        streams.append(ModelRNG(model_seed + 40001, device))
        head_streams.append(ModelRNG(model_seed + 60013, device))
    return adapters, models, heads, optimizers, streams, head_streams

def train(cfg, spec, data, condition, fold, seed, device, artifact, report,
          *, smoke=False, stop_after=None, stop_file=None, smoke_tag="preflight"):
    """One restartable cell; toy tests use this same training/evaluation loop."""
    device = torch.device(device)
    epochs = 2 if smoke else cfg['epochs']
    identity = {'spec_sha256': spec['sha256'], 'dataset': cfg['dataset'], 'pair': cfg['pair'],
                'condition': condition, 'fold': fold, 'seed': seed, 'smoke': smoke,
                'epochs': epochs, 'zero_at': False, 'protocol': cfg['protocol'],
                'smoke_tag': smoke_tag if smoke else None,
                **data['identity']}
    saved_result = read_completed(cfg, spec, condition, fold, seed, smoke=smoke,
                                  expected_identity=identity, smoke_tag=smoke_tag)
    if saved_result is not None:
        return saved_result
    artifact.mkdir(parents=True, exist_ok=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    adapters, models, heads, opts, streams, head_streams = build(cfg, spec, seed, device, condition)
    try:
        initial = {'models': [state_sha(m) for m in models], 'heads': [state_sha(h) for h in heads]}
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
        with_ds = condition == 'dml_ds'
        batch_size = cfg['batch_size']
        started = time.monotonic()
        for epoch in range(start, epochs):
            for module in models + heads: module.train()
            order = torch.randperm(len(data['train_y']), generator=generator)
            if smoke: order = order[:min(len(order), batch_size * 2)]
            sums, seen = np.zeros(2), 0
            used_lrs = [opt.param_groups[0]['lr'] for opt in opts]
            for batch_index, rows in enumerate(batches(order, batch_size)):
                labels = data['train_y'][rows].to(device)
                for opt in opts: opt.zero_grad(set_to_none=True)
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
                losses = mutual_losses(outputs, labels, condition, cfg['temperature'], cfg['alpha'], cfg['lambda'])
                loss = sum(losses)
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite mutual loss')
                loss.backward()
                for opt in opts:
                    norm = torch.nn.utils.clip_grad_norm_(opt.param_groups[0]['params'],
                                                         cfg['gradient_clip_norm'], error_if_nonfinite=True)
                    if not torch.isfinite(norm): raise FloatingPointError('Nonfinite gradient')
                    opt.step()
                sums += np.asarray([x.detach().item() for x in losses]) * len(rows)
                seen += len(rows)
            for opt, options in zip(opts, spec['model_options']):
                for group in opt.param_groups:
                    group['lr'] = float(options['lr']) * .5 * (1 + math.cos(math.pi * (epoch + 1) / epochs))
            history.append({'epoch': epoch + 1, 'mean_losses': (sums / seen).tolist(),
                            'learning_rates': used_lrs,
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
                    batch = (x[rows].to(device) if smoke else
                             adapter.preprocess(np.asarray(x[rows]).copy()).to(device))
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

def execute(cfg, spec, condition, fold, seed, gpu, *, smoke=False, stop_after=None,
            stop_file=None, smoke_tag="preflight"):
    if stop_after is not None and not smoke:
        raise ValueError('Diagnostic switches are smoke-only')
    if stop_after is not None and stop_after not in (1, 2):
        raise ValueError('Smoke stop epoch must be 1 or 2')
    artifact, report = cell_paths(cfg, condition, fold, seed, smoke, smoke_tag)
    with run_lock(artifact / 'run.lock'):
        done = read_completed(cfg, spec, condition, fold, seed, smoke=smoke, smoke_tag=smoke_tag)
        if done is not None:
            return done
        if not torch.cuda.is_available() or not 0 <= gpu < torch.cuda.device_count():
            raise RuntimeError('A visible CUDA GPU is required; refusing CPU fallback')
        device = torch.device(f'cuda:{gpu}'); torch.cuda.set_device(device)
        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1: torch.set_num_interop_threads(1)
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
        data = load_data(cfg, spec, fold)
        return train(cfg, spec, data, condition, fold, seed, device, artifact, report,
                     smoke=smoke, stop_after=stop_after, stop_file=stop_file, smoke_tag=smoke_tag)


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
    parser.add_argument('--pair', choices=PAIRS, required=True)
    parser.add_argument('--stop-file', type=Path)
    parser.add_argument('--expected-spec', help='Reject changes after queue submission')
    args = parser.parse_args(argv)
    cfg = read_config(args.config, args.pair); spec = resolved_spec(cfg)
    if args.expected_spec and args.expected_spec != spec['sha256']:
        raise ValueError('Frozen queued configuration, source, weights or training code changed')
    if not args.execute:
        print(json.dumps(spec, indent=2, sort_keys=True)); return
    if any(getattr(args, key) is None for key in ('condition', 'fold', 'seed', 'gpu')):
        parser.error('--execute requires --condition, --fold, --seed and --gpu')
    result = execute(cfg, spec, args.condition, args.fold, args.seed, args.gpu,
                     smoke=args.smoke, stop_after=args.stop_after,
                     stop_file=args.stop_file, smoke_tag=args.smoke_tag)
    if result is None: raise SystemExit(75)


if __name__ == '__main__':
    main()
