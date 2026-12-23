"""Paired few-shot CE + temporal CAM auxiliary CE; no DS, KL, or AT losses."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS',
             'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'

import argparse
import fcntl
import hashlib
import json
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import balanced_accuracy_score

import config
from collab.post_at_pilot import AuxiliaryCAMs
from data.loso_source import sha256_file
from experiments.bidir.nine_tuning_protocol import digest, sha, write_json
from experiments.bidir.run_dml_ds_fewshot_pairs import CONFIG as PAIR_CE_CONFIG
from experiments.bidir.run_mirepnet_fewshot_8_30 import (
    ModelRNG, STUDENT_OFFSET, data_for, prepare_teacher, state_hash, uid_hash,
)
from experiments.finetune.labram_alexmi_broadband import load_alexmi_broadband
from experiments.finetune.run_neurogpt_loso import DEFAULT_CONFIG, _adapter_for, _load_spec
from experiments.storage import require_external_output
from models import get_adapter

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/experiments/fewshot_ce_cam_v3.yaml'
MARKER = 'experiments.bidir.tune_fewshot_worker'


def settings():
    cfg = yaml.safe_load(CONFIG.read_text())
    expected = {
        ('cbramod_ifnet', 'BNCI2014001', 9),
        ('neurogpt_ifnet', 'BNCI2014004', 9),
        ('neurogpt_ifnet', 'AlexMI', 8),
        ('mirepnet_ifnet', 'BNCI2014004', 9),
        ('cbramod_eegnet', 'BNCI2014004', 9),
    }
    actual = {(c['pair'], c['dataset'], c['subjects']) for c in cfg['cases']}
    if (len(cfg['cases']) != 5 or actual != expected or cfg['epochs'] != 100 or
            cfg['seeds'] != [666, 667, 668] or cfg['calibration_fraction'] != 0.3 or
            cfg['test_fraction'] != 0.7 or cfg['workers'] != 4 or
            cfg['cpu_threads'] != 1 or cfg['num_workers'] != 0 or
            cfg['selection'] != 'fixed_terminal_epoch'):
        raise ValueError('Unexpected CE+CAM experiment scope')
    return cfg


def output_roots(cfg):
    from experiments.storage import require_report_output
    artifact = require_external_output(cfg['output_root'])
    report = require_report_output(ROOT / cfg['report_root'] / 'manifest.json').parent
    return artifact, report


def adapter_for(name, dataset, channels, device):
    if name == 'neurogpt':
        exp, spec, _ = _load_spec(DEFAULT_CONFIG, dataset)
        adapter, _ = _adapter_for(dataset, channels, device, exp, spec)
        return adapter
    model_cfg = config.load_model_config(name, dataset, 'fewshot')
    model_cfg.update(in_channels=45 if name == 'mirepnet' else channels,
                     samples=1000, skip_preprocess=name == 'mirepnet')
    return get_adapter(name, device=device, dataset_name=dataset, **model_cfg)


def atomic_torch(path, value):
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def model_seed_identity(names, seeds, models, init_path, global_seed):
    hashes = {name: state_hash(model) for name, model in zip(names, models)}
    if init_path == 'mirepnet_8_30_independent_rng':
        detail = {name: {'torch_seed': int(seed), 'initial_sha256': hashes[name]}
                  for name, seed in zip(names, seeds)}
        return {'path': init_path, 'global_seed': None, 'models': detail}, hashes
    detail = {name: {'torch_seed': 'global_rng_continuation',
                     'initial_sha256': hashes[name]} for name in names}
    return {'path': init_path, 'global_seed': int(global_seed), 'models': detail}, hashes


def load_job_inputs(job, cfg):
    dataset = job['dataset']
    source, split, train_uids, test_uids = data_for(
        dataset, job['subject'], job['seed'], cfg)
    refs = job['baseline_refs']
    for role in ('big', 'small'):
        identity = refs[role]['identity']
        if (identity['source_manifest_sha256'] != source.source_manifest_sha256 or
                identity['train_uid_sha256'] != uid_hash(train_uids) or
                identity['test_uid_sha256'] != uid_hash(test_uids)):
            raise ValueError(f'{role} CE baseline source or split identity differs')
    return source, split, train_uids, test_uids


def initialize_models(job, cfg, split, device, classes):
    big, small = job['pair'].split('_')
    names = [big, small]
    channels = int(split['x_cal_raw'].shape[1])
    model_rng = []
    if job['init_path'] == 'mirepnet_8_30_independent_rng':
        model_seeds = [job['seed'], job['seed'] + STUDENT_OFFSET[small]]
        adapters, models = [], []
        for name, model_seed in zip(names, model_seeds):
            adapter = adapter_for(name, job['dataset'], channels, device)
            torch.manual_seed(model_seed)
            torch.cuda.manual_seed_all(model_seed)
            model = adapter.build(classes)
            adapters.append(adapter)
            models.append(model)
            model_rng.append(ModelRNG(model_seed + 40001, device))
    else:
        model_seeds = [job['seed'], job['seed']]
        torch.manual_seed(job['seed'])
        torch.cuda.manual_seed_all(job['seed'])
        adapters = [adapter_for(name, job['dataset'], channels, device) for name in names]
        models = [adapter.build(classes) for adapter in adapters]
        model_rng = [None, None]

    # Keep the CE backbone/head initialization path untouched by CAM readout RNG.
    with torch.random.fork_rng(devices=[device.index]):
        torch.manual_seed(job['seed'] + cfg['cam_head_seed_offset'])
        cams = AuxiliaryCAMs(models, names, classes).to(device)
    return names, adapters, models, model_rng, model_seeds, cams


def prepare_inputs(job, split, adapters):
    big = job['pair'].split('_')[0]
    preprocessing = []
    if big == 'mirepnet':
        cal, test, ea_sha = prepare_teacher(job['dataset'], split, adapters[0])
        big_cal, big_test = cal, test
        preprocessing.append({
            'policy': 'broadband_source_8_30Hz_filtfilt_then_calibration_EA_pad45',
            'ea_sha256': ea_sha,
            'fit_trials': 'calibration_only',
        })
    else:
        big_cal, big_test = split['x_cal_raw'], split['x_test_raw']
        preprocessing.append({'policy': 'verified_broadband_canonical_4s_no_EA'})
    small_cal = split['x_cal_raw']
    if job['dataset'] == 'AlexMI':
        preprocessing[0]['policy'] = 'AlexMI_broadband_512_to_250Hz_3s_plus_repeated_first_second'
        preprocessing.append({'policy': 'AlexMI_broadband_512_to_250Hz_3s_plus_repeated_first_second'})
    else:
        preprocessing.append({'policy': 'verified_broadband_canonical_4s_no_EA'})
    inputs = [adapters[0].preprocess(big_cal), adapters[1].preprocess(small_cal)]
    evaluations = [adapters[0].preprocess(big_test), adapters[1].preprocess(split['x_test_raw'])]
    return inputs, evaluations, preprocessing


def check_initial_reference(job, names, initial):
    for role, name in zip(('big', 'small'), names):
        stored = job['baseline_refs'][role]['identity'].get('initial_hashes')
        if stored is not None and name in stored and stored[name] != initial[name]:
            raise ValueError(f'{name} initial model differs from its retained CE initialization')


def run(folder, gpu, smoke=False):
    cfg = settings()
    folder = require_external_output(folder)
    device = torch.device(f'cuda:{gpu}')
    torch.cuda.set_device(device)
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    job = json.loads((folder / 'job.json').read_text())
    artifact, _ = output_roots(cfg)
    frozen = json.loads((artifact / 'frozen.json').read_text())
    if job['frozen_hash'] != digest(frozen) or job['id'] != digest({k: v for k, v in job.items() if k != 'id'}):
        raise ValueError('Job or frozen experiment identity changed')
    if any(sha(ROOT / rel) != expected for rel, expected in frozen['code_sha256'].items()):
        raise ValueError('Training code changed after the experiment was frozen')
    if job['epochs'] != cfg['epochs'] or job['seed'] not in cfg['seeds']:
        raise ValueError('Job does not match the frozen experiment scope')
    seed = int(job['seed'])
    random.seed(seed)
    np.random.seed(seed)
    source, split, train_uids, test_uids = load_job_inputs(job, cfg)
    classes = int(config.load_dataset_config(job['dataset'])['num_classes'])
    names, adapters, models, model_rng, model_seeds, cams = initialize_models(
        job, cfg, split, device, classes)
    initialization, initial_hashes = model_seed_identity(
        names, model_seeds, models, job['init_path'], seed)
    check_initial_reference(job, names, initial_hashes)
    inputs, evaluation, preprocessing = prepare_inputs(job, split, adapters)
    batch = int(job['batch_size'])
    optimizers = []
    for readout, model, role in zip(cams.readouts, models, ('big', 'small')):
        training = job[role]
        params = list(model.parameters()) + list(readout.parameters())
        optimizer_type = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[training['optimizer']]
        optimizers.append(optimizer_type(params, lr=float(training['lr']),
                                         weight_decay=float(training['weight_decay'])))

    identity = {
        'experiment': cfg['experiment_id'], 'method': 'CE+CAM-CE',
        'pair': job['pair'], 'dataset': job['dataset'], 'subject': job['subject'],
        'seed': seed, 'epochs': 2 if smoke else cfg['epochs'], 'smoke': smoke,
        'protocol': 'fewshot_stratified_random_30_70',
        'source_manifest_sha256': source.source_manifest_sha256,
        'train_uid_sha256': uid_hash(train_uids), 'test_uid_sha256': uid_hash(test_uids),
        'train_count': int(len(split['y_cal'])), 'test_count': int(len(split['y_test'])),
        'batch_size': batch, 'calibration_fraction': cfg['calibration_fraction'],
        'test_fraction': cfg['test_fraction'], 'initialization': initialization,
        'initial_model_sha256': initial_hashes,
        'cam_head_seed': seed + cfg['cam_head_seed_offset'],
        'preprocessing': preprocessing, 'big_training': job['big'], 'small_training': job['small'],
        'cam_ce_weight': cfg['cam_ce_weight'], 'clip_grad_norm': cfg['clip_grad_norm'],
        'scheduler': 'epoch_cosine', 'cam_feature_policy': 'one_full_trial_terminal_time_map_per_model',
        'loss_terms': ['big_main_CE', 'small_main_CE', 'big_CAM_CE', 'small_CAM_CE'],
        'baseline_references': {r: {k: job['baseline_refs'][r][k] for k in ('source', 'sha256')}
                                for r in ('big', 'small')},
        'code_sha256': frozen['code_sha256'],
        'environment': {'python': sys.executable, 'torch': torch.__version__, 'cuda': torch.version.cuda},
    }
    result_path = folder / 'evaluation.json'
    completion_path = folder / 'completion.json'
    state_path = folder / 'training_state.pt'
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if result.get('identity') != identity or not (folder / 'predictions.npz').is_file():
            raise ValueError('Existing result identity does not match this job')
        if not smoke:
            write_json(completion_path, {
                'job_id': job['id'], 'evaluation_sha256': sha(result_path),
                'predictions_sha256': sha(folder / 'predictions.npz'),
            })
        return

    labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
    generator = torch.Generator().manual_seed(seed + 100003)
    history = []
    start_epoch = 0
    if state_path.exists():
        saved = torch.load(state_path, map_location='cpu', weights_only=False)
        if saved['identity'] != identity:
            raise ValueError('Resume identity differs')
        for obj, value in zip(models, saved['models']): obj.load_state_dict(value)
        cams.load_state_dict(saved['cams'])
        for obj, value in zip(optimizers, saved['optimizers']): obj.load_state_dict(value)
        if model_rng[0] is not None:
            for obj, value in zip(model_rng, saved['model_rng']): obj.load(value)
        generator.set_state(saved['sampler_rng'])
        random.setstate(saved['python_rng'])
        np.random.set_state(saved['numpy_rng'])
        torch.set_rng_state(saved['torch_rng'])
        torch.cuda.set_rng_state(saved['cuda_rng'], device)
        start_epoch, history = int(saved['epoch']), saved['history']

    epochs = identity['epochs']
    started = time.monotonic()
    for epoch in range(start_epoch, epochs):
        for model in models: model.train()
        cams.train()
        order = torch.randperm(len(labels), generator=generator)
        totals = np.zeros((2, 3), dtype=np.float64)
        seen = 0
        for batch_index, rows in enumerate(order.split(batch)):
            y = labels[rows].to(device)
            for opt in optimizers: opt.zero_grad(set_to_none=True)
            logits = []
            for i, (adapter, model, values) in enumerate(zip(adapters, models, inputs)):
                context = model_rng[i].use() if model_rng[i] is not None else nullcontext()
                with context:
                    _, prediction = adapter.forward(model, values[rows].to(device))
                if prediction.shape != (len(rows), classes):
                    raise ValueError(f'{names[i]} main classifier did not return one full-trial prediction')
                logits.append(prediction)
            cam_logits, class_maps = cams.take(len(rows))
            del class_maps
            main_losses = [F.cross_entropy(prediction, y) for prediction in logits]
            cam_losses = [F.cross_entropy(prediction, y) for prediction in cam_logits]
            loss = sum(main_losses) + cfg['cam_ce_weight'] * sum(cam_losses)
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite CE+CAM loss')
            loss.backward()
            if epoch == 0 and batch_index == 0:
                for name, model, readout in zip(names, models, cams.readouts):
                    backbone_grad = [p.grad for p in model.parameters() if p.grad is not None]
                    cam_grad = [p.grad for p in readout.parameters() if p.grad is not None]
                    if (not backbone_grad or not cam_grad or
                            any(not torch.isfinite(g).all() for g in backbone_grad + cam_grad) or
                            not any(g.abs().sum() > 0 for g in backbone_grad) or
                            not any(g.abs().sum() > 0 for g in cam_grad)):
                        raise ValueError(f'{name} must receive finite nonzero main and CAM gradients')
            for model, readout, optimizer in zip(models, cams.readouts, optimizers):
                norm = torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()) + list(readout.parameters()), cfg['clip_grad_norm'])
                if not torch.isfinite(norm): raise FloatingPointError('Nonfinite gradient norm')
                optimizer.step()
            totals += np.asarray([[float(main_losses[i].detach()), float(cam_losses[i].detach()),
                                   float((main_losses[i] + cfg['cam_ce_weight'] * cam_losses[i]).detach())]
                                  for i in range(2)]) * len(rows)
            seen += len(rows)
            cams.clear()
        factor = 0.5 * (1 + np.cos(np.pi * (epoch + 1) / epochs))
        for optimizer, role in zip(optimizers, ('big', 'small')):
            base_lr = float(job[role]['lr'])
            for group in optimizer.param_groups: group['lr'] = base_lr * factor
        history.append({'epoch': epoch + 1, 'mean_main_ce': (totals[:, 0] / seen).tolist(),
                        'mean_cam_ce': (totals[:, 1] / seen).tolist(),
                        'mean_total_ce': (totals[:, 2] / seen).tolist()})
        atomic_torch(state_path, {
            'identity': identity, 'epoch': epoch + 1,
            'models': [m.state_dict() for m in models], 'cams': cams.state_dict(),
            'optimizers': [o.state_dict() for o in optimizers],
            'model_rng': [r.save() for r in model_rng] if model_rng[0] is not None else None,
            'sampler_rng': generator.get_state(), 'history': history,
            'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
            'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state(device),
        })
        write_json(folder / 'progress.json', {'job_id': job['id'], 'gpu': gpu,
            'epoch': epoch + 1, 'epochs': epochs, 'smoke': smoke})
        print(f"CE+CAM {job['pair']} {job['dataset']} subject={job['subject']} "
              f"seed={seed} epoch={epoch + 1}/{epochs} total={totals[:, 2].sum() / seen:.5f}",
              flush=True)

    cams.close()
    predictions = {}
    for name, adapter, model, values in zip(names, adapters, models, evaluation):
        model.eval()
        pieces = []
        with torch.no_grad():
            for pos in range(0, len(values), batch):
                _, pred = adapter.forward(model, values[pos:pos + batch].to(device))
                pieces.append(pred.argmax(dim=1).cpu())
        predictions[name] = torch.cat(pieces).numpy()
    tmp = folder / 'predictions.tmp.npz'
    np.savez_compressed(tmp, uids=np.asarray(test_uids, dtype=str), y=split['y_test'], **predictions)
    os.replace(tmp, folder / 'predictions.npz')
    result = {
        'job': job, 'identity': identity, 'epochs': epochs,
        'evaluation_scope': 'test', 'predictions_sha256': sha(folder / 'predictions.npz'),
        'models': {name: {'accuracy': float(np.mean(pred == split['y_test']) * 100),
                          'balanced_accuracy': float(balanced_accuracy_score(split['y_test'], pred) * 100)}
                   for name, pred in predictions.items()},
        'training_wall_seconds': time.monotonic() - started,
    }
    write_json(folder / 'training.json', {'identity': identity, 'history': history})
    write_json(result_path, result)
    state_path.unlink(missing_ok=True)
    for adapter in adapters:
        close = getattr(adapter, 'close', None)
        if close is not None: close()
    if not smoke:
        write_json(completion_path, {'job_id': job['id'], 'evaluation_sha256': sha(result_path),
                                    'predictions_sha256': sha(folder / 'predictions.npz')})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', required=True)
    parser.add_argument('--gpu', required=True, type=int)
    parser.add_argument('--resource-marker', default=MARKER)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.resource_marker != MARKER: parser.error('Unexpected resource marker')
    folder = require_external_output(args.folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(folder, args.gpu, args.smoke)


if __name__ == '__main__':
    main()
