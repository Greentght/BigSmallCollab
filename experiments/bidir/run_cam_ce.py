"""CAM-CE with one method recipe and fixed per-model random streams."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'

import argparse
import fcntl
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import balanced_accuracy_score

import config
from collab.temporal_cam import TemporalCAM
from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import cam_ce_protocol as protocol
from experiments.storage import require_external_output


def save_state(path, value):
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    try:
        torch.save(value, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run(out, gpu, smoke=False):
    artifact, _ = protocol.roots()
    manifest = json.loads((artifact / 'manifest.json').read_text())
    frozen = manifest['frozen']
    job = json.loads((out / 'job.json').read_text())
    if job not in manifest['jobs'] or job['frozen_sha256'] != fixed.digest(frozen):
        raise ValueError('The job differs from the frozen CAM plan')
    for relative, expected in frozen['code_sha256'].items():
        if fixed.sha(fixed.ROOT / relative) != expected:
            raise ValueError(f'Training code changed: {relative}')
    if (fixed.sha(protocol.PARAMETERS) != frozen['parameter_yaml_sha256'] or
            fixed.sha(fixed.PROTOCOL) != frozen['protocol_yaml_sha256']):
        raise ValueError('Training parameters or shared protocol changed after preparation')
    for weight in frozen['weights'].values():
        st = Path(weight['path']).stat()
        if (st.st_size, st.st_mtime_ns) != (weight['bytes'], weight['mtime_ns']):
            raise ValueError('Official pretrained weights changed')
    p = frozen['parameters'][job['dataset']][protocol.label(job['pair'])]
    shared = frozen['protocol']
    if fixed.digest(p) != job['parameter_sha256'] or fixed.digest(shared) != job['protocol_sha256']:
        raise ValueError('Method or protocol entry hash differs')
    device = torch.device(f'cuda:{gpu}')
    torch.cuda.set_device(device)
    torch.set_num_threads(shared['cpu_threads'])
    if torch.get_num_interop_threads() != shared['cpu_threads']:
        raise ValueError('PyTorch inter-op CPU threads must be configured once to one')
    torch.backends.cudnn.deterministic = shared['cudnn_deterministic']
    torch.backends.cudnn.benchmark = shared['cudnn_benchmark']
    random.seed(job['seed'])
    np.random.seed(job['seed'])
    source, split, cal_uid, test_uid = fixed.data_for(job['dataset'], job['subject'], job['seed'], shared)
    channels = int(split['x_cal_raw'].shape[1])
    classes = int(config.load_dataset_config(job['dataset'])['num_classes'])
    models, adapters, streams, cams, optimizers, samplers = [], [], [], [], [], []
    inputs, tests, initial, preprocessing, comparisons = [], [], {}, {}, {}
    names = job['pair'].split('_')
    epochs = 2 if smoke else p['epochs']
    state_path = out / 'training_state.pt'
    started = time.monotonic()
    try:
        for name, role in zip(names, ('teacher', 'student')):
            ref = frozen['references'][protocol.reference_key(job['dataset'], name, job['subject'], job['seed'])]
            rid = ref['identity']
            if (source.source_manifest_sha256 != rid['source_manifest_sha256'] or
                    fixed.uid_hash(cal_uid) != rid['train_uid_sha256'] or
                    fixed.uid_hash(test_uid) != rid['test_uid_sha256']):
                raise ValueError('CAM and retained CE must have identical source/calibration/test trials')
            adapter, model, stream, init = fixed.build_model(
                name, job['dataset'], channels, classes, job['seed'], device, shared)
            initial[name] = init
            if (rid.get('initial_hashes') or {}).get(name, init['initial_model_sha256']) != init['initial_model_sha256']:
                raise ValueError(f'{name} initialization differs from the retained independent CE')
            train, test, details = fixed.prepare_input(name, job['dataset'], split, adapter)
            if name == 'ifnet' and (not model.use_filter_bank or model.radix != 2 or
                    len(model.stem.tconv) != 2 or train.shape[1] != channels * 2):
                raise ValueError('IFNet must preserve both full-trial frequency branches')
            if name == 'mirepnet' and details['ea_sha256'] != rid['mirepnet_ea_sha256']:
                raise ValueError('MIRepNet EA differs from the calibration-only CE transform')
            preprocessing[name] = dict(details=details, train_shape=list(train.shape),
                                       test_shape=list(test.shape), train_sha256=fixed.array_sha(train.numpy()))
            # A separate init scope preserves all backbone and dropout generators.
            with fixed.initialization_rng(job['seed'] + shared['model_seed_offsets'][name] +
                                          shared['auxiliary_head_seed_offset'], device):
                cam = TemporalCAM(model, name, classes).to(device)
            t = p[role]
            cls = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[t['optimizer_type']]
            groups = [dict(params=list(model.parameters()), lr_scale=1.),
                      dict(params=list(cam.parameters()),
                           lr=float(t['lr']) * p['cam']['head_lr_multiplier'],
                           lr_scale=p['cam']['head_lr_multiplier'])]
            optimizer = cls(groups, lr=float(t['lr']), weight_decay=float(t['weight_decay']),
                            eps=float(t['optimizer_eps']), betas=tuple(t['optimizer_betas']))
            adapter_config = getattr(adapter, 'cfg', {})
            preprocessing[name]['adapter_parameters'] = adapter_config
            comparisons[name] = dict(ce_source=ref['path'], evaluation_sha256=ref['evaluation_sha256'],
                                     protocol_matches=ref['protocol_matches'], comparison=ref['comparison'])
            models.append(model); adapters.append(adapter); streams.append(stream); cams.append(cam)
            optimizers.append(optimizer)
            samplers.append(torch.Generator().manual_seed(job['seed'] + shared['shuffle_seed_offset']))
            inputs.append(train); tests.append(test)
        identity = dict(method='cam_ce', parameters=p, parameter_sha256=job['parameter_sha256'],
                        protocol=shared, protocol_sha256=job['protocol_sha256'],
                        source_manifest_sha256=source.source_manifest_sha256,
                        train_uid_sha256=fixed.uid_hash(cal_uid), test_uid_sha256=fixed.uid_hash(test_uid),
                        initial_models=initial, initial_cam_sha256=[fixed.state_hash(c) for c in cams],
                        preprocessing=preprocessing, ce_references=comparisons, smoke=smoke, epochs=epochs,
                        code_sha256=frozen['code_sha256'],
                        environment=dict(torch=torch.__version__, cuda=torch.version.cuda),
                        loss_terms=['own_main_CE', 'own_temporal_CAM_CE'],
                        inference='own_original_classification_head',
                        train_count=len(cal_uid), test_count=len(test_uid))
        if (out / 'evaluation.json').exists():
            doc = json.loads((out / 'evaluation.json').read_text())
            if doc['identity'] != identity or doc['job'] != job:
                raise ValueError('Existing completed training identity differs')
            fixed.write_json(out / 'completion.json', dict(job_id=job['id'],
                evaluation_sha256=fixed.sha(out / 'evaluation.json'),
                predictions_sha256=fixed.sha(out / 'predictions.npz')))
            return
        labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
        start, history = 0, []
        if state_path.exists():
            saved = torch.load(state_path, map_location='cpu', weights_only=False)
            if saved['identity'] != identity:
                raise ValueError('Resume identity differs')
            for collection, key in ((models, 'models'), (cams, 'cams'), (optimizers, 'optimizers')):
                for obj, value in zip(collection, saved[key]): obj.load_state_dict(value)
            for stream, value in zip(streams, saved['streams']): stream.load(value)
            for generator, value in zip(samplers, saved['samplers']): generator.set_state(value)
            start, history = saved['epoch'], saved['history']
        fixed.write_json(out / 'resolved_identity.json', identity)
        for epoch in range(start, epochs):
            stats = {}
            for name, role, adapter, model, stream, cam, opt, generator, train in zip(
                    names, ('teacher', 'student'), adapters, models, streams, cams, optimizers, samplers, inputs):
                model.train(); cam.train()
                t = p[role]
                sums = np.zeros(2)
                seen = 0
                for rows in torch.randperm(len(labels), generator=generator).split(t['batch_size']):
                    y = labels[rows].to(device)
                    opt.zero_grad(set_to_none=True)
                    with stream.use():
                        _, logits = adapter.forward(model, train[rows].to(device))
                    cam_logits, maps = cam.take(len(rows))
                    del maps
                    if logits.shape != (len(rows), classes) or cam_logits.shape != logits.shape:
                        raise ValueError('Both heads must classify each complete trial exactly once')
                    main = F.cross_entropy(logits, y, label_smoothing=t['label_smoothing'])
                    aux = F.cross_entropy(cam_logits, y, label_smoothing=t['label_smoothing'])
                    loss = p['main_ce_weight'] * main + p['cam'][role + '_ce_weight'] * aux
                    if not torch.isfinite(loss): raise FloatingPointError('Nonfinite CAM-CE loss')
                    loss.backward()
                    if epoch == 0 and seen == 0:
                        for module in (model, cam):
                            grads = [v.grad for v in module.parameters() if v.grad is not None]
                            if (not grads or any(not torch.isfinite(v).all() for v in grads) or
                                    not any(v.abs().sum() > 0 for v in grads)):
                                raise ValueError('Main model and CAM head must both receive finite gradients')
                    norm = torch.nn.utils.clip_grad_norm_(
                        [v for group in opt.param_groups for v in group['params']], t['clip_grad_norm'])
                    if not torch.isfinite(norm): raise FloatingPointError('Nonfinite CAM gradient')
                    opt.step()
                    sums += np.asarray([float(main.detach()), float(aux.detach())]) * len(rows)
                    seen += len(rows)
                factor = .5 * (1 + np.cos(np.pi * (epoch + 1) / epochs))
                for group in opt.param_groups:
                    group['lr'] = float(t['lr']) * group['lr_scale'] * factor
                stats[name] = dict(main_ce=float(sums[0] / seen), cam_ce=float(sums[1] / seen))
            history.append(dict(epoch=epoch + 1, models=stats))
            if (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
                save_state(state_path, dict(identity=identity, epoch=epoch + 1, history=history,
                    models=[m.state_dict() for m in models], cams=[c.state_dict() for c in cams],
                    optimizers=[o.state_dict() for o in optimizers], streams=[r.save() for r in streams],
                    samplers=[g.get_state() for g in samplers]))
            fixed.write_json(out / 'progress.json', dict(epoch=epoch + 1, epochs=epochs, gpu=gpu,
                             pair=job['pair'], dataset=job['dataset'], smoke=smoke))
            print(f"CAM-CE {job['pair']} {job['dataset']} subject={job['subject']} "
                  f"seed={job['seed']} epoch={epoch + 1}/{epochs}", flush=True)
        for cam in cams: cam.close()
        predictions = {}
        eval_y, eval_uid = ((split['y_cal'], cal_uid) if smoke else (split['y_test'], test_uid))
        for name, role, adapter, model, test in zip(names, ('teacher', 'student'), adapters, models,
                                                   inputs if smoke else tests):
            model.eval(); pieces = []
            with torch.no_grad():
                for rows in test.split(p[role]['batch_size']):
                    pieces.append(adapter.forward(model, rows.to(device))[1].argmax(1).cpu())
            predictions[name] = torch.cat(pieces).numpy()
        temporary = out / 'predictions.tmp.npz'
        np.savez_compressed(temporary, uids=np.asarray(eval_uid, dtype=str), y=eval_y, **predictions)
        temporary.replace(out / 'predictions.npz')
        result = dict(job=job, identity=identity, evaluation_scope='calibration' if smoke else 'test',
            predictions_sha256=fixed.sha(out / 'predictions.npz'),
            final_model_sha256=[fixed.state_hash(m) for m in models],
            models={name: dict(accuracy=float(np.mean(pred == eval_y) * 100),
                balanced_accuracy=float(balanced_accuracy_score(eval_y, pred) * 100))
                    for name, pred in predictions.items()}, training_wall_seconds=time.monotonic() - started)
        fixed.write_json(out / 'training.json', dict(identity=identity, history=history))
        fixed.write_json(out / 'evaluation.json', result)
        fixed.write_json(out / 'completion.json', dict(job_id=job['id'],
            evaluation_sha256=fixed.sha(out / 'evaluation.json'),
            predictions_sha256=fixed.sha(out / 'predictions.npz')))
        state_path.unlink(missing_ok=True)
    finally:
        for cam in cams: cam.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resource-marker')
    args = parser.parse_args()
    out = require_external_output(args.folder)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(out, args.gpu, args.smoke)


if __name__ == '__main__':
    main()
