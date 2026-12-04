"""Single-model fixed-protocol runner for Stage 1 CAM mechanism verification."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import balanced_accuracy_score

import config
from collab.cam_mechanism import Stage1AuxHead
from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import cam_stage1_protocol as protocol


def save_state(path: Path, value):
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    try:
        torch.save(value, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def compute_ece(logits: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    conf = probs.max(axis=-1)
    pred = probs.argmax(axis=-1)
    acc = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(acc[mask].mean() - conf[mask].mean())
    return float(ece)


def compute_nll(logits: np.ndarray, y: np.ndarray) -> float:
    t_logits = torch.as_tensor(logits, dtype=torch.float64)
    t_y = torch.as_tensor(y, dtype=torch.long)
    return float(F.cross_entropy(t_logits, t_y).item())


def evaluate_model(adapter, model, aux, x_test, y_test, batch_size: int, device):
    model.eval()
    if aux is not None:
        aux.eval()
    main_chunks, aux_chunks, map_chunks = [], [], []
    n = len(y_test)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            xb = x_test[start:start + batch_size].to(device)
            _, logits = adapter.forward(model, xb)
            main_chunks.append(logits.detach().cpu().numpy().astype(np.float32))
            if aux is not None:
                aux_logits, maps = aux.take(len(xb))
                aux_chunks.append(aux_logits.detach().cpu().numpy().astype(np.float32))
                if maps is not None:
                    map_chunks.append(maps.detach().cpu().numpy().astype(np.float32))
    main_logits = np.concatenate(main_chunks, axis=0)
    main_pred = main_logits.argmax(axis=-1).astype(np.int64)
    metrics = dict(
        main_accuracy=float((main_pred == y_test).mean() * 100.0),
        main_balanced_accuracy=float(balanced_accuracy_score(y_test, main_pred) * 100.0),
        main_ece=compute_ece(main_logits, y_test),
        main_nll=compute_nll(main_logits, y_test),
    )
    arrays = dict(main_logits=main_logits, main_pred=main_pred)
    if aux is not None:
        aux_logits = np.concatenate(aux_chunks, axis=0)
        aux_pred = aux_logits.argmax(axis=-1).astype(np.int64)
        avg_logits = 0.5 * (main_logits + aux_logits)
        avg_pred = avg_logits.argmax(axis=-1).astype(np.int64)
        metrics.update(
            aux_accuracy=float((aux_pred == y_test).mean() * 100.0),
            aux_balanced_accuracy=float(balanced_accuracy_score(y_test, aux_pred) * 100.0),
            aux_ece=compute_ece(aux_logits, y_test),
            aux_nll=compute_nll(aux_logits, y_test),
            avg_accuracy=float((avg_pred == y_test).mean() * 100.0),
            avg_balanced_accuracy=float(balanced_accuracy_score(y_test, avg_pred) * 100.0),
            avg_ece=compute_ece(avg_logits, y_test),
            avg_nll=compute_nll(avg_logits, y_test),
            main_aux_agreement=float((main_pred == aux_pred).mean() * 100.0),
        )
        arrays.update(
            aux_logits=aux_logits,
            aux_pred=aux_pred,
            avg_logits=avg_logits,
            avg_pred=avg_pred,
        )
        if map_chunks:
            cam_maps = np.concatenate(map_chunks, axis=0)  # [N, K, T]
            step_preds = cam_maps.argmax(axis=1)  # [N, T]
            temporal_agreement = float((step_preds == aux_pred[:, None]).mean() * 100.0)
            metrics['cam_temporal_agreement'] = temporal_agreement
            metrics['cam_time_steps'] = int(cam_maps.shape[-1])
            arrays['cam_maps'] = cam_maps
    return metrics, arrays


def run(out: Path, gpu: int, smoke: bool = False):
    artifact, _ = protocol.roots()
    manifest = json.loads((artifact / 'manifest.json').read_text())
    frozen = manifest['frozen']
    job = json.loads((out / 'job.json').read_text())
    if job not in manifest['jobs'] or job['frozen_sha256'] != fixed.digest(frozen):
        raise ValueError('The job differs from the frozen Stage 1 plan')
    for relative, expected in frozen['code_sha256'].items():
        if fixed.sha(fixed.ROOT / relative) != expected:
            raise ValueError(f'Training code changed: {relative}')
    if (fixed.sha(protocol.PARAMETERS) != frozen['parameter_yaml_sha256'] or
            fixed.sha(fixed.PROTOCOL) != frozen['protocol_yaml_sha256']):
        raise ValueError('Stage 1 parameters or shared protocol changed after preparation')
    for weight in frozen['weights'].values():
        st = Path(weight['path']).stat()
        if (st.st_size, st.st_mtime_ns) != (weight['bytes'], weight['mtime_ns']):
            raise ValueError('Official pretrained weights changed')

    p = frozen['parameters']
    shared = frozen['protocol']
    model_name = job['model']
    condition = job['condition']
    t = p['models'][model_name]
    entry = dict(
        epochs=p['epochs'],
        final_epoch_selection=p['final_epoch_selection'],
        main_ce_weight=p['main_ce_weight'],
        aux_ce_weight=p['aux_ce_weight'] if condition != 'ce_matched' else 0.0,
        aux_head_lr_multiplier=p['aux_head_lr_multiplier'],
        condition=condition,
        model=t,
    )
    if fixed.digest(entry) != job['parameter_sha256'] or fixed.digest(shared) != job['protocol_sha256']:
        raise ValueError('Stage 1 entry or protocol hash differs')

    device = torch.device(f'cuda:{gpu}')
    torch.cuda.set_device(device)
    torch.set_num_threads(shared['cpu_threads'])
    if torch.get_num_interop_threads() != shared['cpu_threads']:
        torch.set_num_interop_threads(shared['cpu_threads'])
    torch.backends.cudnn.deterministic = shared['cudnn_deterministic']
    torch.backends.cudnn.benchmark = shared['cudnn_benchmark']
    random.seed(job['seed'])
    np.random.seed(job['seed'])

    source, split, cal_uid, test_uid = fixed.data_for(job['dataset'], job['subject'], job['seed'], shared)
    channels = int(split['x_cal_raw'].shape[1])
    classes = int(config.load_dataset_config(job['dataset'])['num_classes'])
    epochs = 2 if smoke else int(p['epochs'])
    state_path = out / 'training_state.pt'
    started = time.monotonic()

    aux = None
    try:
        adapter, model, stream, init = fixed.build_model(
            model_name, job['dataset'], channels, classes, job['seed'], device, shared)
        train_x, test_x, details = fixed.prepare_input(model_name, job['dataset'], split, adapter)
        if model_name == 'ifnet' and (not model.use_filter_bank or model.radix != 2 or
                len(model.stem.tconv) != 2 or train_x.shape[1] != channels * 2):
            raise ValueError('IFNet must preserve both full-trial frequency branches')

        aux_init_sha = None
        if condition != 'ce_matched':
            with fixed.initialization_rng(
                job['seed'] + shared['model_seed_offsets'][model_name] + shared['auxiliary_head_seed_offset'],
                device,
            ):
                aux = Stage1AuxHead(model, model_name, classes, condition, in_channels=channels).to(device)
            aux_init_sha = fixed.state_hash(aux)

        opt_cls = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[t['optimizer_type']]
        groups = [dict(params=list(model.parameters()), lr_scale=1.0)]
        if aux is not None:
            groups.append(dict(
                params=list(aux.parameters()),
                lr=float(t['lr']) * float(p['aux_head_lr_multiplier']),
                lr_scale=float(p['aux_head_lr_multiplier']),
            ))
        optimizer = opt_cls(
            groups,
            lr=float(t['lr']),
            weight_decay=float(t['weight_decay']),
            eps=float(t['optimizer_eps']),
            betas=tuple(t['optimizer_betas']),
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(p['epochs']), eta_min=0.0)
        sampler = torch.Generator().manual_seed(job['seed'] + shared['shuffle_seed_offset'])

        identity = dict(
            method=f'stage1_{condition}',
            condition=condition,
            parameters=entry,
            parameter_sha256=job['parameter_sha256'],
            protocol=shared,
            protocol_sha256=job['protocol_sha256'],
            source_manifest_sha256=source.source_manifest_sha256,
            train_uid_sha256=fixed.uid_hash(cal_uid),
            test_uid_sha256=fixed.uid_hash(test_uid),
            initial_model=init,
            initial_aux_sha256=aux_init_sha,
            preprocessing=dict(
                details=details,
                train_shape=list(train_x.shape),
                test_shape=list(test_x.shape),
                train_sha256=fixed.array_sha(train_x.numpy()),
                adapter_parameters=getattr(adapter, 'cfg', {}),
            ),
            smoke=smoke,
            epochs=epochs,
            code_sha256=frozen['code_sha256'],
            environment=dict(torch=torch.__version__, cuda=torch.version.cuda),
            train_count=len(cal_uid),
            test_count=len(test_uid),
            aux_param_count=sum(v.numel() for v in aux.parameters()) if aux is not None else 0,
            model_param_count=sum(v.numel() for v in model.parameters()),
        )

        if (out / 'evaluation.json').exists():
            doc = json.loads((out / 'evaluation.json').read_text())
            if doc['identity'] != identity or doc['job'] != job:
                raise ValueError('Existing completed Stage 1 identity differs')
            fixed.write_json(out / 'completion.json', dict(
                job_id=job['id'],
                evaluation_sha256=fixed.sha(out / 'evaluation.json'),
                predictions_sha256=fixed.sha(out / 'predictions.npz'),
            ))
            return

        labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
        start_epoch, history = 0, []
        if state_path.exists():
            saved = torch.load(state_path, map_location='cpu', weights_only=False)
            if saved['identity'] != identity:
                raise ValueError('Resume identity differs')
            model.load_state_dict(saved['model'])
            if aux is not None:
                aux.load_state_dict(saved['aux'])
            optimizer.load_state_dict(saved['optimizer'])
            scheduler.load_state_dict(saved['scheduler'])
            stream.load(saved['stream'])
            sampler.set_state(saved['sampler'])
            start_epoch = int(saved['epoch'])
            history = list(saved['history'])

        fixed.write_json(out / 'resolved_identity.json', identity)
        for epoch in range(start_epoch, epochs):
            model.train()
            if aux is not None:
                aux.train()
            sums = np.zeros(2, dtype=np.float64)
            seen = 0
            for rows in torch.randperm(len(labels), generator=sampler).split(int(t['batch_size'])):
                y = labels[rows].to(device)
                optimizer.zero_grad(set_to_none=True)
                with stream.use():
                    _, logits = adapter.forward(model, train_x[rows].to(device))
                if logits.shape != (len(rows), classes):
                    raise ValueError(f'Unexpected main logits shape: {tuple(logits.shape)}')
                main_loss = F.cross_entropy(logits, y, label_smoothing=float(t['label_smoothing']))
                aux_loss_val = 0.0
                if aux is not None:
                    aux_logits, _ = aux.take(len(rows))
                    if aux_logits.shape != logits.shape:
                        raise ValueError(f'Unexpected aux logits shape: {tuple(aux_logits.shape)}')
                    aux_loss = F.cross_entropy(aux_logits, y, label_smoothing=float(t['label_smoothing']))
                    loss = float(p['main_ce_weight']) * main_loss + float(p['aux_ce_weight']) * aux_loss
                    aux_loss_val = float(aux_loss.detach())
                else:
                    loss = float(p['main_ce_weight']) * main_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite Stage 1 loss')
                loss.backward()
                if epoch == 0 and seen == 0:
                    check_mods = [model] + ([aux] if aux is not None else [])
                    for module in check_mods:
                        grads = [v.grad for v in module.parameters() if v.grad is not None]
                        if (not grads or any(not torch.isfinite(v).all() for v in grads) or
                                not any(v.abs().sum() > 0 for v in grads)):
                            raise ValueError('Model/aux must receive finite nonzero gradients on step 0')
                norm = torch.nn.utils.clip_grad_norm_(
                    [v for group in optimizer.param_groups for v in group['params']],
                    float(t['clip_grad_norm']),
                )
                if not torch.isfinite(norm):
                    raise FloatingPointError('Nonfinite gradient norm')
                optimizer.step()
                sums += np.asarray([float(main_loss.detach()), aux_loss_val]) * len(rows)
                seen += len(rows)
            scheduler.step()
            history.append(dict(
                epoch=epoch + 1,
                main_ce=float(sums[0] / seen),
                aux_ce=float(sums[1] / seen) if aux is not None else 0.0,
                lr=float(optimizer.param_groups[0]['lr']),
            ))
            fixed.write_json(out / 'progress.json', dict(
                job_id=job['id'],
                group=job['group'],
                dataset=job['dataset'],
                model=model_name,
                condition=condition,
                subject=job['subject'],
                seed=job['seed'],
                epoch=epoch + 1,
                epochs=epochs,
                smoke=smoke,
                updated_unix=time.time(),
            ))
            if (epoch + 1) % 20 == 0 and (epoch + 1) < epochs:
                save_state(state_path, dict(
                    identity=identity,
                    epoch=epoch + 1,
                    history=history,
                    model=model.state_dict(),
                    aux=aux.state_dict() if aux is not None else None,
                    optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(),
                    stream=stream.save(),
                    sampler=sampler.get_state(),
                ))

        y_test = np.asarray(split['y_test'], dtype=np.int64)
        metrics, arrays = evaluate_model(adapter, model, aux, test_x, y_test, int(t['batch_size']), device)
        np.savez_compressed(
            out / 'predictions.npz',
            uids=np.asarray(test_uid),
            y=y_test,
            **arrays,
        )
        evaluation = dict(
            job=job,
            identity=identity,
            metrics=metrics,
            history=history,
            elapsed_seconds=round(time.monotonic() - started, 3),
        )
        fixed.write_json(out / 'evaluation.json', evaluation)
        fixed.write_json(out / 'completion.json', dict(
            job_id=job['id'],
            evaluation_sha256=fixed.sha(out / 'evaluation.json'),
            predictions_sha256=fixed.sha(out / 'predictions.npz'),
        ))
        state_path.unlink(missing_ok=True)
    finally:
        if aux is not None:
            aux.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resource-marker', default='')
    args = parser.parse_args()
    run(Path(args.folder), args.gpu, smoke=args.smoke)


if __name__ == '__main__':
    main()
