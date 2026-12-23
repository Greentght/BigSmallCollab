"""Matched 3-condition runner (ce_matched, dual_flatten_ce, cam_ce) for Stage 1B small CNNs."""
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
from collab.cam_small_all5 import SmallCNNAuxHead
from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import cam_small_all5_protocol as protocol


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def compute_ece_from_probs(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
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


def compute_nll_from_probs(probs: np.ndarray, y: np.ndarray) -> float:
    p_true = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.log(p_true).mean())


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
    main_probs = softmax_np(main_logits)
    main_pred = main_probs.argmax(axis=-1).astype(np.int64)
    metrics = dict(
        main_accuracy=float((main_pred == y_test).mean() * 100.0),
        main_balanced_accuracy=float(balanced_accuracy_score(y_test, main_pred) * 100.0),
        main_ece=compute_ece_from_probs(main_probs, y_test),
        main_nll=compute_nll_from_probs(main_probs, y_test),
    )
    arrays = dict(main_logits=main_logits, main_pred=main_pred)
    if aux is not None:
        aux_logits = np.concatenate(aux_chunks, axis=0)
        aux_probs = softmax_np(aux_logits)
        aux_pred = aux_probs.argmax(axis=-1).astype(np.int64)
        avg_probs = 0.5 * (main_probs + aux_probs)
        avg_pred = avg_probs.argmax(axis=-1).astype(np.int64)
        metrics.update(
            aux_accuracy=float((aux_pred == y_test).mean() * 100.0),
            aux_balanced_accuracy=float(balanced_accuracy_score(y_test, aux_pred) * 100.0),
            aux_ece=compute_ece_from_probs(aux_probs, y_test),
            aux_nll=compute_nll_from_probs(aux_probs, y_test),
            avg_accuracy=float((avg_pred == y_test).mean() * 100.0),
            avg_balanced_accuracy=float(balanced_accuracy_score(y_test, avg_pred) * 100.0),
            avg_ece=compute_ece_from_probs(avg_probs, y_test),
            avg_nll=compute_nll_from_probs(avg_probs, y_test),
            main_aux_agreement=float((main_pred == aux_pred).mean() * 100.0),
        )
        arrays.update(
            aux_logits=aux_logits,
            aux_pred=aux_pred,
            avg_probs=avg_probs.astype(np.float32),
            avg_pred=avg_pred,
        )
        if map_chunks:
            cam_maps = np.concatenate(map_chunks, axis=0)  # [N, K, T]
            step_preds = cam_maps.argmax(axis=1)  # [N, T]
            metrics['cam_temporal_agreement'] = float((step_preds == aux_pred[:, None]).mean() * 100.0)
            metrics['cam_time_steps'] = int(cam_maps.shape[-1])
            arrays['cam_maps'] = cam_maps
    return metrics, arrays


def train_one_condition(
    condition: str,
    model_name: str,
    dataset: str,
    channels: int,
    classes: int,
    seed: int,
    device,
    shared: dict,
    p: dict,
    t: dict,
    train_x: torch.Tensor,
    test_x: torch.Tensor,
    labels: torch.Tensor,
    y_test: np.ndarray,
    epochs: int,
):
    random.seed(seed)
    np.random.seed(seed)
    adapter, model, stream, init = fixed.build_model(
        model_name, dataset, channels, classes, seed, device, shared)
    if model_name == 'ifnet' and (not model.use_filter_bank or model.radix != 2 or
            len(model.stem.tconv) != 2 or train_x.shape[1] != channels * 2):
        raise ValueError('IFNet must preserve both full-trial frequency branches')

    aux = None
    aux_init_sha = None
    try:
        if condition != 'ce_matched':
            with fixed.initialization_rng(
                seed + shared['model_seed_offsets'][model_name] + shared['auxiliary_head_seed_offset'],
                device,
            ):
                aux = SmallCNNAuxHead(model, model_name, classes, condition).to(device)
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
        sampler = torch.Generator().manual_seed(seed + shared['shuffle_seed_offset'])

        for epoch in range(epochs):
            model.train()
            if aux is not None:
                aux.train()
            seen = 0
            for rows in torch.randperm(len(labels), generator=sampler).split(int(t['batch_size'])):
                y = labels[rows].to(device)
                optimizer.zero_grad(set_to_none=True)
                with stream.use():
                    _, logits = adapter.forward(model, train_x[rows].to(device))
                if logits.shape != (len(rows), classes):
                    raise ValueError(f'Unexpected main logits shape: {tuple(logits.shape)}')
                main_loss = F.cross_entropy(logits, y, label_smoothing=float(t['label_smoothing']))
                if aux is not None:
                    aux_logits, _ = aux.take(len(rows))
                    if aux_logits.shape != logits.shape:
                        raise ValueError(f'Unexpected aux logits shape: {tuple(aux_logits.shape)}')
                    aux_loss = F.cross_entropy(aux_logits, y, label_smoothing=float(t['label_smoothing']))
                    loss = float(p['main_ce_weight']) * main_loss + float(p['aux_ce_weight']) * aux_loss
                else:
                    loss = float(p['main_ce_weight']) * main_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite loss in {model_name}/{condition}')
                loss.backward()
                if epoch == 0 and seen == 0:
                    check_mods = [model] + ([aux] if aux is not None else [])
                    for module in check_mods:
                        grads = [v.grad for v in module.parameters() if v.grad is not None]
                        if (not grads or any(not torch.isfinite(v).all() for v in grads) or
                                not any(v.abs().sum() > 0 for v in grads)):
                            raise ValueError(f'{model_name}/{condition} failed nonzero finite grad check')
                norm = torch.nn.utils.clip_grad_norm_(
                    [v for group in optimizer.param_groups for v in group['params']],
                    float(t['clip_grad_norm']),
                )
                if not torch.isfinite(norm):
                    raise FloatingPointError(f'Nonfinite grad norm in {model_name}/{condition}')
                optimizer.step()
                seen += len(rows)
            scheduler.step()

        metrics, arrays = evaluate_model(adapter, model, aux, test_x, y_test, int(t['batch_size']), device)
        meta = dict(
            initial_model_sha256=init['initial_model_sha256'],
            initial_aux_sha256=aux_init_sha,
            model_param_count=sum(v.numel() for v in model.parameters()),
            aux_param_count=sum(v.numel() for v in aux.parameters()) if aux is not None else 0,
        )
        return metrics, arrays, meta
    finally:
        if aux is not None:
            aux.close()


def run(out: Path, gpu: int, smoke: bool = False):
    artifact, _ = protocol.roots()
    manifest = json.loads((artifact / 'manifest.json').read_text())
    frozen = manifest['frozen']
    job = json.loads((out / 'job.json').read_text())
    if job not in manifest['jobs'] or job['frozen_sha256'] != fixed.digest(frozen):
        raise ValueError('The job differs from the frozen Stage 1B plan')
    for relative, expected in frozen['code_sha256'].items():
        if fixed.sha(fixed.ROOT / relative) != expected:
            raise ValueError(f'Training code changed: {relative}')
    if (fixed.sha(protocol.PARAMETERS) != frozen['parameter_yaml_sha256'] or
            fixed.sha(fixed.PROTOCOL) != frozen['protocol_yaml_sha256']):
        raise ValueError('Stage 1B parameters or protocol changed after preparation')

    p = frozen['parameters']
    shared = frozen['protocol']
    model_name = job['model']
    t = p['models'][model_name]
    entry = dict(
        epochs=p['epochs'],
        final_epoch_selection=p['final_epoch_selection'],
        main_ce_weight=p['main_ce_weight'],
        aux_ce_weight=p['aux_ce_weight'],
        aux_head_lr_multiplier=p['aux_head_lr_multiplier'],
        conditions=p['conditions'],
        model=t,
    )
    if fixed.digest(entry) != job['parameter_sha256'] or fixed.digest(shared) != job['protocol_sha256']:
        raise ValueError('Stage 1B parameter or protocol hash differs')

    device = torch.device(f'cuda:{gpu}')
    torch.cuda.set_device(device)
    torch.set_num_threads(shared['cpu_threads'])
    if torch.get_num_interop_threads() != shared['cpu_threads']:
        torch.set_num_interop_threads(shared['cpu_threads'])
    torch.backends.cudnn.deterministic = shared['cudnn_deterministic']
    torch.backends.cudnn.benchmark = shared['cudnn_benchmark']

    source, split, cal_uid, test_uid = fixed.data_for(job['dataset'], job['subject'], job['seed'], shared)
    channels = int(split['x_cal_raw'].shape[1])
    classes = int(config.load_dataset_config(job['dataset'])['num_classes'])
    epochs = 2 if smoke else int(p['epochs'])
    started = time.monotonic()

    # Preprocess once (deterministic for small CNNs) and verify all 3 conditions start from identical init hash.
    adapter_tmp, _, _, _ = fixed.build_model(
        model_name, job['dataset'], channels, classes, job['seed'], device, shared)
    train_x, test_x, details = fixed.prepare_input(model_name, job['dataset'], split, adapter_tmp)
    labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
    y_test = np.asarray(split['y_test'], dtype=np.int64)

    cond_metrics = {}
    cond_meta = {}
    pred_hashes = {}
    for cond in p['conditions']:
        metrics, arrays, meta = train_one_condition(
            cond, model_name, job['dataset'], channels, classes, int(job['seed']),
            device, shared, p, t, train_x, test_x, labels, y_test, epochs,
        )
        cond_metrics[cond] = metrics
        cond_meta[cond] = meta
        npz_path = out / f'{cond}_predictions.npz'
        np.savez_compressed(npz_path, uids=np.asarray(test_uid), y=y_test, **arrays)
        pred_hashes[cond] = fixed.sha(npz_path)

    init_hashes = {cond_meta[c]['initial_model_sha256'] for c in p['conditions']}
    if len(init_hashes) != 1:
        raise ValueError(f'Matched conditions diverged in initial model hash: {init_hashes}')

    identity = dict(
        method='cam_small_all5',
        parameters=entry,
        parameter_sha256=job['parameter_sha256'],
        protocol=shared,
        protocol_sha256=job['protocol_sha256'],
        source_manifest_sha256=source.source_manifest_sha256,
        train_uid_sha256=fixed.uid_hash(cal_uid),
        test_uid_sha256=fixed.uid_hash(test_uid),
        initial_model_sha256=next(iter(init_hashes)),
        condition_meta=cond_meta,
        preprocessing=dict(
            details=details,
            train_shape=list(train_x.shape),
            test_shape=list(test_x.shape),
            train_sha256=fixed.array_sha(train_x.numpy()),
        ),
        smoke=smoke,
        epochs=epochs,
        code_sha256=frozen['code_sha256'],
        environment=dict(torch=torch.__version__, cuda=torch.version.cuda),
        train_count=len(cal_uid),
        test_count=len(test_uid),
    )
    evaluation = dict(
        job=job,
        identity=identity,
        metrics=cond_metrics,
        elapsed_seconds=round(time.monotonic() - started, 3),
    )
    fixed.write_json(out / 'evaluation.json', evaluation)
    fixed.write_json(out / 'completion.json', dict(
        job_id=job['id'],
        evaluation_sha256=fixed.sha(out / 'evaluation.json'),
        predictions_sha256=pred_hashes,
    ))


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
