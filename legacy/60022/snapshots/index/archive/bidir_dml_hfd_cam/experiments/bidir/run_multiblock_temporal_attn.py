"""Fixed-protocol runner for Multi-Block Temporal Attention Transfer (MBTA).

Runs Teacher -> Student multi-block temporal attention distillation matched
against the frozen current CE cohort (ce_rng_replay + fewshot_ce_fixed.yaml),
leaving teacher training on its native CE trajectory and recording calibration
diagnostics (real / sample-shuffled / time-shifted loss, off-diagonal affinity
correlation, and main-vs-auxiliary gradient probes).
"""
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

import config
from collab.multiblock_temporal_attn import (
    MultiBlockTemporalAttentionLoss,
    StudentTemporalCapture,
    TeacherBlockCapture,
)
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.storage import REPORTS_ROOT, RESULTS_ROOT, require_external_output

PARAMETERS = f.ROOT / 'configs/methods/multiblock_temporal_attn.yaml'
CE_PARAMETERS = f.ROOT / 'configs/experiments/fewshot_ce_fixed.yaml'
CE_REGISTRY = REPORTS_ROOT / 'fixed_ce_reference_v1/source_registry.json'


def _ramp(epoch: int, warmup_epochs: int, ramp_epochs: int) -> float:
    if ramp_epochs <= 0:
        return 1.0 if epoch > warmup_epochs else 0.0
    return min(1.0, max(0.0, (epoch - warmup_epochs) / float(ramp_epochs)))


def _gradient_probe(main: torch.Tensor, auxiliary: torch.Tensor, model: torch.nn.Module) -> dict:
    name, param = next((n, v) for n, v in model.named_parameters() if v.requires_grad and v.ndim >= 2)
    a = torch.autograd.grad(main, param, retain_graph=True, allow_unused=True)[0]
    b = torch.autograd.grad(auxiliary, param, retain_graph=True, allow_unused=True)[0]
    if a is None or b is None:
        return dict(parameter=name, main_gradient_present=a is not None, auxiliary_gradient_present=b is not None)
    a, b = a.detach().flatten(), b.detach().flatten()
    an, bn = float(a.norm()), float(b.norm())
    return dict(
        parameter=name,
        main_gradient_norm=an,
        auxiliary_gradient_norm=bn,
        cosine=float(F.cosine_similarity(a[None], b[None])[0]) if an > 0 and bn > 0 else None,
        auxiliary_to_main_ratio=bn / an if an > 0 else None,
        scope='calibration_training_batch_not_validation',
    )


def _student_feature_dim(student_name: str, model: torch.nn.Module) -> int:
    if student_name == 'ifnet':
        return int(model.stem.out_planes)
    if student_name == 'eegnet':
        return int(model.conv3_pointwise.out_channels)
    if student_name == 'adfcnn':
        return int(model.backbone.w_q.in_features) * 2
    raise ValueError(f'Unsupported student architecture: {student_name}')


def _load_ce_reference(dataset: str, model_name: str, subject: int, seed: int) -> dict:
    ce_params = f.parameter_yaml(CE_PARAMETERS)
    registry = json.loads(CE_REGISTRY.read_text())
    if f.digest(ce_params) != registry['parameter_sha256']:
        raise ValueError('Current CE parameters and retained registry differ')
    for rec in registry['records']:
        if (rec['dataset'], rec['model'], rec['subject'], rec['seed']) == (dataset, model_name, subject, seed):
            path = Path(rec['path'])
            if f.sha(path) != rec['evaluation_sha256']:
                raise ValueError('Retained CE evaluation changed')
            doc = json.loads(path.read_text())
            cp = ce_params[dataset][f.NAMES[model_name]]
            if f.digest(cp) != rec['parameter_sha256']:
                raise ValueError('CE entry hash mismatch')
            return {**rec, 'identity': doc['identity'], 'parameters': cp}
    raise KeyError(f'Missing CE reference for {(dataset, model_name, subject, seed)}')


def run_job(
    pair: str,
    dataset: str,
    subject: int,
    seed: int,
    gpu: int,
    out_dir: Path,
    smoke: bool = False,
    student_mode: str | None = None,
    attention_type: str | None = None,
    temperature: float | None = None,
    center_time: bool | None = None,
    student_weight: float | None = None,
    shuffle_target: bool = False,
) -> dict:
    out_dir = require_external_output(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = f.parameter_yaml(PARAMETERS)
    mod_cfg = dict(cfg['module'])
    if student_mode is not None:
        mod_cfg['student_mode'] = student_mode
    if attention_type is not None:
        mod_cfg['attention_type'] = attention_type
    if temperature is not None:
        mod_cfg['temperature'] = float(temperature)
    if center_time is not None:
        mod_cfg['center_time'] = bool(center_time)
    if student_weight is not None:
        mod_cfg['student_weight'] = float(student_weight)
    mod_cfg['shuffle_target'] = bool(shuffle_target)

    protocol = f.load_protocol()
    device = torch.device(f'cuda:{gpu}' if gpu >= 0 else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    np.random.seed(seed)

    source, split, cal_uids, test_uids = f.data_for(dataset, subject, seed, protocol)
    classes = int(config.load_dataset_config(dataset)['num_classes'])
    teacher_name, student_name = pair.split('_')
    names, roles = (teacher_name, student_name), ('teacher', 'student')

    refs = [_load_ce_reference(dataset, name, subject, seed) for name in names]
    models, adapters, streams, inputs, tests, opts = [], [], [], [], [], []
    traces, preps = {}, {}

    started = time.monotonic()
    t_cap = s_cap = None
    try:
        for name, ref in zip(names, refs):
            rid = ref['identity']
            if (source.source_manifest_sha256 != rid['source_manifest_sha256']
                    or f.uid_hash(cal_uids) != rid['train_uid_sha256']
                    or f.uid_hash(test_uids) != rid['test_uid_sha256']):
                raise ValueError(f'Source or trial split differs from frozen CE for {name}')
            adapter, model, stream, trace = build_ce_replay(
                name, dataset, split, classes, seed, device, ref, protocol
            )
            x_cal, x_test, prep = f.prepare_input(name, dataset, split, adapter)
            adapters.append(adapter)
            models.append(model)
            streams.append(stream)
            inputs.append(x_cal)
            tests.append(x_test)
            traces[name] = trace
            preps[name] = prep

        t_cap = TeacherBlockCapture(
            models[0], teacher_name, blocks=mod_cfg['teacher_blocks'][teacher_name]
        )
        s_cap = StudentTemporalCapture(
            models[1], student_name, layers=mod_cfg['student_layers'][student_name]
        )
        s_dim = _student_feature_dim(student_name, models[1])
        mbta = MultiBlockTemporalAttentionLoss(
            student_dim=s_dim,
            student_mode=mod_cfg['student_mode'],
            attention_type=mod_cfg['attention_type'],
            temperature=float(mod_cfg['temperature']),
            center_time=bool(mod_cfg['center_time']),
            block_weighting=str(mod_cfg['block_weighting']),
            proj_dim=mod_cfg.get('proj_dim'),
            seed=seed + int(mod_cfg['head_seed_offset']) + int(protocol['model_seed_offsets'][student_name]),
        ).to(device)

        for i, ref in enumerate(refs):
            p_ce = ref['parameters']
            params = list(models[i].parameters())
            if i == 1:
                params += list(mbta.parameters())
            opt_cls = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[p_ce['optimizer_type']]
            opts.append(opt_cls(
                params,
                lr=float(p_ce['lr']),
                weight_decay=float(p_ce['weight_decay']),
                eps=float(p_ce['optimizer_eps']),
                betas=tuple(p_ce['optimizer_betas']),
            ))

        batches = [int(refs[0]['parameters']['batch_size']), int(refs[1]['parameters']['batch_size'])]
        if max(batches) % min(batches) != 0:
            raise ValueError(f'Native batches {batches} require a common integer macro-batch')
        big_idx = 0 if batches[0] >= batches[1] else 1
        small_idx = 1 - big_idx

        total_epochs = 2 if smoke else int(cfg['epochs'])
        generator = torch.Generator().manual_seed(seed + int(protocol['shuffle_seed_offset']))
        labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
        probes, history = [], []

        def forward_model(idx: int, rows: torch.Tensor):
            with streams[idx].use(len(rows)):
                _, logits = adapters[idx].forward(models[idx], inputs[idx][rows].to(device))
            feats = t_cap.take(len(rows)) if idx == 0 else s_cap.take(len(rows))
            return logits, feats

        for epoch in range(total_epochs):
            models[0].train()
            models[1].train()
            mbta.train()
            order = torch.randperm(len(labels), generator=generator)
            totals = np.zeros((2, 3), dtype=np.float64)
            seen = np.zeros(2, dtype=np.float64)
            is_diag = smoke or (epoch + 1) in (1, 10, 50, 100)
            sampled = False

            eff_w = float(mod_cfg['student_weight']) * _ramp(
                epoch + 1, int(mod_cfg['warmup_epochs']), int(mod_cfg['ramp_epochs'])
            )

            def step_teacher(rows: torch.Tensor, z_t: torch.Tensor):
                y = labels[rows].to(device)
                ce_t = F.cross_entropy(z_t, y, label_smoothing=float(refs[0]['parameters']['label_smoothing']))
                ce_t.backward()
                torch.nn.utils.clip_grad_norm_(
                    models[0].parameters(), float(refs[0]['parameters']['clip_grad_norm'])
                )
                opts[0].step()
                totals[0] += np.asarray([float(ce_t.detach()), 0.0, float(ce_t.detach())]) * len(rows)
                seen[0] += len(rows)

            def step_student(rows: torch.Tensor, z_s: torch.Tensor, s_feat: torch.Tensor, t_blocks: list[torch.Tensor]):
                nonlocal sampled
                y = labels[rows].to(device)
                ce_s = F.cross_entropy(z_s, y, label_smoothing=float(refs[1]['parameters']['label_smoothing']))
                target_blocks = [blk.roll(1, dims=0) for blk in t_blocks] if shuffle_target else t_blocks
                aux, diag = mbta(target_blocks, s_feat, detach_teacher=True, compute_diagnostics=is_diag and not sampled)
                weighted_aux = eff_w * aux
                if is_diag and not sampled:
                    probes.append(dict(
                        epoch=epoch + 1,
                        model=student_name,
                        main_ce=float(ce_s.detach()),
                        module_loss=float(aux.detach()),
                        effective_weight=eff_w,
                        **_gradient_probe(ce_s, weighted_aux, models[1]),
                        **diag,
                    ))
                    sampled = True
                loss = float(cfg['main_ce_weight']) * ce_s + weighted_aux
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite MBTA student loss')
                loss.backward()
                s_params = [v for group in opts[1].param_groups for v in group['params']]
                norm = torch.nn.utils.clip_grad_norm_(s_params, float(refs[1]['parameters']['clip_grad_norm']))
                if not torch.isfinite(norm):
                    raise FloatingPointError('Nonfinite MBTA student gradient')
                opts[1].step()
                totals[1] += np.asarray([float(ce_s.detach()), float(aux.detach()), float(loss.detach())]) * len(rows)
                seen[1] += len(rows)

            for macro in order.split(batches[big_idx]):
                if big_idx == 0:
                    # Teacher batch >= Student batch (e.g. NeuroGPT 32 vs IFNet 16, or CBraMod 16 vs IFNet 16)
                    opts[0].zero_grad(set_to_none=True)
                    z_t, t_blocks_macro = forward_model(0, macro)
                    t_detached = [blk.detach() for blk in t_blocks_macro]
                    pos = 0
                    for sub in macro.split(batches[1]):
                        opts[1].zero_grad(set_to_none=True)
                        z_s, s_feat = forward_model(1, sub)
                        t_slice = [blk[pos:pos + len(sub)] for blk in t_detached]
                        step_student(sub, z_s, s_feat, t_slice)
                        pos += len(sub)
                    step_teacher(macro, z_t)
                else:
                    # Student batch > Teacher batch (e.g. MIRepNet 8 vs IFNet 16, or CBraMod 16 vs EEGNet 32)
                    opts[1].zero_grad(set_to_none=True)
                    z_s, s_feat = forward_model(1, macro)
                    collected: list[list[torch.Tensor]] | None = None
                    for sub in macro.split(batches[0]):
                        opts[0].zero_grad(set_to_none=True)
                        z_t, t_blocks_sub = forward_model(0, sub)
                        if collected is None:
                            collected = [[] for _ in t_blocks_sub]
                        for bucket, blk in zip(collected, t_blocks_sub):
                            bucket.append(blk.detach().clone())
                        step_teacher(sub, z_t)
                    assert collected is not None
                    t_blocks_macro = [torch.cat(bucket, dim=0) for bucket in collected]
                    step_student(macro, z_s, s_feat, t_blocks_macro)

            for i in range(2):
                factor = 0.5 * (1.0 + np.cos(np.pi * (epoch + 1) / float(cfg['epochs'])))
                for group in opts[i].param_groups:
                    group['lr'] = float(refs[i]['parameters']['lr']) * factor
            history.append(dict(
                epoch=epoch + 1,
                mean_losses=[(totals[i] / seen[i]).tolist() for i in range(2)],
            ))

        eval_y, eval_uid = (split['y_cal'], cal_uids) if smoke else (split['y_test'], test_uids)
        preds = {}
        for i, name in enumerate(names):
            models[i].eval()
            x_eval = inputs[i] if smoke else tests[i]
            parts = []
            with torch.no_grad():
                for chunk in x_eval.split(batches[i]):
                    parts.append(adapters[i].forward(models[i], chunk.to(device))[1].argmax(-1).cpu())
            preds[name] = torch.cat(parts).numpy()

        metrics = {
            name: dict(
                accuracy=float(np.mean(pred == eval_y) * 100.0),
                balanced_accuracy=float(
                    np.mean([np.mean(pred[eval_y == c] == c) for c in np.unique(eval_y)]) * 100.0
                ),
            )
            for name, pred in preds.items()
        }
        result = dict(
            method=cfg['method'],
            pair=pair,
            dataset=dataset,
            subject=subject,
            seed=seed,
            smoke=smoke,
            epochs=total_epochs,
            evaluation_scope='calibration' if smoke else 'test',
            module=mod_cfg,
            models=metrics,
            probes=probes,
            wall_seconds=time.monotonic() - started,
        )
        np.savez_compressed(out_dir / 'predictions.npz', uids=np.asarray(eval_uid, dtype=str), y=eval_y, **preds)
        f.write_json(out_dir / 'evaluation.json', result)
        f.write_json(out_dir / 'training.json', dict(history=history, initial=traces, preprocessing=preps))
        return result
    finally:
        if t_cap is not None:
            t_cap.close()
        if s_cap is not None:
            s_cap.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pair', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--subject', type=int, required=True)
    parser.add_argument('--seed', type=int, default=666)
    parser.add_argument('--gpu', type=int, default=-1)
    parser.add_argument('--out', default=None)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--student-mode', default=None)
    parser.add_argument('--attention-type', default=None)
    parser.add_argument('--temperature', type=float, default=None)
    parser.add_argument('--no-center-time', action='store_true')
    parser.add_argument('--student-weight', type=float, default=None)
    parser.add_argument('--shuffle-target', action='store_true')
    a = parser.parse_args()
    default_out = RESULTS_ROOT / 'bidir' / 'mbta_v1' / (
        'smoke' if a.smoke else 'runs'
    ) / f'{a.pair}_{a.dataset}_s{a.subject}_seed{a.seed}'
    out_dir = Path(a.out) if a.out else default_out
    res = run_job(
        pair=a.pair,
        dataset=a.dataset,
        subject=a.subject,
        seed=a.seed,
        gpu=a.gpu,
        out_dir=out_dir,
        smoke=a.smoke,
        student_mode=a.student_mode,
        attention_type=a.attention_type,
        temperature=a.temperature,
        center_time=False if a.no_center_time else None,
        student_weight=a.student_weight,
        shuffle_target=a.shuffle_target,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
