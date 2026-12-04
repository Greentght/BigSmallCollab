"""Fixed-protocol runner for Multi-Block Class-Specific Temporal Attention (MB-CTA).

Trains detached per-block CAM probes on the large teacher (preserving 100%
exact teacher CE trajectory and spatial electrodes on CBraMod) and transfers
the aggregated class-specific temporal attention distribution to the student's
own native per-time logit decomposition (``native_logit_cam``, zero extra
student parameters / zero auxiliary student CE) or an auxiliary student
``TemporalCAM`` head (``student_cam_head``). ``native_logit_cam_with_cam``
keeps the same auxiliary CAM CE while transferring to the native classifier maps.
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
from collab.multiblock_class_temporal_attn import (
    DetachedMultiBlockCAMProbes,
    MultiBlockClassTemporalAttentionLoss,
    NativeStudentLogitCAM,
)
from collab.multiblock_temporal_attn import TEACHER_BLOCKS
from collab.temporal_cam import TemporalCAM
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.bidir.run_multiblock_temporal_attn import (
    _gradient_probe,
    _load_ce_reference,
    _ramp,
)
from experiments.storage import RESULTS_ROOT, require_external_output


STUDENT_MODES = ('native_logit_cam', 'student_cam_head', 'native_logit_cam_with_cam')


def build_student_attention(model, name, classes, seed, device, protocol,
                            student_mode, cam_head_seed_offset=520009):
    """Keep auxiliary initialization isolated from both retained model RNG streams."""
    if student_mode not in STUDENT_MODES:
        raise ValueError(f'Unknown student_mode: {student_mode}')
    native = (NativeStudentLogitCAM(model, name)
              if student_mode in ('native_logit_cam', 'native_logit_cam_with_cam') else None)
    cam = None
    if student_mode in ('student_cam_head', 'native_logit_cam_with_cam'):
        with f.initialization_rng(seed + cam_head_seed_offset + int(protocol['model_seed_offsets'][name]), device):
            cam = TemporalCAM(model, name, classes).to(device)
    return native, cam


def take_student_attention(native, cam, batch):
    logits, maps = cam.take(batch) if cam is not None else (None, None)
    if native is not None:
        maps = native.take_class_maps(batch)
    return logits, maps


def student_objective(main_ce, cam_ce, cam_weight, auxiliary, effective_weight):
    base = main_ce if cam_ce is None else main_ce + cam_weight * cam_ce
    # The zero-transfer condition executes precisely the standalone CAM backward.
    return base if effective_weight == 0 else base + effective_weight * auxiliary


def run_job(
    pair: str,
    dataset: str,
    subject: int,
    seed: int,
    gpu: int,
    out_dir: Path,
    smoke: bool = False,
    student_mode: str = 'native_logit_cam',
    temperature: float = 1.0,
    student_weight: float = 0.5,
    probe_lr: float = 1e-3,
    probe_wd: float = 1e-2,
    warmup_epochs: int = 5,
    ramp_epochs: int = 5,
    block_weighting: str = 'uniform',
    target_class_only: bool = False,
    shuffle_target: bool = False,
    uniform_target: bool = False,
    cam_weight: float = 0.5,
    cam_head_seed_offset: int = 520009,
) -> dict:
    if student_mode not in STUDENT_MODES:
        raise ValueError(f'Unknown student_mode: {student_mode}')
    if shuffle_target and uniform_target:
        raise ValueError('Cannot set both shuffle_target and uniform_target')
    out_dir = require_external_output(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    protocol = f.load_protocol()
    device = torch.device(f'cuda:{gpu}' if gpu >= 0 else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    np.random.seed(seed)

    source, split, cal_uids, test_uids = f.data_for(dataset, subject, seed, protocol)
    classes = int(config.load_dataset_config(dataset)['num_classes'])
    in_channels = int(split['x_cal_raw'].shape[1])
    teacher_name, student_name = pair.split('_')
    names = (teacher_name, student_name)

    refs = [_load_ce_reference(dataset, name, subject, seed) for name in names]
    models, adapters, streams, inputs, tests, opts = [], [], [], [], [], []
    initial, preprocessing = {}, {}
    started = time.monotonic()
    t_probes = s_native = s_cam = None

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
            initial[name], preprocessing[name] = trace, prep
            adapters.append(adapter)
            models.append(model)
            streams.append(stream)
            inputs.append(x_cal)
            tests.append(x_test)

        t_probes = DetachedMultiBlockCAMProbes(
            models[0],
            teacher_name,
            num_classes=classes,
            in_channels=in_channels,
            blocks=TEACHER_BLOCKS[teacher_name],
            preserve_spatial=True,
            seed=seed + 520003 + int(protocol['model_seed_offsets'][teacher_name]),
        ).to(device)
        probe_opt = torch.optim.AdamW(t_probes.parameters(), lr=probe_lr, weight_decay=probe_wd)

        s_native, s_cam = build_student_attention(
            models[1], student_name, classes, seed, device, protocol,
            student_mode, cam_head_seed_offset,
        )

        crit = MultiBlockClassTemporalAttentionLoss(
            temperature=temperature,
            block_weighting=block_weighting,
            target_class_only=target_class_only,
        ).to(device)

        for i, ref in enumerate(refs):
            p_ce = ref['parameters']
            params = list(models[i].parameters())
            if i == 1 and s_cam is not None:
                params += list(s_cam.parameters())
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

        total_epochs = 2 if smoke else 100
        generator = torch.Generator().manual_seed(seed + int(protocol['shuffle_seed_offset']))
        labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
        probes, history = [], []

        def forward_teacher(rows: torch.Tensor):
            with streams[0].use(len(rows)):
                _, z_t = adapters[0].forward(models[0], inputs[0][rows].to(device))
            p_logits, t_maps = t_probes.take_detached_maps(len(rows))
            return z_t, p_logits, t_maps

        def forward_student(rows: torch.Tensor):
            with streams[1].use(len(rows)):
                _, z_s = adapters[1].forward(models[1], inputs[1][rows].to(device))
            cam_logits, maps = take_student_attention(s_native, s_cam, len(rows))
            return z_s, cam_logits, maps

        module = dict(student_mode=student_mode, temperature=temperature, student_weight=student_weight,
                      probe_lr=probe_lr, probe_wd=probe_wd, warmup_epochs=warmup_epochs,
                      ramp_epochs=ramp_epochs, block_weighting=block_weighting,
                      target_class_only=target_class_only, shuffle_target=shuffle_target,
                      uniform_target=uniform_target, cam_weight=cam_weight,
                      cam_head_seed_offset=cam_head_seed_offset)
        identity = dict(parameters={name: ref['parameters'] for name, ref in zip(names, refs)},
                        initial=initial, preprocessing=preprocessing, protocol=protocol, module=module,
                        source_manifest_sha256=source.source_manifest_sha256,
                        train_uid_sha256=f.uid_hash(cal_uids), test_uid_sha256=f.uid_hash(test_uids),
                        references=refs, epochs=total_epochs, CPU_threads=1, interop_threads=1,
                        dataloader_workers=0, environment=dict(torch=torch.__version__, cuda=torch.version.cuda),
                        runner_sha256=f.sha(Path(__file__)))
        f.write_json(out_dir / 'resolved_identity.json', identity)

        for epoch in range(total_epochs):
            models[0].train()
            models[1].train()
            t_probes.train()
            if s_cam is not None:
                s_cam.train()
            order = torch.randperm(len(labels), generator=generator)
            totals = np.zeros((2, 3), dtype=np.float64)
            seen = np.zeros(2, dtype=np.float64)
            is_diag = smoke or (epoch + 1) in (1, 10, 50, 100)
            sampled = False
            eff_w = float(student_weight) * _ramp(epoch + 1, warmup_epochs, ramp_epochs)

            def step_teacher_and_probes(rows: torch.Tensor, z_t: torch.Tensor, p_logits: list[torch.Tensor]):
                y = labels[rows].to(device)
                ce_t = F.cross_entropy(z_t, y, label_smoothing=float(refs[0]['parameters']['label_smoothing']))
                ce_t.backward()
                torch.nn.utils.clip_grad_norm_(
                    models[0].parameters(), float(refs[0]['parameters']['clip_grad_norm'])
                )
                opts[0].step()

                probe_opt.zero_grad(set_to_none=True)
                p_loss, p_accs = t_probes.probe_loss(p_logits, y)
                p_loss.backward()
                torch.nn.utils.clip_grad_norm_(t_probes.parameters(), 1.0)
                probe_opt.step()

                totals[0] += np.asarray([float(ce_t.detach()), float(p_loss.detach()), float(ce_t.detach())]) * len(rows)
                seen[0] += len(rows)
                return p_accs

            def step_student(
                rows: torch.Tensor,
                z_s: torch.Tensor,
                cam_logits: torch.Tensor | None,
                s_maps: torch.Tensor,
                t_maps: list[torch.Tensor],
                probe_accs: list[float],
            ):
                nonlocal sampled
                y = labels[rows].to(device)
                ce_s = F.cross_entropy(z_s, y, label_smoothing=float(refs[1]['parameters']['label_smoothing']))
                cam_ce = F.cross_entropy(cam_logits, y) if cam_logits is not None else z_s.new_tensor(0.0)
                if uniform_target:
                    target_maps = [torch.zeros_like(t_maps[0])]
                elif shuffle_target:
                    target_maps = [m.roll(1, dims=0) for m in t_maps]
                else:
                    target_maps = t_maps
                aux, diag = crit(
                    target_maps, s_maps, labels=y, compute_diagnostics=is_diag and not sampled
                )
                weighted_aux = eff_w * aux
                if is_diag and not sampled:
                    probes.append(dict(
                        epoch=epoch + 1,
                        model=student_name,
                        main_ce=float(ce_s.detach()),
                        cam_ce=float(cam_ce.detach()),
                        module_loss=float(aux.detach()),
                        effective_weight=eff_w,
                        teacher_probe_accs=probe_accs,
                        **_gradient_probe(ce_s, weighted_aux, models[1]),
                        **diag,
                    ))
                    sampled = True
                loss = student_objective(ce_s, cam_ce if cam_logits is not None else None,
                                         cam_weight, aux, eff_w)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite MB-CTA student loss')
                loss.backward()
                s_params = [v for group in opts[1].param_groups for v in group['params']]
                norm = torch.nn.utils.clip_grad_norm_(s_params, float(refs[1]['parameters']['clip_grad_norm']))
                if not torch.isfinite(norm):
                    raise FloatingPointError('Nonfinite MB-CTA student gradient')
                opts[1].step()
                totals[1] += np.asarray([float(ce_s.detach()), float(aux.detach()), float(loss.detach())]) * len(rows)
                seen[1] += len(rows)

            for macro in order.split(batches[big_idx]):
                if big_idx == 0:
                    opts[0].zero_grad(set_to_none=True)
                    z_t, p_logits, t_maps_macro = forward_teacher(macro)
                    t_detached = [m.detach().clone() for m in t_maps_macro]
                    p_accs = step_teacher_and_probes(macro, z_t, p_logits)
                    pos = 0
                    for sub in macro.split(batches[1]):
                        opts[1].zero_grad(set_to_none=True)
                        z_s, cam_logits, s_maps = forward_student(sub)
                        t_slice = [m[pos:pos + len(sub)] for m in t_detached]
                        step_student(sub, z_s, cam_logits, s_maps, t_slice, p_accs)
                        pos += len(sub)
                else:
                    opts[1].zero_grad(set_to_none=True)
                    z_s, cam_logits, s_maps = forward_student(macro)
                    collected: list[list[torch.Tensor]] | None = None
                    last_accs: list[float] = []
                    for sub in macro.split(batches[0]):
                        opts[0].zero_grad(set_to_none=True)
                        z_t, p_logits, t_maps_sub = forward_teacher(sub)
                        if collected is None:
                            collected = [[] for _ in t_maps_sub]
                        for bucket, m in zip(collected, t_maps_sub):
                            bucket.append(m.detach().clone())
                        last_accs = step_teacher_and_probes(sub, z_t, p_logits)
                    assert collected is not None
                    t_maps_macro = [torch.cat(bucket, dim=0) for bucket in collected]
                    step_student(macro, z_s, cam_logits, s_maps, t_maps_macro, last_accs)

            factor = 0.5 * (1.0 + np.cos(np.pi * (epoch + 1) / 100.0))
            for i in range(2):
                for group in opts[i].param_groups:
                    group['lr'] = float(refs[i]['parameters']['lr']) * factor
            for group in probe_opt.param_groups:
                group['lr'] = float(probe_lr) * factor
            history.append(dict(epoch=epoch + 1, mean_losses=[(totals[i] / seen[i]).tolist() for i in range(2)]))
            f.write_json(out_dir / 'progress.json', dict(epoch=epoch + 1, epochs=total_epochs, gpu=gpu))
            print(f'{pair} {student_mode} s{subject} seed{seed} epoch={epoch + 1}/{total_epochs}', flush=True)

        eval_y, eval_uid = (split['y_cal'], cal_uids) if smoke else (split['y_test'], test_uids)
        preds = {}
        cam_pred = None
        for i, name in enumerate(names):
            models[i].eval()
            x_eval = inputs[i] if smoke else tests[i]
            parts, cam_parts = [], []
            if i == 1 and s_cam is not None:
                s_cam.eval()
            with torch.no_grad():
                for chunk in x_eval.split(batches[i]):
                    parts.append(adapters[i].forward(models[i], chunk.to(device))[1].argmax(-1).cpu())
                    if i == 1 and s_cam is not None:
                        cam_parts.append(s_cam.take(len(chunk))[0].argmax(-1).cpu())
            preds[name] = torch.cat(parts).numpy()
            if cam_parts:
                cam_pred = torch.cat(cam_parts).numpy()

        metrics = {
            name: dict(
                accuracy=float(np.mean(pred == eval_y) * 100.0),
                balanced_accuracy=float(
                    np.mean([np.mean(pred[eval_y == c] == c) for c in np.unique(eval_y)]) * 100.0
                ),
            )
            for name, pred in preds.items()
        }
        if cam_pred is not None:
            metrics[student_name]['cam_aux_accuracy'] = float(np.mean(cam_pred == eval_y) * 100.0)
        result = dict(
            identity=identity,
            method=f'mb_cta_{student_mode}',
            pair=pair,
            dataset=dataset,
            subject=subject,
            seed=seed,
            smoke=smoke,
            epochs=total_epochs,
            evaluation_scope='calibration' if smoke else 'test',
            module=module,
            models=metrics,
            probes=probes,
            wall_seconds=time.monotonic() - started,
        )
        np.savez_compressed(out_dir / 'predictions.npz', uids=np.asarray(eval_uid, dtype=str), y=eval_y,
                            **preds, **({student_name + '_cam_aux': cam_pred} if cam_pred is not None else {}))
        f.write_json(out_dir / 'evaluation.json', result)
        f.write_json(out_dir / 'training.json', dict(history=history))
        return result
    finally:
        if t_probes is not None:
            t_probes.close()
        if s_native is not None:
            s_native.close()
        if s_cam is not None:
            s_cam.close()


def argument_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pair', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--subject', type=int, required=True)
    parser.add_argument('--seed', type=int, default=666)
    parser.add_argument('--gpu', type=int, default=-1)
    parser.add_argument('--out', '--folder', dest='out', default=None)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--student-mode', choices=STUDENT_MODES, default='native_logit_cam')
    parser.add_argument('--cam-weight', type=float, default=0.5)
    parser.add_argument('--cam-head-seed-offset', type=int, default=520009)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--student-weight', type=float, default=0.5)
    parser.add_argument('--warmup-epochs', type=int, default=5)
    parser.add_argument('--ramp-epochs', type=int, default=5)
    parser.add_argument('--target-class-only', action='store_true')
    parser.add_argument('--shuffle-target', action='store_true')
    parser.add_argument('--uniform-target', action='store_true')
    return parser


def main():
    a = argument_parser().parse_args()
    default_out = RESULTS_ROOT / 'bidir' / 'mb_cta_v1' / (
        'smoke' if a.smoke else a.student_mode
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
        cam_weight=a.cam_weight,
        cam_head_seed_offset=a.cam_head_seed_offset,
        temperature=a.temperature,
        student_weight=a.student_weight,
        warmup_epochs=a.warmup_epochs,
        ramp_epochs=a.ramp_epochs,
        target_class_only=a.target_class_only,
        shuffle_target=a.shuffle_target,
        uniform_target=a.uniform_target,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
