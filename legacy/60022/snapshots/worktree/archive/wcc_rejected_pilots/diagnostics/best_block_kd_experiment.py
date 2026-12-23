"""Best-block vs. last-block / native-main-head Logit KD (Direct KD & Aux-FC Folded KD).

Evaluates whether distilling from each foundation teacher's highest-accuracy shallow
Transformer block (MIRepNet Block 1, CBraMod Block 3, NeuroGPT Block 1) outperforms
terminal native-main-head KD and terminal last-block probe KD on BNCI2014001 across
both lightweight CNN students (IFNet and EEGNet), 9 subjects x 3 seeds (666/667/668).

Strict compliance:
- Single CPU thread across all numerical backends & PyTorch, DataLoader workers=0, nice=10.
- <= 4 concurrent GPU workers, poll >= 10s, >= 8 GiB free VRAM check.
- 0-mismatch parity verified for all 81 teacher CE replays AND s0_seed666 student KD replays
  against retained all45_nocam_vs_kd_v1 predictions.
- External artifacts saved under /data1/llx/BigSmallcollab/ and compact reports under results/.
"""
from __future__ import annotations

import os

THREAD_KEYS = (
    'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
    'OMP_THREAD_LIMIT', 'NUMEXPR_MAX_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS',
)
for _k in THREAD_KEYS:
    os.environ[_k] = '1'

import argparse
import csv
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

import config
from collab.all45_nocam_vs_kd import ensemble_scores, fold, receiver, take
from collab.direct_fc_kd import DirectFCKDLoss, effective_kd_weight, student_objective
from diagnostics import wcc_step2_metrics as m
from diagnostics.teacher_all_blocks_probe import (
    DetachedAllBlocksProbes,
    infer_probe_dims,
    query_available_gpus,
)
from experiments.bidir import all45_nocam_vs_kd_protocol as p
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.storage import REPORTS_ROOT, SHARED_DATA_ROOT, require_external_output, require_report_output

TEACHERS = ('mirepnet', 'cbramod', 'neurogpt')
STUDENTS = ('ifnet', 'eegnet')
SEEDS = (666, 667, 668)
SUBJECTS_001 = tuple(range(9))
T_CRIT_DF8 = 2.306004135204166

# 0-indexed block selections from teacher_all_blocks_probe_v1 on BNCI2014001:
# MIRepNet: Block 1 (idx 0, Flatten 81.15%, GAP 80.93%) vs Last Block 6 (idx 5, Flatten 80.64%)
# CBraMod:  Block 3 (idx 2, Flatten 76.42%)             vs Last Block 12 (idx 11, Flatten 73.89%)
# NeuroGPT: Block 1 (idx 0, Flatten 76.16%)             vs Last Block 6 (idx 5, Flatten 76.05%)
BEST_FLATTEN_IDX = {'mirepnet': 0, 'cbramod': 2, 'neurogpt': 0}
LAST_FLATTEN_IDX = {'mirepnet': 5, 'cbramod': 11, 'neurogpt': 5}

KD_MODULE = {
    'kd_weight': 0.5,
    'warmup_epochs': 10,
    'ramp_epochs': 10,
    'temperature': 4.0,
    'use_entropy_gate': True,
    'aux_ce_weight': 0.0,
    'head_seed_offset': 910007,
    'alpha': 0.5,
}


def external_dir(dataset: str = 'BNCI2014001') -> Path:
    path = SHARED_DATA_ROOT / 'results' / 'diagnostics' / 'best_block_kd_v1' / dataset
    return require_external_output(path)


def retained_all45_predictions(frozen: dict, pair: str, dataset: str, arm: str, subject: int, seed: int) -> dict[str, np.ndarray]:
    """Load verified retained test predictions from all45_nocam_vs_kd_v1 (including audited reuse records)."""
    spec = p.job(pair, dataset, arm, subject, seed)
    rec = p.reuse_record(frozen, spec)
    eval_path = Path(rec['path']) if rec is not None else (p.folder(spec) / 'evaluation.json')
    npz_path = eval_path.with_name('predictions.npz')
    if not npz_path.is_file():
        raise FileNotFoundError(f'Missing retained all45 predictions: {npz_path}')
    student_name = pair.split('_')[1]
    with np.load(npz_path, allow_pickle=False) as z:
        def _pick(candidates: Sequence[str]) -> np.ndarray:
            for key in candidates:
                if key in z.files:
                    return z[key].astype(np.int64)
            raise KeyError(f'None of {candidates} found in {z.files} ({npz_path})')

        out = {
            'uids': z['uids'].astype(str),
            'y': z['y'].astype(np.int64),
            'main': _pick((student_name, 'small')),
        }
        if arm != 'direct_fc_kd_gated':
            out['aux'] = _pick((f'{student_name}_aux', f'{student_name}_aux_fc', f'{student_name}_cam_aux'))
            out['folded'] = _pick((f'{student_name}_folded', f'{student_name}_reparam', f'{student_name}_avg_head'))
    return out


def train_student_with_epoch_targets(
    student_name: str,
    teacher_name: str,
    dataset: str,
    subject: int,
    seed: int,
    split: dict,
    classes: int,
    frozen: dict,
    device: torch.device,
    teacher_epoch_logits: Tensor,  # [100, N_cal, K] on device
    kd_mode: str,  # 'direct' or 'aux_folded'
) -> dict:
    """Replay exact student training against a 100-epoch sequence of detached teacher calibration logits."""
    if kd_mode not in ('direct', 'aux_folded'):
        raise ValueError(f'Unsupported kd_mode: {kd_mode!r}')
    if teacher_epoch_logits.ndim != 3 or teacher_epoch_logits.shape[0] != 100:
        raise ValueError(f'Expected [100, N_cal, K] teacher_epoch_logits, got {tuple(teacher_epoch_logits.shape)}')

    protocol = frozen['protocol']
    pair = f'{teacher_name}_{student_name}'
    student_ref = frozen['references'][p.ref_key(pair, dataset, subject, seed)]['ce'][student_name]
    native_params = student_ref['parameters']

    random.seed(seed)
    np.random.seed(seed)
    s_adapter, s_model, s_stream, _ = build_ce_replay(
        student_name, dataset, split, classes, seed, device, student_ref, protocol
    )
    x_cal, x_test, _ = f.prepare_input(student_name, dataset, split, s_adapter)

    opt_cls = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[native_params['optimizer_type']]
    s_opt = opt_cls(
        s_model.parameters(),
        lr=float(native_params['lr']),
        weight_decay=float(native_params['weight_decay']),
        eps=float(native_params['optimizer_eps']),
        betas=tuple(native_params['optimizer_betas']),
    )

    head = None
    cpu_before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state(device).clone()
    if kd_mode == 'aux_folded':
        head_seed = seed + KD_MODULE['head_seed_offset'] + int(protocol['model_seed_offsets'][student_name])
        head = receiver(s_model, student_name, 'aux', classes, head_seed).to(device)
        s_opt.add_param_group({'params': list(head.parameters())})
    if not (torch.equal(cpu_before, torch.get_rng_state()) and torch.equal(cuda_before, torch.cuda.get_rng_state(device))):
        raise RuntimeError('Student auxiliary head initialization mutated RNG state')

    crit = DirectFCKDLoss(KD_MODULE['temperature'], KD_MODULE['use_entropy_gate'])
    batch_size = int(native_params['batch_size'])
    labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
    generator = torch.Generator().manual_seed(seed + int(protocol['shuffle_seed_offset']))

    try:
        for epoch in range(100):
            s_model.train()
            if head is not None:
                head.train()
            order = torch.randperm(len(labels), generator=generator)
            effective = effective_kd_weight(
                epoch + 1,
                kd_weight=KD_MODULE['kd_weight'],
                warmup_epochs=KD_MODULE['warmup_epochs'],
                ramp_epochs=KD_MODULE['ramp_epochs'],
            )
            epoch_targets = teacher_epoch_logits[epoch]
            for rows in order.split(batch_size):
                s_opt.zero_grad(set_to_none=True)
                with s_stream.use(len(rows)):
                    z = s_adapter.forward(s_model, x_cal[rows].to(device))[1]
                y = labels[rows].to(device)
                main_ce = F.cross_entropy(z, y, label_smoothing=float(native_params['label_smoothing']))
                aux_z = z if head is None else take(head, len(rows))[0]
                kd_loss, _ = crit(aux_z, epoch_targets[rows])
                loss = student_objective(main_ce, kd_loss, effective)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite student KD loss')
                loss.backward()
                all_params = [v for g in s_opt.param_groups for v in g['params']]
                norm = torch.nn.utils.clip_grad_norm_(all_params, float(native_params['clip_grad_norm']))
                if not torch.isfinite(norm):
                    raise FloatingPointError('Nonfinite student gradient norm')
                s_opt.step()

            factor = 0.5 * (1.0 + float(np.cos(np.pi * (epoch + 1) / 100.0)))
            for group in s_opt.param_groups:
                group['lr'] = float(native_params['lr']) * factor

        s_model.eval()
        main_preds: list[torch.Tensor] = []
        aux_preds: list[torch.Tensor] = []
        folded_preds: list[torch.Tensor] = []
        native_folded = None
        if head is not None:
            head.eval()
            native_folded = fold(s_model, head, student_name, 'aux', KD_MODULE['alpha'])

        with torch.no_grad():
            for chunk in x_test.split(batch_size):
                chunk_dev = chunk.to(device)
                z = s_adapter.forward(s_model, chunk_dev)[1]
                main_preds.append(z.argmax(dim=-1).cpu())
                if head is not None:
                    aux_z, _ = take(head, len(chunk))
                    avg_z = ensemble_scores(z, aux_z, student_name, KD_MODULE['alpha'])
                    folded_z = native_folded(chunk_dev)
                    diff = float((folded_z - avg_z).abs().max())
                    differing = int((folded_z.argmax(dim=-1) != avg_z.argmax(dim=-1)).sum())
                    if diff >= 1e-4 or differing != 0:
                        raise RuntimeError(f'Aux-FC folding parity failed: diff={diff}, differing={differing}')
                    aux_preds.append(aux_z.argmax(dim=-1).cpu())
                    folded_preds.append(folded_z.argmax(dim=-1).cpu())

        y_test = np.asarray(split['y_test'], dtype=np.int64)
        pred_main = torch.cat(main_preds).numpy().astype(np.int64)
        out = {
            'main_pred': pred_main,
            'main_metrics': p.metrics(y_test, pred_main),
        }
        if head is not None:
            pred_aux = torch.cat(aux_preds).numpy().astype(np.int64)
            pred_folded = torch.cat(folded_preds).numpy().astype(np.int64)
            out.update({
                'aux_pred': pred_aux,
                'folded_pred': pred_folded,
                'aux_metrics': p.metrics(y_test, pred_aux),
                'folded_metrics': p.metrics(y_test, pred_folded),
                'main_aux_agree_pct': float(np.mean(pred_main == pred_aux) * 100.0),
            })
        return out
    finally:
        if head is not None:
            head.close()


def run_teacher_unit(
    teacher_name: str,
    dataset: str,
    subject: int,
    seed: int,
    gpu: int,
    probe_lr: float = 1e-3,
    probe_wd: float = 1e-2,
    probe_clip: float = 1.0,
    overwrite: bool = False,
) -> Path:
    """Replay teacher + all-block probes once, then evaluate Direct & Aux-FC KD for IFNet and EEGNet."""
    out_root = external_dir(dataset)
    out_root.mkdir(parents=True, exist_ok=True)
    stem = f'{teacher_name}_s{subject}_seed{seed}'
    json_path = out_root / f'{stem}.json'
    npz_path = out_root / f'{stem}_preds.npz'
    if not overwrite and json_path.is_file() and npz_path.is_file():
        return json_path

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device(f'cuda:{gpu}')
    torch.cuda.set_device(device)

    frozen = p.read(p.ROOT / 'frozen.json')
    protocol = frozen['protocol']
    classes = int(config.load_dataset_config(dataset)['num_classes'])
    _, split, cal_uids, test_uids = f.data_for(dataset, subject, seed, protocol)

    teacher_ref = frozen['references'][p.ref_key(f'{teacher_name}_ifnet', dataset, subject, seed)]['ce'][teacher_name]
    random.seed(seed)
    np.random.seed(seed)
    t_adapter, t_model, t_stream, _ = build_ce_replay(
        teacher_name, dataset, split, classes, seed, device, teacher_ref, protocol
    )
    t_cal, t_test, _ = f.prepare_input(teacher_name, dataset, split, t_adapter)
    gap_dim, flat_dim = infer_probe_dims(teacher_name, t_cal)

    probes = DetachedAllBlocksProbes(
        teacher=t_model,
        architecture=teacher_name,
        num_classes=classes,
        gap_dim=gap_dim,
        flat_dim=flat_dim,
        base_seed=seed,
    ).to(device)

    t0 = time.monotonic()
    best_idx = BEST_FLATTEN_IDX[teacher_name]
    last_idx = LAST_FLATTEN_IDX[teacher_name]
    n_cal = len(split['y_cal'])

    epoch_main = torch.empty((100, n_cal, classes), dtype=torch.float32, device=device)
    epoch_best_flat = torch.empty((100, n_cal, classes), dtype=torch.float32, device=device)
    epoch_last_flat = torch.empty((100, n_cal, classes), dtype=torch.float32, device=device)
    epoch_best_gap = (
        torch.empty((100, n_cal, classes), dtype=torch.float32, device=device)
        if teacher_name == 'mirepnet' else None
    )

    try:
        native = teacher_ref['parameters']
        opt_cls = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[native['optimizer_type']]
        t_opt = opt_cls(
            t_model.parameters(),
            lr=float(native['lr']),
            weight_decay=float(native['weight_decay']),
            eps=float(native['optimizer_eps']),
            betas=tuple(native['optimizer_betas']),
        )
        probe_opt = torch.optim.AdamW(probes.parameters(), lr=float(probe_lr), weight_decay=float(probe_wd))

        t_batch = int(native['batch_size'])
        labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
        generator = torch.Generator().manual_seed(seed + int(protocol['shuffle_seed_offset']))

        for epoch in range(100):
            t_model.train()
            probes.train()
            order = torch.randperm(n_cal, generator=generator)
            for rows in order.split(t_batch):
                t_opt.zero_grad(set_to_none=True)
                with t_stream.use(len(rows)):
                    z = t_adapter.forward(t_model, t_cal[rows].to(device))[1]
                y = labels[rows].to(device)
                gap_outs, flat_outs = probes.take_logits(len(rows))

                epoch_main[epoch, rows] = z.detach()
                epoch_best_flat[epoch, rows] = flat_outs[best_idx].detach()
                epoch_last_flat[epoch, rows] = flat_outs[last_idx].detach()
                if epoch_best_gap is not None:
                    epoch_best_gap[epoch, rows] = gap_outs[best_idx].detach()

                ce = F.cross_entropy(z, y, label_smoothing=float(native['label_smoothing']))
                ce.backward()
                torch.nn.utils.clip_grad_norm_(t_model.parameters(), float(native['clip_grad_norm']))
                t_opt.step()

                probe_opt.zero_grad(set_to_none=True)
                p_loss = sum(F.cross_entropy(gl, y) for gl in gap_outs) + sum(
                    F.cross_entropy(fl, y) for fl in flat_outs
                )
                p_loss.backward()
                probes.clip_each_head_grad_norm_(float(probe_clip))
                probe_opt.step()

            factor = 0.5 * (1.0 + float(np.cos(np.pi * (epoch + 1) / 100.0)))
            for group in t_opt.param_groups:
                group['lr'] = float(native['lr']) * factor
            for group in probe_opt.param_groups:
                group['lr'] = float(probe_lr) * factor

        # Verify 0-mismatch teacher CE parity
        t_model.eval()
        probes.eval()
        t_main_preds, t_best_flat_preds, t_last_flat_preds, t_best_gap_preds = [], [], [], []
        with torch.no_grad():
            for chunk in t_test.split(t_batch):
                zm = t_adapter.forward(t_model, chunk.to(device))[1]
                g_list, f_list = probes.take_logits(len(chunk))
                t_main_preds.append(zm.argmax(dim=-1).cpu())
                t_best_flat_preds.append(f_list[best_idx].argmax(dim=-1).cpu())
                t_last_flat_preds.append(f_list[last_idx].argmax(dim=-1).cpu())
                if epoch_best_gap is not None:
                    t_best_gap_preds.append(g_list[best_idx].argmax(dim=-1).cpu())

        y_test = np.asarray(split['y_test'], dtype=np.int64)
        pred_t_main = torch.cat(t_main_preds).numpy().astype(np.int64)
        u_ref, y_ref, pred_ref = p.prediction(teacher_ref['path'], teacher_name)
        m.verify_predictions(test_uids, y_test, pred_t_main, u_ref, y_ref, pred_ref)
    finally:
        probes.close()

    del t_model, t_adapter, t_cal, t_test
    torch.cuda.empty_cache()

    # On s0_seed666, assert 0-mismatch reproduction of retained all45 native-main Direct KD & Aux-FC Folded KD
    parity_checks = {}
    if subject == 0 and seed == 666:
        for s_name in STUDENTS:
            pair = f'{teacher_name}_{s_name}'
            rep_dir = train_student_with_epoch_targets(
                s_name, teacher_name, dataset, subject, seed, split, classes, frozen, device, epoch_main, 'direct'
            )
            ret_dir = retained_all45_predictions(frozen, pair, dataset, 'direct_fc_kd_gated', subject, seed)
            m.verify_predictions(test_uids, y_test, rep_dir['main_pred'], ret_dir['uids'], ret_dir['y'], ret_dir['main'])

            rep_aux = train_student_with_epoch_targets(
                s_name, teacher_name, dataset, subject, seed, split, classes, frozen, device, epoch_main, 'aux_folded'
            )
            ret_aux = retained_all45_predictions(frozen, pair, dataset, 'aux_fc_kd_folded', subject, seed)
            m.verify_predictions(test_uids, y_test, rep_aux['main_pred'], ret_aux['uids'], ret_aux['y'], ret_aux['main'])
            m.verify_predictions(test_uids, y_test, rep_aux['folded_pred'], ret_aux['uids'], ret_aux['y'], ret_aux['folded'])
            parity_checks[pair] = '0_mismatch_direct_and_aux_folded_verified'

    # Train students with best_block_flatten, last_block_flatten (and best_block_gap for mirepnet)
    sources: list[tuple[str, Tensor]] = [
        ('best_block_flatten', epoch_best_flat),
        ('last_block_flatten', epoch_last_flat),
    ]
    if epoch_best_gap is not None:
        sources.append(('best_block_gap', epoch_best_gap))

    saved_arrays: dict[str, np.ndarray] = {
        'uids': np.asarray(test_uids, dtype=str),
        'y_test': y_test,
        'teacher_main_pred': pred_t_main,
        'teacher_best_flatten_pred': torch.cat(t_best_flat_preds).numpy().astype(np.int64),
        'teacher_last_flatten_pred': torch.cat(t_last_flat_preds).numpy().astype(np.int64),
    }
    if epoch_best_gap is not None:
        saved_arrays['teacher_best_gap_pred'] = torch.cat(t_best_gap_preds).numpy().astype(np.int64)

    students_out: dict[str, dict] = {}
    for s_name in STUDENTS:
        pair = f'{teacher_name}_{s_name}'
        s_ce_ref = frozen['references'][p.ref_key(pair, dataset, subject, seed)]['ce'][s_name]
        u_sce, y_sce, pred_sce = p.prediction(s_ce_ref['path'], s_name)
        if not np.array_equal(u_sce, np.asarray(test_uids, dtype=str)) or not np.array_equal(y_sce, y_test):
            raise ValueError('Student CE test split mismatch')

        ret_direct = retained_all45_predictions(frozen, pair, dataset, 'direct_fc_kd_gated', subject, seed)
        ret_aux = retained_all45_predictions(frozen, pair, dataset, 'aux_fc_kd_folded', subject, seed)
        ret_wcc = retained_all45_predictions(frozen, pair, dataset, 'wcc_no_cam_folded', subject, seed)

        s_entry: dict[str, dict] = {
            'student_ce': p.metrics(y_test, pred_sce),
            'native_main_direct_kd': p.metrics(y_test, ret_direct['main']),
            'native_main_aux_fc_folded': {
                **p.metrics(y_test, ret_aux['folded']),
                'main': p.metrics(y_test, ret_aux['main']),
                'aux': p.metrics(y_test, ret_aux['aux']),
            },
            'terminal_wcc_nocam_folded': p.metrics(y_test, ret_wcc['folded']),
        }
        saved_arrays[f'{s_name}__student_ce'] = pred_sce.astype(np.int64)
        saved_arrays[f'{s_name}__native_main_direct_kd'] = ret_direct['main']
        saved_arrays[f'{s_name}__native_main_aux_fc_folded'] = ret_aux['folded']

        for src_name, src_logits in sources:
            res_dir = train_student_with_epoch_targets(
                s_name, teacher_name, dataset, subject, seed, split, classes, frozen, device, src_logits, 'direct'
            )
            s_entry[f'{src_name}__direct_kd'] = res_dir['main_metrics']
            saved_arrays[f'{s_name}__{src_name}__direct_kd'] = res_dir['main_pred']

            res_aux = train_student_with_epoch_targets(
                s_name, teacher_name, dataset, subject, seed, split, classes, frozen, device, src_logits, 'aux_folded'
            )
            s_entry[f'{src_name}__aux_fc_folded'] = {
                **res_aux['folded_metrics'],
                'main': res_aux['main_metrics'],
                'aux': res_aux['aux_metrics'],
                'main_aux_agree_pct': res_aux['main_aux_agree_pct'],
            }
            saved_arrays[f'{s_name}__{src_name}__aux_fc_folded'] = res_aux['folded_pred']
            saved_arrays[f'{s_name}__{src_name}__aux_fc_main'] = res_aux['main_pred']
            saved_arrays[f'{s_name}__{src_name}__aux_fc_aux'] = res_aux['aux_pred']

        students_out[s_name] = s_entry

    wall_sec = float(time.monotonic() - t0)
    tmp_npz = out_root / f'{stem}_preds.tmp.npz'
    np.savez_compressed(tmp_npz, **saved_arrays)
    tmp_npz.replace(npz_path)

    payload = {
        'teacher': teacher_name,
        'dataset': dataset,
        'subject': int(subject),
        'seed': int(seed),
        'best_flatten_block_number': best_idx + 1,
        'last_flatten_block_number': last_idx + 1,
        'teacher_metrics': {
            'native_main': p.metrics(y_test, saved_arrays['teacher_main_pred']),
            'best_block_flatten': p.metrics(y_test, saved_arrays['teacher_best_flatten_pred']),
            'last_block_flatten': p.metrics(y_test, saved_arrays['teacher_last_flatten_pred']),
            **(
                {'best_block_gap': p.metrics(y_test, saved_arrays['teacher_best_gap_pred'])}
                if 'teacher_best_gap_pred' in saved_arrays else {}
            ),
        },
        'parity_checks': {'teacher_ce_mismatch': 0, **parity_checks},
        'students': students_out,
        'wall_seconds': wall_sec,
    }
    tmp_json = out_root / f'{stem}.tmp.json'
    tmp_json.write_text(json.dumps(payload, indent=2) + '\n')
    tmp_json.replace(json_path)
    print(
        f'[DONE] {stem} gpu={gpu} ({wall_sec:.1f}s) '
        f'ifnet_best_dir={students_out["ifnet"]["best_block_flatten__direct_kd"]["accuracy"]:.2f}% '
        f'ifnet_best_aux={students_out["ifnet"]["best_block_flatten__aux_fc_folded"]["accuracy"]:.2f}%',
        flush=True,
    )
    return json_path


def paired_subject_ci(
    records: dict[tuple[str, int, int], dict],
    teacher: str,
    student: str,
    arm_a: str,
    arm_b: str,
    subjects: Sequence[int],
    seeds: Sequence[int],
) -> dict:
    """Subject-paired delta (A - B): average 3 seeds within each subject first, then df=8 95% t-CI."""
    subj_deltas = []
    for s in subjects:
        vals_a = [float(records[(teacher, int(s), int(sd))]['students'][student][arm_a]['accuracy']) for sd in seeds]
        vals_b = [float(records[(teacher, int(s), int(sd))]['students'][student][arm_b]['accuracy']) for sd in seeds]
        subj_deltas.append(float(np.mean(vals_a) - np.mean(vals_b)))
    arr = np.asarray(subj_deltas, dtype=np.float64)
    mean_d = float(np.mean(arr))
    sd_d = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    se_d = sd_d / math.sqrt(len(arr)) if len(arr) > 1 else 0.0
    crit = T_CRIT_DF8 if len(arr) == 9 else 2.0
    pos = int(np.sum(arr > 1e-12))
    neg = int(np.sum(arr < -1e-12))
    zero = len(arr) - pos - neg
    return {
        'mean_delta_pp': mean_d,
        'ci95_low_pp': mean_d - crit * se_d,
        'ci95_high_pp': mean_d + crit * se_d,
        'pos_zero_neg': f'{pos}/{zero}/{neg}',
        'subject_deltas_pp': [round(float(x), 4) for x in arr],
    }


def aggregate_and_export(dataset: str, subjects: Sequence[int], seeds: Sequence[int], out_name: str) -> Path:
    ext_root = external_dir(dataset)
    rep_dir = REPORTS_ROOT / out_name
    rep_dir.mkdir(parents=True, exist_ok=True)

    records: dict[tuple[str, int, int], dict] = {}
    for t_name in TEACHERS:
        for s in subjects:
            for sd in seeds:
                jf = ext_root / f'{t_name}_s{s}_seed{sd}.json'
                if not jf.is_file():
                    raise FileNotFoundError(f'Missing completed unit: {jf}')
                records[(t_name, int(s), int(sd))] = json.loads(jf.read_text())

    def mean_acc(t_name: str, getter) -> tuple[float, dict[int, float]]:
        s_means = {}
        for sd in seeds:
            s_means[int(sd)] = float(np.mean([float(getter(records[(t_name, int(s), int(sd))])) for s in subjects]))
        return float(np.mean(list(s_means.values()))), s_means

    summary_rows: list[dict] = []
    contrast_rows: list[dict] = []
    summary_json_pairs: dict[str, dict] = {}

    lines = [
        '# Best-Accuracy Shallow Block KD vs. Last-Block & Native Main-Head KD',
        '',
        f'- **Dataset**: `{dataset}` (`30%` calibration / `70%` test, `9` subjects × `3` seeds `666/667/668`, `100` epochs)',
        '- **KD Recipe**: Exact `all45_nocam_vs_kd` protocol (`T=4.0`, `kd_weight=0.5`, warmup `10` ep, ramp `10` ep, entropy gate `True`, Aux-FC `alpha=0.5`).',
        '- **Parity Verification**: `0` mismatches across all 81 teacher CE replays AND all `s0_seed666` retained `all45` Direct-KD & Aux-FC-Folded replays.',
        '- **Selected Best Blocks (`Flatten+Linear` probe)**:',
        '  - `MIRepNet`: **Block 1** (`81.15%`, plus **Block 1 GAP** `80.93%`) vs. **Block 6 (Last)** (`80.64%`) & **Native Main** (`80.12%`)',
        '  - `CBraMod`: **Block 3** (`76.42%`) vs. **Block 12 (Last)** (`73.89%`) & **Native Main** (`75.14%`)',
        '  - `NeuroGPT`: **Block 1** (`76.16%`) vs. **Block 6 (Last)** (`76.05%`) & **Native Main** (`75.91%`)',
        '',
        '## 1. Main Accuracy Summary Table (%, 9 Subjects × 3 Seeds Equal Mean)',
        '',
        '| Pair (Teacher → Student) | Teacher Main / Best-Blk / Last-Blk | Student CE | Direct KD: Main / Last-Blk / **Best-Blk** | Aux-FC Folded: Main / Last-Blk / **Best-Blk** | Best Direct − Main Direct [95% CI] | Best Aux − Main Aux [95% CI] |',
        '|---|---:|---:|---:|---:|---|---|',
    ]

    for t_name in TEACHERS:
        b_num = BEST_FLATTEN_IDX[t_name] + 1
        l_num = LAST_FLATTEN_IDX[t_name] + 1
        t_main, _ = mean_acc(t_name, lambda r: r['teacher_metrics']['native_main']['accuracy'])
        t_best, _ = mean_acc(t_name, lambda r: r['teacher_metrics']['best_block_flatten']['accuracy'])
        t_last, _ = mean_acc(t_name, lambda r: r['teacher_metrics']['last_block_flatten']['accuracy'])

        for s_name in STUDENTS:
            pair = f'{t_name}_{s_name}'
            arms_order = [
                'student_ce',
                'native_main_direct_kd',
                'last_block_flatten__direct_kd',
                'best_block_flatten__direct_kd',
                'native_main_aux_fc_folded',
                'last_block_flatten__aux_fc_folded',
                'best_block_flatten__aux_fc_folded',
                'terminal_wcc_nocam_folded',
            ]
            if t_name == 'mirepnet':
                arms_order.extend(['best_block_gap__direct_kd', 'best_block_gap__aux_fc_folded'])

            arm_scores: dict[str, float] = {}
            arm_seeds: dict[str, dict[int, float]] = {}
            for arm in arms_order:
                acc, sm = mean_acc(t_name, lambda r, sn=s_name, a=arm: r['students'][sn][a]['accuracy'])
                bacc, _ = mean_acc(t_name, lambda r, sn=s_name, a=arm: r['students'][sn][a]['balanced_accuracy'])
                arm_scores[arm] = acc
                arm_seeds[arm] = sm
                summary_rows.append({
                    'pair': pair,
                    'teacher': t_name,
                    'student': s_name,
                    'best_block': b_num,
                    'last_block': l_num,
                    'arm': arm,
                    'accuracy': round(acc, 4),
                    'balanced_accuracy': round(bacc, 4),
                    'seed666_acc': round(sm[666], 4),
                    'seed667_acc': round(sm[667], 4),
                    'seed668_acc': round(sm[668], 4),
                })

            contrasts_spec = [
                ('best_direct_vs_student_ce', 'best_block_flatten__direct_kd', 'student_ce'),
                ('best_direct_vs_main_direct', 'best_block_flatten__direct_kd', 'native_main_direct_kd'),
                ('best_direct_vs_last_direct', 'best_block_flatten__direct_kd', 'last_block_flatten__direct_kd'),
                ('best_aux_vs_student_ce', 'best_block_flatten__aux_fc_folded', 'student_ce'),
                ('best_aux_vs_main_aux', 'best_block_flatten__aux_fc_folded', 'native_main_aux_fc_folded'),
                ('best_aux_vs_last_aux', 'best_block_flatten__aux_fc_folded', 'last_block_flatten__aux_fc_folded'),
            ]
            if t_name == 'mirepnet':
                contrasts_spec.extend([
                    ('best_gap_direct_vs_main_direct', 'best_block_gap__direct_kd', 'native_main_direct_kd'),
                    ('best_gap_aux_vs_main_aux', 'best_block_gap__aux_fc_folded', 'native_main_aux_fc_folded'),
                ])

            pair_contrasts = {}
            for cname, ca, cb in contrasts_spec:
                ci = paired_subject_ci(records, t_name, s_name, ca, cb, subjects, seeds)
                pair_contrasts[cname] = ci
                contrast_rows.append({
                    'pair': pair,
                    'contrast': cname,
                    'arm_a': ca,
                    'arm_b': cb,
                    'mean_delta_pp': round(ci['mean_delta_pp'], 4),
                    'ci95_low_pp': round(ci['ci95_low_pp'], 4),
                    'ci95_high_pp': round(ci['ci95_high_pp'], 4),
                    'pos_zero_neg': ci['pos_zero_neg'],
                })

            c_dir = pair_contrasts['best_direct_vs_main_direct']
            c_aux = pair_contrasts['best_aux_vs_main_aux']
            lines.append(
                f'| `{t_name} → {s_name}` (B{b_num} vs B{l_num}) | '
                f'{t_main:.2f} / **{t_best:.2f}** / {t_last:.2f} | '
                f'{arm_scores["student_ce"]:.2f} | '
                f'{arm_scores["native_main_direct_kd"]:.2f} / {arm_scores["last_block_flatten__direct_kd"]:.2f} / **{arm_scores["best_block_flatten__direct_kd"]:.2f}** | '
                f'{arm_scores["native_main_aux_fc_folded"]:.2f} / {arm_scores["last_block_flatten__aux_fc_folded"]:.2f} / **{arm_scores["best_block_flatten__aux_fc_folded"]:.2f}** | '
                f'{c_dir["mean_delta_pp"]:+.2f} [{c_dir["ci95_low_pp"]:+.2f}, {c_dir["ci95_high_pp"]:+.2f}] ({c_dir["pos_zero_neg"]}) | '
                f'{c_aux["mean_delta_pp"]:+.2f} [{c_aux["ci95_low_pp"]:+.2f}, {c_aux["ci95_high_pp"]:+.2f}] ({c_aux["pos_zero_neg"]}) |'
            )

            summary_json_pairs[pair] = {
                'best_block': b_num,
                'last_block': l_num,
                'teacher_accuracy': {'native_main': t_main, 'best_block_flatten': t_best, 'last_block_flatten': t_last},
                'student_accuracy': arm_scores,
                'student_seed_means': arm_seeds,
                'contrasts': pair_contrasts,
            }

    lines += [
        '',
        '## 2. Pure Depth Contrasts (Best Shallow Block Probe vs. Last Block Probe, Identical Flatten+Linear Architecture)',
        '',
        '| Pair | Direct KD: Best − Last [95% CI] (W/T/L) | Aux-FC Folded: Best − Last [95% CI] (W/T/L) | Best Direct − Student CE [95% CI] | Best Aux − Student CE [95% CI] |',
        '|---|---|---|---|---|',
    ]
    for t_name in TEACHERS:
        for s_name in STUDENTS:
            pair = f'{t_name}_{s_name}'
            pc = summary_json_pairs[pair]['contrasts']
            d_bl = pc['best_direct_vs_last_direct']
            a_bl = pc['best_aux_vs_last_aux']
            d_ce = pc['best_direct_vs_student_ce']
            a_ce = pc['best_aux_vs_student_ce']
            lines.append(
                f'| `{pair}` | '
                f'{d_bl["mean_delta_pp"]:+.2f} [{d_bl["ci95_low_pp"]:+.2f}, {d_bl["ci95_high_pp"]:+.2f}] ({d_bl["pos_zero_neg"]}) | '
                f'{a_bl["mean_delta_pp"]:+.2f} [{a_bl["ci95_low_pp"]:+.2f}, {a_bl["ci95_high_pp"]:+.2f}] ({a_bl["pos_zero_neg"]}) | '
                f'{d_ce["mean_delta_pp"]:+.2f} [{d_ce["ci95_low_pp"]:+.2f}, {d_ce["ci95_high_pp"]:+.2f}] ({d_ce["pos_zero_neg"]}) | '
                f'{a_ce["mean_delta_pp"]:+.2f} [{a_ce["ci95_low_pp"]:+.2f}, {a_ce["ci95_high_pp"]:+.2f}] ({a_ce["pos_zero_neg"]}) |'
            )

    lines += [
        '',
        '## 3. MIRepNet Block 1 Bonus Check: Gentle GAP Probe (80.93%, Margin +6.2) vs. Sharp Flatten Probe (81.15%, Margin +19.3)',
        '',
    ]
    for s_name in STUDENTS:
        pair = f'mirepnet_{s_name}'
        sc = summary_json_pairs[pair]['student_accuracy']
        pc = summary_json_pairs[pair]['contrasts']
        lines.append(
            f'- **`{pair}`**: Block 1 GAP Direct KD = **{sc["best_block_gap__direct_kd"]:.2f}%** '
            f'(vs Main Direct {sc["native_main_direct_kd"]:.2f}%, Δ={pc["best_gap_direct_vs_main_direct"]["mean_delta_pp"]:+.2f} '
            f'[{pc["best_gap_direct_vs_main_direct"]["ci95_low_pp"]:+.2f}, {pc["best_gap_direct_vs_main_direct"]["ci95_high_pp"]:+.2f}]), '
            f'Block 1 GAP Aux-FC Folded = **{sc["best_block_gap__aux_fc_folded"]:.2f}%** '
            f'(vs Main Aux {sc["native_main_aux_fc_folded"]:.2f}%, Δ={pc["best_gap_aux_vs_main_aux"]["mean_delta_pp"]:+.2f} '
            f'[{pc["best_gap_aux_vs_main_aux"]["ci95_low_pp"]:+.2f}, {pc["best_gap_aux_vs_main_aux"]["ci95_high_pp"]:+.2f}])'
        )

    def write_csv(path: Path, rows: list[dict]) -> None:
        if not rows:
            return
        with require_report_output(path).open('w', newline='') as fp:
            w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(rep_dir / 'summary_scores.csv', summary_rows)
    write_csv(rep_dir / 'paired_contrasts.csv', contrast_rows)
    require_report_output(rep_dir / 'report.md').write_text('\n'.join(lines) + '\n')
    require_report_output(rep_dir / 'summary.json').write_text(
        json.dumps(
            {
                'dataset': dataset,
                'subjects': list(subjects),
                'seeds': list(seeds),
                'kd_module': KD_MODULE,
                'pairs': summary_json_pairs,
            },
            indent=2,
        )
        + '\n'
    )
    print(f'[REPORT] Exported best-block KD summary to {rep_dir}', flush=True)
    return rep_dir


def run_queue(
    dataset: str,
    subjects: Sequence[int],
    seeds: Sequence[int],
    workers: int,
    poll_seconds: float,
    out_name: str,
    overwrite: bool = False,
) -> None:
    if workers < 1 or workers > 4:
        raise ValueError(f'workers must be in 1..4, got {workers}')
    if poll_seconds < 10.0:
        raise ValueError(f'poll_seconds must be >= 10s, got {poll_seconds}')

    ext_root = external_dir(dataset)
    ext_root.mkdir(parents=True, exist_ok=True)
    log_dir = ext_root / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)

    pending: list[tuple[str, int, int]] = []
    for sd in seeds:
        for s in subjects:
            for t_name in TEACHERS:
                stem = f'{t_name}_s{s}_seed{sd}'
                if not overwrite and (ext_root / f'{stem}.json').is_file() and (ext_root / f'{stem}_preds.npz').is_file():
                    continue
                pending.append((t_name, int(s), int(sd)))

    print(f'[QUEUE] Best-Block KD pending units: {len(pending)} (workers={workers}, poll={poll_seconds}s)', flush=True)
    running: list[dict] = []
    failures: list[str] = []
    repo_root = str(Path(__file__).resolve().parents[1])

    while pending or running:
        still_running = []
        for item in running:
            ret = item['proc'].poll()
            if ret is None:
                still_running.append(item)
            else:
                item['log_fp'].close()
                tag = f"{item['teacher']}_s{item['subject']}_seed{item['seed']}"
                if ret != 0:
                    failures.append(f'{tag} exited with {ret} (log: {item["log_path"]})')
                    print(f'[FAIL] {tag} exit={ret}', flush=True)
                else:
                    print(f'[COMPLETE] {tag} (pending={len(pending)}, active={len(still_running)})', flush=True)
        running = still_running

        if pending and len(running) < workers:
            avail_gpus = query_available_gpus(min_free_mib=8192, max_util=75)
            in_use = [r['gpu'] for r in running]
            ordered_gpus = [g for g in avail_gpus if g not in in_use] + [g for g in avail_gpus if g in in_use]
            while pending and len(running) < workers and ordered_gpus:
                gpu = ordered_gpus.pop(0)
                t_name, s, sd = pending.pop(0)
                stem = f'{t_name}_s{s}_seed{sd}'
                log_path = log_dir / f'{stem}.log'
                log_fp = log_path.open('w')
                cmd = [
                    'nice', '-n', '10',
                    sys.executable, '-u', '-B', '-m', 'diagnostics.best_block_kd_experiment',
                    '--mode', 'worker',
                    '--teacher', t_name,
                    '--dataset', dataset,
                    '--subject', str(s),
                    '--seed', str(sd),
                    '--gpu', str(gpu),
                ]
                if overwrite:
                    cmd.append('--overwrite')
                env = dict(os.environ)
                for k in THREAD_KEYS:
                    env[k] = '1'
                env['PYTHONPATH'] = repo_root
                proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT, env=env, cwd=repo_root)
                running.append({
                    'proc': proc, 'gpu': gpu, 'teacher': t_name, 'subject': s, 'seed': sd,
                    'log_fp': log_fp, 'log_path': log_path,
                })
                print(f'[LAUNCH] {stem} on cuda:{gpu} (pid={proc.pid})', flush=True)

        if pending or running:
            time.sleep(poll_seconds)

    if failures:
        raise RuntimeError('Some Best-Block KD worker jobs failed:\n' + '\n'.join(failures))

    aggregate_and_export(dataset, subjects, seeds, out_name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=('queue', 'worker', 'report'), default='queue')
    ap.add_argument('--dataset', default='BNCI2014001')
    ap.add_argument('--teacher', choices=TEACHERS, default='mirepnet')
    ap.add_argument('--subject', type=int, default=0)
    ap.add_argument('--seed', type=int, default=666)
    ap.add_argument('--subjects', type=int, nargs='+', default=list(SUBJECTS_001))
    ap.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    ap.add_argument('--gpu', type=int, default=1)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--poll-seconds', type=float, default=10.0)
    ap.add_argument('--out-name', default='best_block_kd_100_v1')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    if args.mode == 'worker':
        run_teacher_unit(
            teacher_name=args.teacher,
            dataset=args.dataset,
            subject=args.subject,
            seed=args.seed,
            gpu=args.gpu,
            overwrite=args.overwrite,
        )
    elif args.mode == 'report':
        aggregate_and_export(args.dataset, args.subjects, args.seeds, args.out_name)
    else:
        run_queue(
            dataset=args.dataset,
            subjects=args.subjects,
            seeds=args.seeds,
            workers=args.workers,
            poll_seconds=args.poll_seconds,
            out_name=args.out_name,
            overwrite=args.overwrite,
        )


if __name__ == '__main__':
    main()
