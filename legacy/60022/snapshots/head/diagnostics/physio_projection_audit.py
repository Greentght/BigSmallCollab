"""Four-Layer Anti-Cheating EEG Physiological Projection & Causal Verification Audit.

Compares all 3 pretrained large foundation models (MIRepNet, CBraMod, NeuroGPT)
against all 3 lightweight convolutional baselines (IFNet, ADFCNN, EEGNet) on
BNCI2014001 (2-class) and BNCI2014001-4 (4-class), across all 9 subjects x 3 seeds.

Strictly enforces:
- Single CPU thread across all numerical backends and PyTorch (intra-op=1, inter-op=1).
- nice -n 10, max 4 concurrent workers, >=10s poll interval, idle GPUs only.
- Zero MLP anywhere, zero test leakage, 0-mismatch exact CE prediction parity.
- External intermediate artifacts under /data1/llx/BigSmallcollab/ and compact
  reports/CSVs/JSON/PNGs under checkout results/physio_projection_audit_v1/.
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

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy.stats import t as student_t
import torch
from torch import Tensor, nn
from torch.nn import functional as F

import config
from data.channels import AlexMI_chn_names, BNCI2014001_chn_names, BNCI2015001_chn_names
from diagnostics import physio_projection_lib as lib
from diagnostics import wcc_step2_metrics as m
from diagnostics.teacher_all_blocks_probe import (
    extract_gap_and_flat,
    get_block_modules,
)
from experiments.bidir import all45_nocam_vs_kd_protocol as p
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.storage import REPORTS_ROOT, RESULTS_ROOT, require_external_output, require_report_output

TEACHERS = ('mirepnet', 'cbramod', 'neurogpt')
STUDENTS = ('ifnet', 'adfcnn', 'eegnet')
ALL_MODELS = TEACHERS + STUDENTS
SEEDS_DEFAULT = (666, 667, 668)
SUBJECTS_DEFAULT = tuple(range(9))

# Best shallow block & deepest last block (0-indexed) from teacher_all_blocks_probe_v1
TEACHER_BLOCKS = {
    'mirepnet': {'best': (0, 'B1'), 'last': (5, 'B6')},
    'cbramod': {'best': (2, 'B3'), 'last': (11, 'B12')},
    'neurogpt': {'best': (0, 'B1'), 'last': (5, 'B6')},
}

DISAGREE_PAIRS = (
    ('mirepnet', 'ifnet'),
    ('mirepnet', 'eegnet'),
    ('ifnet', 'cbramod'),
    ('ifnet', 'neurogpt'),
)

CAUSAL_PERTURBATIONS = (
    'shared_phase_full',
    'indep_phase_full',
    'shared_phase_mubeta',
    'indep_phase_mubeta',
    'subwindow_shuffle_0.5s',
    'subwindow_shuffle_1.0s',
    'bandstop_delta',
    'bandstop_theta',
    'bandstop_mu',
    'bandstop_low_beta',
    'bandstop_high_beta',
    'bandstop_gamma',
    'roi_occlude_motor6',
    'roi_occlude_nonmotor6',
)

REVERSE_STAGE_NAMES = (
    'StageA_2ndOrder',
    'StageB_PlusTimeDyn',
    'StageC_PlusConn',
    'StageD_PlusNuisance',
)

PROBE_TARGETS = (
    'MuBeta_Motor_Periodic',
    'Riem_2ndOrder_PCs',
    'TimeDyn_EarlyLate_Slope',
    'Conn_Motor_wPLI',
    'Nuisance_Aperiodic_Delta',
    'Null_Permuted',
    'Selectivity',
)

CKA_SPACES = (
    'Phys_Riem_MuBeta',
    'Phys_FBCSP',
    'Phys_Periodic_MuBeta',
    'Phys_TimeDyn_ERD',
    'Phys_Conn_wPLI',
    'Phys_Nuisance',
)


DATASET_CHANNELS = {
    'BNCI2014001': tuple(str(c).upper() for c in BNCI2014001_chn_names),
    'BNCI2014001-4': tuple(str(c).upper() for c in BNCI2014001_chn_names),
    'BNCI2015001': tuple(str(c).upper() for c in BNCI2015001_chn_names),
    'AlexMI': tuple(str(c).upper() for c in AlexMI_chn_names),
}
DATASET_SUBJECTS = {
    'BNCI2014001': tuple(range(9)),
    'BNCI2014001-4': tuple(range(9)),
    'BNCI2015001': tuple(range(12)),
    'AlexMI': tuple(range(8)),
}


def external_dir(dataset: str, out_name: str = 'physio_projection_audit_v1') -> Path:
    return require_external_output(RESULTS_ROOT / 'diagnostics' / out_name / dataset)


def query_idle_gpus(min_free_mib: int = 8192, max_procs_at_high_util: int = 2) -> list[int]:
    """Select GPUs per docs/gpu_dispatch_policy.md: >=8 GiB free VRAM, sorted by util asc then proc count asc.

    Never picks GPUs with < min_free_mib free or saturated GPUs (>=98% util with >= max_procs_at_high_util procs).
    """
    gpu_out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,gpu_bus_id,memory.used,memory.free,utilization.gpu', '--format=csv,noheader,nounits'],
        text=True,
    )
    proc_out = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_bus_id,pid', '--format=csv,noheader'],
        text=True,
    )
    proc_counts: dict[str, int] = {}
    for line in proc_out.strip().splitlines():
        parts = [x.strip() for x in line.split(',')]
        if len(parts) >= 2 and parts[0]:
            proc_counts[parts[0]] = proc_counts.get(parts[0], 0) + 1

    candidates = []
    for line in gpu_out.strip().splitlines():
        parts = [x.strip() for x in line.split(',')]
        if len(parts) < 5:
            continue
        idx = int(parts[0])
        bus = parts[1]
        used = int(parts[2])
        free = int(parts[3])
        util = int(parts[4])
        n_procs = proc_counts.get(bus, 0)
        if free < min_free_mib:
            continue
        if util >= 98 and n_procs >= max_procs_at_high_util:
            continue
        candidates.append((util, n_procs, used, idx))
    candidates.sort()
    return [c[3] for c in candidates]


def randomize_model_weights(model: nn.Module, seed: int) -> float:
    """Deterministically re-initialize all learnable parameters in-place; return L2 diff vs prior weights."""
    before = [param.detach().cpu().float().clone() for param in model.parameters() if param.requires_grad]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        for mod in model.modules():
            if hasattr(mod, 'reset_parameters') and callable(mod.reset_parameters):
                mod.reset_parameters()
        for mod in model.modules():
            if not hasattr(mod, 'reset_parameters'):
                for _, param in mod.named_parameters(recurse=False):
                    if param.requires_grad:
                        with torch.no_grad():
                            if param.ndim >= 2:
                                std = max(float(param.detach().std()), 0.02)
                                nn.init.normal_(param, mean=0.0, std=std)
                            else:
                                nn.init.zeros_(param)
    after = [param.detach().cpu().float() for param in model.parameters() if param.requires_grad]
    sq_diff = sum(float(torch.sum((a - b) ** 2)) for a, b in zip(after, before))
    return math.sqrt(max(sq_diff, 0.0))


@torch.no_grad()
def infer_features_and_logits(
    adapter,
    model: nn.Module,
    name: str,
    x_tensor: Tensor,
    device: torch.device,
    capture_blocks: Sequence[int] = (),
) -> dict[str, np.ndarray]:
    """Run eval-mode batched inference returning main logits, pre-head features, and optional teacher block flats."""
    model.eval()
    batch_size = int(adapter.cfg.get('batch_size', 16))
    handles = []
    captured: dict[int, Tensor] = {}

    if capture_blocks:
        _, block_mods = get_block_modules(model, name)
        for idx in capture_blocks:
            def _make_hook(b_idx: int):
                def _hook(_mod, _inp, out):
                    captured[b_idx] = out.detach()
                return _hook
            handles.append(block_mods[idx].register_forward_hook(_make_hook(idx)))

    logits_chunks: list[np.ndarray] = []
    feat_chunks: list[np.ndarray] = []
    block_flat_chunks: dict[int, list[np.ndarray]] = {idx: [] for idx in capture_blocks}
    block_gap_chunks: dict[int, list[np.ndarray]] = {idx: [] for idx in capture_blocks}

    try:
        for chunk in x_tensor.split(batch_size):
            feat, lg = adapter.forward(model, chunk.to(device))
            logits_chunks.append(lg.detach().cpu().float().numpy())
            feat_chunks.append(feat.detach().reshape(len(chunk), -1).cpu().float().numpy())
            for idx in capture_blocks:
                gap, flat = extract_gap_and_flat(captured[idx], name, len(chunk))
                block_flat_chunks[idx].append(flat.cpu().float().numpy())
                block_gap_chunks[idx].append(gap.cpu().float().numpy())
            captured.clear()
    finally:
        for h in handles:
            h.remove()

    out = {
        'logits': np.concatenate(logits_chunks, axis=0),
        'prehead': np.concatenate(feat_chunks, axis=0),
    }
    for idx in capture_blocks:
        out[f'block_{idx}_flat'] = np.concatenate(block_flat_chunks[idx], axis=0)
        out[f'block_{idx}_gap'] = np.concatenate(block_gap_chunks[idx], axis=0)
    return out


@torch.no_grad()
def predict_logits_for_raw(
    adapter,
    model: nn.Module,
    name: str,
    dataset: str,
    split: dict,
    raw_test: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    mod_split = dict(split)
    mod_split['x_test_raw'] = np.asarray(raw_test, dtype=np.float32)
    _, test_tensor, _ = f.prepare_input(name, dataset, mod_split, adapter)
    batch_size = int(adapter.cfg.get('batch_size', 16))
    model.eval()
    chunks = []
    for chunk in test_tensor.split(batch_size):
        lg = adapter.forward(model, chunk.to(device))[1]
        chunks.append(lg.detach().cpu().float().numpy())
    return np.concatenate(chunks, axis=0)


def replay_ce_model(
    name: str,
    dataset: str,
    subject: int,
    seed: int,
    split: dict,
    test_uids,
    frozen: dict,
    device: torch.device,
):
    """Exact 0-mismatch CE replay returning (adapter, trained_model, init_state, x_cal, x_test)."""
    pair = f'{name}_ifnet' if name in TEACHERS else f'cbramod_{name}'
    protocol = frozen['protocol']
    ref = frozen['references'][p.ref_key(pair, dataset, subject, seed)]['ce'][name]
    classes = int(config.load_dataset_config(dataset)['num_classes'])

    random.seed(seed)
    np.random.seed(seed)
    adapter, model, stream, _ = build_ce_replay(name, dataset, split, classes, seed, device, ref, protocol)
    x_cal, x_test, _ = f.prepare_input(name, dataset, split, adapter)

    # Save exact pre-finetuning weights (Frozen-Pretrained for teachers; Random-Init for students)
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    native = ref['parameters']
    opt_cls = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[native['optimizer_type']]
    opt = opt_cls(
        model.parameters(),
        lr=float(native['lr']),
        weight_decay=float(native['weight_decay']),
        eps=float(native['optimizer_eps']),
        betas=tuple(native['optimizer_betas']),
    )
    batch_size = int(native['batch_size'])
    labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
    generator = torch.Generator().manual_seed(seed + int(protocol['shuffle_seed_offset']))

    for epoch in range(100):
        model.train()
        order = torch.randperm(len(labels), generator=generator)
        for rows in order.split(batch_size):
            opt.zero_grad(set_to_none=True)
            with stream.use(len(rows)):
                z = adapter.forward(model, x_cal[rows].to(device))[1]
            y = labels[rows].to(device)
            ce = F.cross_entropy(z, y, label_smoothing=float(native['label_smoothing']))
            ce.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(native['clip_grad_norm']))
            opt.step()
        factor = 0.5 * (1.0 + math.cos(math.pi * (epoch + 1) / 100.0))
        for group in opt.param_groups:
            group['lr'] = float(native['lr']) * factor

    model.eval()
    clean_test = infer_features_and_logits(adapter, model, name, x_test, device)
    u_ref, y_ref, pred_ref = p.prediction(ref['path'], name)
    m.verify_predictions(test_uids, split['y_test'], clean_test['logits'].argmax(1), u_ref, y_ref, pred_ref)
    return adapter, model, init_state, x_cal, x_test


def build_causal_test_variants(
    raw_test: np.ndarray,
    baseline_ct: np.ndarray,
    ch_names: Sequence[str],
    seed: int,
    n_draws: int = 3,
    dataset: str | None = None,
) -> dict[str, list[np.ndarray]]:
    """Build deterministic causal test input variants once per (dataset, subject, seed)."""
    spec = lib.resolve_roi_spec(ch_names, dataset=dataset)
    motor6_idx = lib.channel_indices(ch_names, spec['motor_core'])
    nonm6_idx = lib.channel_indices(ch_names, spec['nonmotor_matched'])

    variants: dict[str, list[np.ndarray]] = {}
    for p_idx, (pname, fn) in enumerate((
        ('shared_phase_full', lambda r: lib.shared_phase_scramble(raw_test, r, fs=lib.FS, fmin=None, fmax=None)),
        ('indep_phase_full', lambda r: lib.indep_phase_scramble(raw_test, r, fs=lib.FS, fmin=None, fmax=None)),
        ('shared_phase_mubeta', lambda r: lib.shared_phase_scramble(raw_test, r, fs=lib.FS, fmin=8.0, fmax=30.0)),
        ('indep_phase_mubeta', lambda r: lib.indep_phase_scramble(raw_test, r, fs=lib.FS, fmin=8.0, fmax=30.0)),
        ('subwindow_shuffle_0.5s', lambda r: lib.subwindow_shuffle(raw_test, r, win_samples=125)),
        ('subwindow_shuffle_1.0s', lambda r: lib.subwindow_shuffle(raw_test, r, win_samples=250)),
    )):
        draws = []
        for d in range(n_draws):
            rng = np.random.default_rng(int(seed) * 10000 + p_idx * 100 + d)
            draws.append(fn(rng))
        variants[pname] = draws

    for bname, lo, hi in lib.BANDS_6:
        variants[f'bandstop_{bname}'] = [lib.bandstop_filter(raw_test, lo, hi, fs=lib.FS)]

    # EA-safe spatial ROI occlusion: derangement trial-shuffle preserves exact marginal channel variance & PSD
    # so Euclidean Alignment R^{-1/2} never blows up while destroying trial-specific signal on those 6 channels
    variants['roi_occlude_motor6'] = [
        lib.occlude_channels_trial_shuffle(raw_test, motor6_idx, np.random.default_rng(int(seed) * 10000 + 700 + d))
        for d in range(n_draws)
    ]
    variants['roi_occlude_nonmotor6'] = [
        lib.occlude_channels_trial_shuffle(raw_test, nonm6_idx, np.random.default_rng(int(seed) * 10000 + 800 + d))
        for d in range(n_draws)
    ]
    return variants


def fit_detached_block_logits(
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    n_classes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit exact cal-only Ridge linear head on detached block features (zero MLP, zero leakage)."""
    if n_classes == 2:
        y_s = np.where(y_cal == 1, 1.0, -1.0)
        z_cal, z_test, _ = lib.fast_exact_ridge_cv(X_cal, y_s, X_test)
        return np.column_stack([-z_cal, z_cal]), np.column_stack([-z_test, z_test])
    Y_oh = np.eye(n_classes, dtype=np.float64)[y_cal]
    z_cal, z_test, _ = lib.fast_exact_ridge_cv(X_cal, Y_oh, X_test)
    return z_cal, z_test


def run_worker_unit(
    dataset: str,
    subject: int,
    seed: int,
    gpu: int,
    out_name: str,
    overwrite: bool = False,
) -> Path:
    ext_root = external_dir(dataset, out_name)
    ext_root.mkdir(parents=True, exist_ok=True)
    json_path = ext_root / f's{subject}_seed{seed}.json'
    npz_path = ext_root / f's{subject}_seed{seed}_maps.npz'
    if not overwrite and json_path.is_file() and npz_path.is_file():
        print(f'[SKIP] {dataset} s{subject} seed{seed} already cached', flush=True)
        return json_path

    t0 = time.monotonic()
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(f'cuda:{gpu}' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    frozen = p.read(p.ROOT / 'frozen.json')
    protocol = frozen['protocol']
    _, split, cal_uids, test_uids = f.data_for(dataset, subject, seed, protocol)
    raw_cal = np.asarray(split['x_cal_raw'], dtype=np.float64)
    raw_test = np.asarray(split['x_test_raw'], dtype=np.float64)
    y_cal = np.asarray(split['y_cal'], dtype=np.int64)
    y_test = np.asarray(split['y_test'], dtype=np.int64)
    ch_names = DATASET_CHANNELS[dataset]
    n_classes = int(len(np.unique(y_cal)))

    # 1. Explicit physiological bundle (strictly fitted on 30% cal)
    phys = lib.build_physiological_bundle(
        raw_cal, y_cal, raw_test, y_test, ch_names=ch_names, fs=lib.FS, dataset=dataset
    )
    causal_variants = build_causal_test_variants(
        raw_test, phys['baseline_ct'], ch_names, seed=seed, n_draws=3, dataset=dataset
    )

    # Layer-3 universal controls (Raw EEG & Positive Control)
    forward_controls = {
        'Raw_EEG_Downsampled': lib.run_forward_probe_suite(
            phys['raw_ds_cal'], phys['raw_ds_test'],
            phys['probe_targets_cal'], phys['probe_targets_test'],
            perm_seed=seed * 100 + subject * 10 + 1,
        ),
        'Positive_Control': lib.run_forward_probe_suite(
            phys['pos_ctrl_cal'], phys['pos_ctrl_test'],
            phys['probe_targets_cal'], phys['probe_targets_test'],
            perm_seed=seed * 100 + subject * 10 + 2,
        ),
    }
    cka_controls = {
        'Raw_EEG_Downsampled': {
            sp: lib.unbiased_linear_cka(phys['raw_ds_test'], phys['cka_spaces_test'][sp])
            for sp in CKA_SPACES
        }
    }

    model_summaries: dict[str, dict] = {}
    stored_preds: dict[str, np.ndarray] = {}
    stored_stageA: dict[str, dict[str, np.ndarray]] = {}
    maps_to_save: dict[str, np.ndarray] = {}

    for m_idx, name in enumerate(ALL_MODELS):
        tm0 = time.monotonic()
        adapter, model, init_state, x_cal, x_test = replay_ce_model(
            name, dataset, subject, seed, split, test_uids, frozen, device
        )

        is_teacher = (name in TEACHERS)
        capture_blocks = (
            (TEACHER_BLOCKS[name]['best'][0], TEACHER_BLOCKS[name]['last'][0]) if is_teacher else ()
        )

        # Trained features & logits
        tr_cal = infer_features_and_logits(adapter, model, name, x_cal, device, capture_blocks=capture_blocks)
        tr_test = infer_features_and_logits(adapter, model, name, x_test, device, capture_blocks=capture_blocks)

        base_logits_cal = tr_cal['logits']
        base_logits_test = tr_test['logits']
        base_preds_test = base_logits_test.argmax(axis=1)
        base_acc_pct = float(np.mean(base_preds_test == y_test) * 100.0)
        stored_preds[name] = base_preds_test

        # Layer 1: Haufe (Main Head)
        haufe_main = lib.compute_haufe_analysis(
            phys['P_band_test'], phys['P_periodic_test'], base_logits_test, y_test,
            phys['z_riem_logits_test'], phys['lat_erd_test'], ch_names=ch_names, dataset=dataset,
        )
        maps_to_save[f'{name}_r_within'] = haufe_main['map_r_within'].astype(np.float32)
        maps_to_save[f'{name}_A_std'] = haufe_main['map_A_std'].astype(np.float32)
        if 'gt_A_std' not in maps_to_save:
            maps_to_save['gt_A_std'] = haufe_main['map_gt_A_std'].astype(np.float32)
            maps_to_save['gt_r_full'] = haufe_main['map_gt_r_full'].astype(np.float32)

        haufe_scalar_main = {
            k: v for k, v in haufe_main.items()
            if not k.startswith('map_')
        }

        # Layer 2: Reverse Projection Onion-Peeling (Main Head)
        rev_main = lib.run_reverse_onion_peeling(
            phys['reverse_stages'], base_logits_cal, base_logits_test, y_test,
            cv_seed=seed * 100 + subject * 7 + m_idx,
        )
        stored_stageA[name] = rev_main['stageA']

        # Layer 4: Causal Interventions on Trained Model
        causal_drops: dict[str, float] = {}
        causal_accs: dict[str, float] = {}
        for pname in CAUSAL_PERTURBATIONS:
            accs = []
            for raw_pert in causal_variants[pname]:
                lg_p = predict_logits_for_raw(adapter, model, name, dataset, split, raw_pert, device)
                accs.append(float(np.mean(lg_p.argmax(axis=1) == y_test) * 100.0))
            mean_acc = float(np.mean(accs))
            causal_accs[pname] = mean_acc
            causal_drops[pname] = float(base_acc_pct - mean_acc)

        # Layer 1 (CKA) & Layer 3 (Forward Linear Probes) across representations + Controls
        cka_reps: dict[str, dict[str, float]] = {}
        fwd_reps: dict[str, dict[str, float]] = {}
        haufe_blocks: dict[str, dict] = {}
        random_weight_diff = 0.0

        def _eval_rep(rep_key: str, Xtr: np.ndarray, Xte: np.ndarray, p_off: int) -> None:
            cka_reps[rep_key] = {
                sp: lib.unbiased_linear_cka(Xte, phys['cka_spaces_test'][sp])
                for sp in CKA_SPACES
            }
            fwd_reps[rep_key] = lib.run_forward_probe_suite(
                Xtr, Xte, phys['probe_targets_cal'], phys['probe_targets_test'],
                perm_seed=seed * 1000 + subject * 50 + m_idx * 10 + p_off,
            )

        if is_teacher:
            b_best, b_best_lbl = TEACHER_BLOCKS[name]['best']
            b_last, b_last_lbl = TEACHER_BLOCKS[name]['last']

            _eval_rep('trained_best_block', tr_cal[f'block_{b_best}_flat'], tr_test[f'block_{b_best}_flat'], 1)
            _eval_rep('trained_last_block', tr_cal[f'block_{b_last}_flat'], tr_test[f'block_{b_last}_flat'], 2)
            _eval_rep('trained_prehead', tr_cal['prehead'], tr_test['prehead'], 3)

            # Detached cal-only Ridge linear head Haufe alignment for Best-Block vs Last-Block
            for blk_key, blk_idx in (('best_block', b_best), ('last_block', b_last)):
                _, blk_lg_test = fit_detached_block_logits(
                    tr_cal[f'block_{blk_idx}_flat'], y_cal, tr_test[f'block_{blk_idx}_flat'], n_classes
                )
                blk_acc = float(np.mean(blk_lg_test.argmax(axis=1) == y_test) * 100.0)
                hb = lib.compute_haufe_analysis(
                    phys['P_band_test'], phys['P_periodic_test'], blk_lg_test, y_test,
                    phys['z_riem_logits_test'], phys['lat_erd_test'], ch_names=ch_names, dataset=dataset,
                )
                maps_to_save[f'{name}_{blk_key}_r_within'] = hb['map_r_within'].astype(np.float32)
                haufe_blocks[blk_key] = {
                    'probe_acc_pct': blk_acc,
                    'block_label': b_best_lbl if blk_key == 'best_block' else b_last_lbl,
                    **{k: v for k, v in hb.items() if not k.startswith('map_')},
                }

            # Control: Frozen-Pretrained (exact init_state before 30% calibration finetuning)
            model.load_state_dict(init_state)
            fr_cal = infer_features_and_logits(adapter, model, name, x_cal, device, capture_blocks=capture_blocks)
            fr_test = infer_features_and_logits(adapter, model, name, x_test, device, capture_blocks=capture_blocks)
            _eval_rep('frozen_pretrained_best', fr_cal[f'block_{b_best}_flat'], fr_test[f'block_{b_best}_flat'], 4)
            _eval_rep('frozen_pretrained_last', fr_cal[f'block_{b_last}_flat'], fr_test[f'block_{b_last}_flat'], 5)

            # Control: Random-Init untrained architecture
            random_weight_diff = randomize_model_weights(model, seed=seed * 100 + subject * 7 + m_idx + 9999)
            if random_weight_diff <= 1.0:
                raise RuntimeError(f'Random-Init failed to randomize {name}: l2_diff={random_weight_diff}')
            rn_cal = infer_features_and_logits(adapter, model, name, x_cal, device, capture_blocks=capture_blocks)
            rn_test = infer_features_and_logits(adapter, model, name, x_test, device, capture_blocks=capture_blocks)
            _eval_rep('random_init_best', rn_cal[f'block_{b_best}_flat'], rn_test[f'block_{b_best}_flat'], 6)
            _eval_rep('random_init_last', rn_cal[f'block_{b_last}_flat'], rn_test[f'block_{b_last}_flat'], 7)
        else:
            _eval_rep('trained_prehead', tr_cal['prehead'], tr_test['prehead'], 1)
            # For small CNNs, init_state IS the exact Random-Init untrained network!
            model.load_state_dict(init_state)
            rn_cal = infer_features_and_logits(adapter, model, name, x_cal, device)
            rn_test = infer_features_and_logits(adapter, model, name, x_test, device)
            _eval_rep('random_init_prehead', rn_cal['prehead'], rn_test['prehead'], 2)

        model_summaries[name] = {
            'parity_mismatches': 0,
            'base_acc_pct': base_acc_pct,
            'haufe_main': haufe_scalar_main,
            'haufe_blocks': haufe_blocks,
            'reverse_stages': rev_main['stages'],
            'cka': cka_reps,
            'forward_probes': fwd_reps,
            'causal_drops': causal_drops,
            'causal_accs': causal_accs,
            'random_init_l2_diff': random_weight_diff,
            'elapsed_s': round(time.monotonic() - tm0, 2),
        }
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(
            f'[{dataset} s{subject} seed{seed}] {name}: parity=0 acc={base_acc_pct:.2f}% '
            f'r_within_riem={haufe_scalar_main["r_within_riem"]:+.3f} '
            f'revA_R2={rev_main["stages"]["StageA_2ndOrder"]["r2_logit"]:.3f} '
            f'resA_acc={rev_main["stages"]["StageA_2ndOrder"]["res_ortho_acc_pct"]:.2f}% '
            f'shPh={causal_drops["shared_phase_full"]:+.2f} inPh={causal_drops["indep_phase_full"]:+.2f} '
            f'({time.monotonic() - tm0:.1f}s)',
            flush=True,
        )

    # Disagreement trial physiology anatomy across key Large vs Small pairs
    disagreement = {}
    for a_name, b_name in DISAGREE_PAIRS:
        disagreement[f'{a_name}_vs_{b_name}'] = lib.analyze_disagreement_pair(
            a_name, stored_preds[a_name], stored_stageA[a_name],
            b_name, stored_preds[b_name], stored_stageA[b_name],
            y_test, phys['riem_snr_test'], phys['latency_atypical_test'],
        )

    payload = {
        'dataset': dataset,
        'subject': int(subject),
        'seed': int(seed),
        'n_classes': n_classes,
        'n_cal': int(len(y_cal)),
        'n_test': int(len(y_test)),
        'classical_baselines': {
            'riem_acc_pct': phys['riem_acc_pct'],
            'fbcsp_acc_pct': phys['fbcsp_acc_pct'],
        },
        'cal_peak_win': int(phys['cal_peak_win']),
        'forward_controls': forward_controls,
        'cka_controls': cka_controls,
        'models': model_summaries,
        'disagreement': disagreement,
        'total_elapsed_s': round(time.monotonic() - t0, 2),
    }

    np.savez_compressed(npz_path, **maps_to_save)
    json_path.write_text(json.dumps(payload, indent=2))
    print(f'[SAVED] {json_path} ({time.monotonic() - t0:.1f}s)', flush=True)
    return json_path


# ---------------------------------------------------------------------------
# Aggregation, Paired Subject-Level Stats, CSV / Markdown / Figure Export
# ---------------------------------------------------------------------------

def paired_subject_stats(subj_vals: Sequence[float]) -> dict[str, float]:
    arr = np.asarray([v for v in subj_vals if np.isfinite(v)], dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {'mean': float('nan'), 'ci_lo': float('nan'), 'ci_hi': float('nan'), 'n': 0}
    mean = float(np.mean(arr))
    if n == 1:
        return {'mean': mean, 'ci_lo': mean, 'ci_hi': mean, 'n': 1}
    se = float(np.std(arr, ddof=1) / math.sqrt(n))
    t_crit = float(student_t.ppf(0.975, df=n - 1))
    return {'mean': mean, 'ci_lo': mean - t_crit * se, 'ci_hi': mean + t_crit * se, 'n': n}


def paired_delta_stats(subj_a: Sequence[float], subj_b: Sequence[float]) -> dict[str, object]:
    diffs = [float(a - b) for a, b in zip(subj_a, subj_b) if np.isfinite(a) and np.isfinite(b)]
    st = paired_subject_stats(diffs)
    pos = sum(1 for d in diffs if d > 1e-9)
    neg = sum(1 for d in diffs if d < -1e-9)
    tie = len(diffs) - pos - neg
    st['wtl'] = f'{pos}/{tie}/{neg}'
    return st


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    require_report_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _mne_info_for_dataset(dataset: str) -> mne.Info:
    ch_names = DATASET_CHANNELS[dataset]
    montage = mne.channels.make_standard_montage('standard_1020')
    lookup = {c.upper(): c for c in montage.ch_names}
    mapped = [lookup[c.upper()] for c in ch_names]
    info = mne.create_info(ch_names=mapped, sfreq=lib.FS, ch_types='eeg')
    info.set_montage(montage)
    return info


def make_dataset_figures(
    rep_dir: Path,
    dataset: str,
    n_classes: int,
    mean_maps: dict[str, np.ndarray],
    rev_agg: dict[str, dict[str, float]],
    fwd_agg: dict[str, dict[str, float]],
    causal_agg: dict[str, dict[str, float]],
    disagree_agg: dict[str, dict[str, float]],
) -> None:
    info = _mne_info_for_dataset(dataset)
    model_labels = {
        'mirepnet': 'MIRepNet', 'cbramod': 'CBraMod', 'neurogpt': 'NeuroGPT',
        'ifnet': 'IFNet', 'adfcnn': 'ADFCNN', 'eegnet': 'EEGNet',
    }
    colors = {
        'mirepnet': '#d62728', 'cbramod': '#ff7f0e', 'neurogpt': '#9467bd',
        'ifnet': '#1f77b4', 'adfcnn': '#2ca02c', 'eegnet': '#17becf',
    }

    # Figure 1: Within-Class Residual Haufe Topomaps (mu, low-beta, high-beta, delta)
    bands_plot = [(2, 'mu (8-13 Hz)'), (3, 'low-beta (13-20 Hz)'), (4, 'high-beta (20-30 Hz)'), (0, 'delta (1-4 Hz)')]
    row_keys = [('gt', 'Ground Truth')] + [(m_name, model_labels[m_name]) for m_name in ALL_MODELS]
    fig, axes = plt.subplots(len(row_keys), len(bands_plot), figsize=(11.5, 14.5))
    cmap = 'RdBu_r' if n_classes == 2 else 'magma'
    for r_i, (rk, rlbl) in enumerate(row_keys):
        mat = mean_maps['gt_r_full'] if rk == 'gt' else mean_maps[f'{rk}_r_within']
        vmax = max(float(np.max(np.abs(mat[:, [0, 2, 3, 4]]))), 0.05)
        vlim = (-vmax, vmax) if n_classes == 2 else (0.0, vmax)
        for c_i, (b_idx, b_lbl) in enumerate(bands_plot):
            ax = axes[r_i, c_i]
            mne.viz.plot_topomap(
                mat[:, b_idx], info, axes=ax, show=False, cmap=cmap, vlim=vlim, contours=4
            )
            if r_i == 0:
                ax.set_title(b_lbl, fontsize=10, fontweight='bold')
            if c_i == 0:
                ax.set_ylabel(rlbl, fontsize=10, fontweight='bold')
    fig.suptitle(
        f'{dataset}: Zero-Parameter Label-Conditioned Within-Class Haufe Maps (r_within; GT = full r)',
        fontsize=12, fontweight='bold', y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(require_report_output(rep_dir / 'fig1_haufe_topomaps_within_class.png'), dpi=180)
    plt.close(fig)

    # Figure 2: Layer-2 Reverse Projection Onion-Peeling (R^2 & Orthogonal Residual Accuracy)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    x = np.arange(len(REVERSE_STAGE_NAMES))
    short_stages = ['A: 2nd-Order\n(Riem+FBCSP)', 'B: +TimeDyn\n(4-win ERD)', 'C: +Conn\n(wPLI)', 'D: +Nuisance\n(1/f+delta/gamma)']
    for name in ALL_MODELS:
        r2s = [rev_agg[name][f'{st}__r2_logit'] for st in REVERSE_STAGE_NAMES]
        res_accs = [rev_agg[name][f'{st}__res_ortho_acc_pct'] for st in REVERSE_STAGE_NAMES]
        ls = '-' if name in TEACHERS else '--'
        mk = 'o' if name in TEACHERS else 's'
        ax1.plot(x, r2s, label=model_labels[name], color=colors[name], linestyle=ls, marker=mk, linewidth=2.2)
        ax2.plot(x, res_accs, label=model_labels[name], color=colors[name], linestyle=ls, marker=mk, linewidth=2.2)
    chance = 100.0 / n_classes
    ax2.axhline(chance, color='black', linestyle=':', linewidth=1.4, label=f'Chance ({chance:.1f}%)')
    ax1.set_xticks(x); ax1.set_xticklabels(short_stages, fontsize=9)
    ax2.set_xticks(x); ax2.set_xticklabels(short_stages, fontsize=9)
    ax1.set_ylabel('Explained Test Logit Variance (R²)', fontsize=10)
    ax2.set_ylabel('Orthogonal Residual Test Accuracy (%)', fontsize=10)
    ax1.set_title('How Much of Frozen Model Decision\nIs Explained by Explicit Physiology?', fontsize=11, fontweight='bold')
    ax2.set_title('Does Residual Beyond Explicit Physiology\nStill Carry True Class Signal?', fontsize=11, fontweight='bold')
    ax1.grid(alpha=0.3); ax2.grid(alpha=0.3)
    ax1.legend(fontsize=8.5, ncol=2); ax2.legend(fontsize=8.5, ncol=2)
    fig.suptitle(f'{dataset}: Reverse Projection (Explicit Physiology → Frozen Model Logits)', fontsize=12, fontweight='bold')
    fig.tight_layout()
    fig.savefig(require_report_output(rep_dir / 'fig2_reverse_residual_onion_peeling.png'), dpi=180)
    plt.close(fig)

    # Figure 3: Layer-3 Controlled Forward Probing (Controls + Shallow vs Deep + Selectivity)
    rep_order = [
        ('Raw_EEG_Downsampled', 'Raw EEG'),
        ('mirepnet__random_init_best', 'MIRep Rand'),
        ('mirepnet__frozen_pretrained_best', 'MIRep Froz-B1'),
        ('mirepnet__trained_best_block', 'MIRep Tr-B1'),
        ('mirepnet__trained_last_block', 'MIRep Tr-B6'),
        ('cbramod__frozen_pretrained_best', 'CBra Froz-B3'),
        ('cbramod__trained_best_block', 'CBra Tr-B3'),
        ('cbramod__trained_last_block', 'CBra Tr-B12'),
        ('neurogpt__frozen_pretrained_best', 'NGPT Froz-B1'),
        ('neurogpt__trained_best_block', 'NGPT Tr-B1'),
        ('neurogpt__trained_last_block', 'NGPT Tr-B6'),
        ('ifnet__trained_prehead', 'IFNet Tr'),
        ('adfcnn__trained_prehead', 'ADFCNN Tr'),
        ('eegnet__trained_prehead', 'EEGNet Tr'),
    ]
    fig, ax = plt.subplots(figsize=(14.5, 5.6))
    x = np.arange(len(rep_order))
    w = 0.25
    v_mu = [fwd_agg[k]['MuBeta_Motor_Periodic'] for k, _ in rep_order]
    v_ri = [fwd_agg[k]['Riem_2ndOrder_PCs'] for k, _ in rep_order]
    v_nu = [fwd_agg[k]['Nuisance_Aperiodic_Delta'] for k, _ in rep_order]
    ax.bar(x - w, v_mu, width=w, label='Motor Periodic μ/β R²', color='#1f77b4')
    ax.bar(x, v_ri, width=w, label='Riemannian 2nd-Order PCs R²', color='#2ca02c')
    ax.bar(x + w, v_nu, width=w, label='Nuisance (1/f + δ/γ) R² [Negative Target]', color='#d62728', alpha=0.8)
    ax.axhline(0.0, color='black', linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in rep_order], rotation=28, ha='right', fontsize=9)
    ax.set_ylabel('Out-of-Sample Test R² (Nested-CV Ridge, Zero MLP)', fontsize=10)
    ax.set_title(f'{dataset}: Forward Linear Probe Controls — Raw vs Random vs Pretrained vs Finetuned (Shallow/Deep) vs Small CNNs', fontsize=11, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(require_report_output(rep_dir / 'fig3_forward_probe_controls_and_depth.png'), dpi=180)
    plt.close(fig)

    # Figure 4: Layer-4 Causal Phase/Covariance/Time/ROI Interventions + Disagreement SNR Stratification
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.5))
    pert_plot = [
        ('shared_phase_full', 'Shared-Phase\n(Cov Kept)'),
        ('indep_phase_full', 'Indep-Phase\n(Cov Broken)'),
        ('subwindow_shuffle_0.5s', '0.5s Window\nShuffle'),
        ('bandstop_mu', 'Bandstop\nμ (8-13)'),
        ('bandstop_delta', 'Bandstop\nδ (1-4)'),
        ('roi_occlude_motor6', 'Occlude\nMotor-6'),
        ('roi_occlude_nonmotor6', 'Occlude\nNonMotor-6'),
    ]
    xp = np.arange(len(pert_plot))
    bw = 0.13
    for i, name in enumerate(ALL_MODELS):
        vals = [causal_agg[name][pk] for pk, _ in pert_plot]
        ax1.bar(xp + (i - 2.5) * bw, vals, width=bw, label=model_labels[name], color=colors[name])
    ax1.axhline(0.0, color='black', linewidth=0.9)
    ax1.set_xticks(xp); ax1.set_xticklabels([lbl for _, lbl in pert_plot], fontsize=8.5)
    ax1.set_ylabel('Causal Accuracy Drop (pp; higher = stronger reliance)', fontsize=10)
    ax1.set_title('Zero-Probe Causal Interventions\n(Covariance vs Waveform vs Time vs ROI)', fontsize=11, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    ax1.legend(fontsize=8.5, ncol=2)

    # Right panel: Disagreement Delta (A - B) in Weakest SNR Q1 vs Middle Q2-Q3 vs Strongest SNR Q4
    pairs_plot = [f'{a}_vs_{b}' for a, b in DISAGREE_PAIRS]
    pair_lbls = ['MIRep − IFNet', 'MIRep − EEGNet', 'IFNet − CBraMod', 'IFNet − NeuroGPT']
    xd = np.arange(len(pairs_plot))
    dw = 0.24
    q1_v = [disagree_agg[pk]['snr_q1_delta'] for pk in pairs_plot]
    q23_v = [disagree_agg[pk]['snr_q23_delta'] for pk in pairs_plot]
    q4_v = [disagree_agg[pk]['snr_q4_delta'] for pk in pairs_plot]
    ax2.bar(xd - dw, q1_v, width=dw, label='Weakest 25% SNR (Q1)', color='#e377c2')
    ax2.bar(xd, q23_v, width=dw, label='Mid 50% SNR (Q2-Q3)', color='#7f7f7f')
    ax2.bar(xd + dw, q4_v, width=dw, label='Strongest 25% SNR (Q4)', color='#17becf')
    ax2.axhline(0.0, color='black', linewidth=0.9)
    ax2.set_xticks(xd); ax2.set_xticklabels(pair_lbls, fontsize=9)
    ax2.set_ylabel('Accuracy Advantage Δ(A − B) (pp)', fontsize=10)
    ax2.set_title('Where Does the Model Advantage Occur?\n(Stratified by Physiological SNR Quartiles)', fontsize=11, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    ax2.legend(fontsize=9)
    fig.suptitle(f'{dataset}: Causal Verification & Physiological SNR Disagreement Anatomy', fontsize=12, fontweight='bold')
    fig.tight_layout()
    fig.savefig(require_report_output(rep_dir / 'fig4_causal_phase_covariance_and_disagreement.png'), dpi=180)
    plt.close(fig)


def aggregate_dataset_report(
    dataset: str,
    subjects: Sequence[int],
    seeds: Sequence[int],
    out_name: str = 'physio_projection_audit_v1',
) -> dict:
    ext_root = external_dir(dataset, out_name)
    rep_dir = REPORTS_ROOT / out_name / dataset
    rep_dir.mkdir(parents=True, exist_ok=True)

    units = []
    map_accum: dict[str, list[np.ndarray]] = {}
    parity_total_mismatches = 0

    for s in subjects:
        for sd in seeds:
            jp = ext_root / f's{s}_seed{sd}.json'
            npzp = ext_root / f's{s}_seed{sd}_maps.npz'
            if not jp.is_file() or not npzp.is_file():
                raise FileNotFoundError(f'Missing unit output: {jp} / {npzp}')
            data = json.loads(jp.read_text())
            for mn in ALL_MODELS:
                parity_total_mismatches += int(data['models'][mn]['parity_mismatches'])
            units.append(data)
            with np.load(npzp) as zf:
                for k in zf.files:
                    map_accum.setdefault(k, []).append(np.asarray(zf[k], dtype=np.float64))

    n_classes = int(units[0]['n_classes'])
    chance = 100.0 / n_classes
    mean_maps = {k: np.mean(vs, axis=0) for k, vs in map_accum.items()}

    # Helper: equal subject mean after equal seed mean within subject
    def _subj_series(extract_fn) -> list[float]:
        out = []
        for s in subjects:
            vals = [float(extract_fn(u)) for u in units if int(u['subject']) == int(s)]
            finite = [v for v in vals if np.isfinite(v)]
            out.append(float(np.mean(finite)) if finite else float('nan'))
        return out

    def _mean(extract_fn) -> float:
        return paired_subject_stats(_subj_series(extract_fn))['mean']

    # Classical baselines
    riem_acc = _mean(lambda u: u['classical_baselines']['riem_acc_pct'])
    fbcsp_acc = _mean(lambda u: u['classical_baselines']['fbcsp_acc_pct'])
    riem_by_subj = _subj_series(lambda u: u['classical_baselines']['riem_acc_pct'])
    order_subj = np.argsort(riem_by_subj)
    worst3_subjs = [int(subjects[i]) for i in order_subj[:min(3, len(subjects))]]
    best3_subjs = [int(subjects[i]) for i in order_subj[-min(3, len(subjects)):]]

    # 1. Layer-1 Haufe summary table
    haufe_rows = []
    for name in ALL_MODELS:
        row = {
            'model': name,
            'group': 'Large-FM' if name in TEACHERS else 'Small-CNN',
            'base_acc_pct': _mean(lambda u, n=name: u['models'][n]['base_acc_pct']),
            'cos_vs_gt_mubeta': _mean(lambda u, n=name: u['models'][n]['haufe_main']['cos_vs_gt_mubeta']),
            'r_within_riem': _mean(lambda u, n=name: u['models'][n]['haufe_main']['r_within_riem']),
            'r2_within_motor6_mubeta': _mean(lambda u, n=name: u['models'][n]['haufe_main']['mean_r2_within_motor6_mubeta']),
            'roi_spec_hand6_frac': _mean(lambda u, n=name: u['models'][n]['haufe_main']['roi_spec_hand6_frac']),
            'spectral_purity_ratio': _mean(lambda u, n=name: u['models'][n]['haufe_main']['spectral_purity_ratio']),
            'error_align_riem_pct': _mean(lambda u, n=name: u['models'][n]['haufe_main']['error_align_riem_pct']),
            'error_align_erd_pct': _mean(lambda u, n=name: u['models'][n]['haufe_main']['error_align_erd_pct']),
            'r2_within_delta': _mean(lambda u, n=name: u['models'][n]['haufe_main']['band_r2_within']['delta']),
            'r2_within_mu': _mean(lambda u, n=name: u['models'][n]['haufe_main']['band_r2_within']['mu']),
            'r2_within_low_beta': _mean(lambda u, n=name: u['models'][n]['haufe_main']['band_r2_within']['low_beta']),
            'r2_within_high_beta': _mean(lambda u, n=name: u['models'][n]['haufe_main']['band_r2_within']['high_beta']),
            'r2_within_gamma': _mean(lambda u, n=name: u['models'][n]['haufe_main']['band_r2_within']['gamma']),
        }
        haufe_rows.append(row)
        if name in TEACHERS:
            for bkey in ('best_block', 'last_block'):
                lbl = TEACHER_BLOCKS[name]['best' if bkey == 'best_block' else 'last'][1]
                haufe_rows.append({
                    'model': f'{name}_{lbl}',
                    'group': 'Teacher-BlockProbe',
                    'base_acc_pct': _mean(lambda u, n=name, bk=bkey: u['models'][n]['haufe_blocks'][bk]['probe_acc_pct']),
                    'cos_vs_gt_mubeta': _mean(lambda u, n=name, bk=bkey: u['models'][n]['haufe_blocks'][bk]['cos_vs_gt_mubeta']),
                    'r_within_riem': _mean(lambda u, n=name, bk=bkey: u['models'][n]['haufe_blocks'][bk]['r_within_riem']),
                    'r2_within_motor6_mubeta': _mean(lambda u, n=name, bk=bkey: u['models'][n]['haufe_blocks'][bk]['mean_r2_within_motor6_mubeta']),
                    'roi_spec_hand6_frac': _mean(lambda u, n=name, bk=bkey: u['models'][n]['haufe_blocks'][bk]['roi_spec_hand6_frac']),
                    'spectral_purity_ratio': _mean(lambda u, n=name, bk=bkey: u['models'][n]['haufe_blocks'][bk]['spectral_purity_ratio']),
                    'error_align_riem_pct': _mean(lambda u, n=name, bk=bkey: u['models'][n]['haufe_blocks'][bk]['error_align_riem_pct']),
                    'error_align_erd_pct': _mean(lambda u, n=name, bk=bkey: u['models'][n]['haufe_blocks'][bk]['error_align_erd_pct']),
                    'r2_within_delta': _mean(lambda u, n=name, bk=bkey: u['models'][n]['haufe_blocks'][bk]['band_r2_within']['delta']),
                    'r2_within_mu': _mean(lambda u, n=name, bk=bkey: u['models'][n]['haufe_blocks'][bk]['band_r2_within']['mu']),
                    'r2_within_low_beta': _mean(lambda u, n=name, bk=bkey: u['models'][n]['haufe_blocks'][bk]['band_r2_within']['low_beta']),
                    'r2_within_high_beta': _mean(lambda u, n=name, bk=bkey: u['models'][n]['haufe_blocks'][bk]['band_r2_within']['high_beta']),
                    'r2_within_gamma': _mean(lambda u, n=name, bk=bkey: u['models'][n]['haufe_blocks'][bk]['band_r2_within']['gamma']),
                })
    write_csv(rep_dir / 'layer1_haufe_summary.csv', haufe_rows)

    # 2. Layer-1 Unbiased CKA summary
    cka_rows = []
    cka_rows.append({
        'representation': 'Raw_EEG_Downsampled',
        **{sp: _mean(lambda u, s=sp: u['cka_controls']['Raw_EEG_Downsampled'][s]) for sp in CKA_SPACES},
    })
    for name in ALL_MODELS:
        rep_keys = list(units[0]['models'][name]['cka'].keys())
        for rk in rep_keys:
            cka_rows.append({
                'representation': f'{name}__{rk}',
                **{sp: _mean(lambda u, n=name, r=rk, s=sp: u['models'][n]['cka'][r][s]) for sp in CKA_SPACES},
            })
    write_csv(rep_dir / 'layer1_unbiased_cka.csv', cka_rows)

    # 3. Layer-2 Reverse Projection summary
    rev_rows = []
    rev_agg: dict[str, dict[str, float]] = {}
    for name in ALL_MODELS:
        rev_agg[name] = {}
        for st in REVERSE_STAGE_NAMES:
            r2_v = _mean(lambda u, n=name, s=st: u['models'][n]['reverse_stages'][s]['r2_logit'])
            ag_v = _mean(lambda u, n=name, s=st: u['models'][n]['reverse_stages'][s]['agree_pct'])
            pr_v = _mean(lambda u, n=name, s=st: u['models'][n]['reverse_stages'][s]['proj_acc_pct'])
            rc_v = _mean(lambda u, n=name, s=st: u['models'][n]['reverse_stages'][s]['res_cal_acc_pct'])
            ro_v = _mean(lambda u, n=name, s=st: u['models'][n]['reverse_stages'][s]['res_ortho_acc_pct'])
            ro_st = paired_subject_stats(_subj_series(lambda u, n=name, s=st: u['models'][n]['reverse_stages'][s]['res_ortho_acc_pct']))
            rev_agg[name][f'{st}__r2_logit'] = r2_v
            rev_agg[name][f'{st}__res_ortho_acc_pct'] = ro_v
            rev_rows.append({
                'model': name,
                'stage': st,
                'model_acc_pct': _mean(lambda u, n=name: u['models'][n]['base_acc_pct']),
                'r2_logit': r2_v,
                'agree_pct': ag_v,
                'proj_acc_pct': pr_v,
                'res_cal_acc_pct': rc_v,
                'res_ortho_acc_pct': ro_v,
                'res_ortho_ci_lo': ro_st['ci_lo'],
                'res_ortho_ci_hi': ro_st['ci_hi'],
            })
    write_csv(rep_dir / 'layer2_reverse_onion_peeling.csv', rev_rows)

    # 4. Layer-3 Controlled Forward Probing summary
    fwd_rows = []
    fwd_agg: dict[str, dict[str, float]] = {}
    for ck in ('Raw_EEG_Downsampled', 'Positive_Control'):
        d = {t: _mean(lambda u, c=ck, tg=t: u['forward_controls'][c][tg]) for t in PROBE_TARGETS}
        fwd_agg[ck] = d
        fwd_rows.append({'representation': ck, **d})
    for name in ALL_MODELS:
        rep_keys = list(units[0]['models'][name]['forward_probes'].keys())
        for rk in rep_keys:
            full_k = f'{name}__{rk}'
            d = {t: _mean(lambda u, n=name, r=rk, tg=t: u['models'][n]['forward_probes'][r][tg]) for t in PROBE_TARGETS}
            fwd_agg[full_k] = d
            fwd_rows.append({'representation': full_k, **d})
    write_csv(rep_dir / 'layer3_forward_probes.csv', fwd_rows)

    # 5. Layer-4 Causal Interventions summary
    causal_rows = []
    causal_agg: dict[str, dict[str, float]] = {}
    for name in ALL_MODELS:
        d = {pk: _mean(lambda u, n=name, p_k=pk: u['models'][n]['causal_drops'][p_k]) for pk in CAUSAL_PERTURBATIONS}
        causal_agg[name] = d
        causal_rows.append({
            'model': name,
            'base_acc_pct': _mean(lambda u, n=name: u['models'][n]['base_acc_pct']),
            **d,
        })
    write_csv(rep_dir / 'layer4_causal_drops.csv', causal_rows)

    # 6. Disagreement Trial Physiology Anatomy
    disagree_rows = []
    disagree_agg: dict[str, dict[str, float]] = {}
    for a_name, b_name in DISAGREE_PAIRS:
        pk = f'{a_name}_vs_{b_name}'
        keys = [
            'acc_a', 'acc_b', 'delta_a_minus_b', 'both_right_pct', 'a_only_pct', 'b_only_pct', 'both_wrong_pct',
            'snr_q1_acc_a', 'snr_q1_acc_b', 'snr_q1_delta', 'snr_q23_delta', 'snr_q4_acc_a', 'snr_q4_acc_b', 'snr_q4_delta',
            'lat_typical_delta', 'lat_atypical_delta',
            'a_only_a_proj2nd_acc', 'a_only_a_resortho_acc', 'b_only_b_proj2nd_acc', 'b_only_b_resortho_acc',
        ]
        d = {k: _mean(lambda u, p_k=pk, kk=k: u['disagreement'][p_k][kk]) for k in keys}
        # Worst-3 vs Best-3 subjects by classical Riemannian accuracy
        w3_delta = float(np.mean([
            np.mean([u['disagreement'][pk]['delta_a_minus_b'] for u in units if int(u['subject']) == s])
            for s in worst3_subjs
        ]))
        b3_delta = float(np.mean([
            np.mean([u['disagreement'][pk]['delta_a_minus_b'] for u in units if int(u['subject']) == s])
            for s in best3_subjs
        ]))
        d['worst3_subj_delta'] = w3_delta
        d['best3_subj_delta'] = b3_delta
        delta_ci = paired_delta_stats(
            _subj_series(lambda u, p_k=pk: u['disagreement'][p_k]['acc_a']),
            _subj_series(lambda u, p_k=pk: u['disagreement'][p_k]['acc_b']),
        )
        d['ci_lo'] = float(delta_ci['ci_lo'])
        d['ci_hi'] = float(delta_ci['ci_hi'])
        d['wtl'] = str(delta_ci['wtl'])
        disagree_agg[pk] = d
        disagree_rows.append({'pair': pk, **d})
    write_csv(rep_dir / 'layer4_disagreement_anatomy.csv', disagree_rows)

    # Generate 4 diagnostic figures
    make_dataset_figures(rep_dir, dataset, n_classes, mean_maps, rev_agg, fwd_agg, causal_agg, disagree_agg)

    # Markdown report
    lines = [
        f'# Four-Layer EEG Physiological Projection & Causal Audit — `{dataset}`',
        '',
        f'- **Scope**: `{len(subjects)}` subjects × `{len(seeds)}` seeds `{list(seeds)}` × `{len(ALL_MODELS)}` models = `{len(units) * len(ALL_MODELS)}` verified CE runs',
        f'- **Parity Check**: `{parity_total_mismatches}` total prediction mismatches against frozen CE references',
        f'- **Protocol**: Broadband 4s @ 250 Hz, 30% calibration / 70% test (`fewshot_fixed`), strictly zero MLP, zero test leakage',
        f'- **Classical Physiological Anchors (30% cal → 70% test)**: 4-band Riemannian TS + Ridge = **{riem_acc:.2f}%**, 4-band FBCSP + LDA = **{fbcsp_acc:.2f}%** (Chance = {chance:.1f}%)',
        f'- **Subject Difficulty Tiers (by Riem Acc)**: Worst-3 = `{worst3_subjs}`, Best-3 = `{best3_subjs}`',
        '',
        '## Layer 1A: Zero-Parameter Haufe Forward Activation Patterns (Full-Test & Label-Conditioned Within-Class Residual)',
        '',
        '| Model | Base Acc (%) | Cos(A, GT) μ+β | Within-Class r(s, Riem) | Within-Class Motor6 μ+β R² | ROI Spec (Hand6/12) | Spectral Purity (μ+β / δ+γ) | Error Align Riem (%) | Error Align ERD (%) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in haufe_rows:
        erd_s = f'{r["error_align_erd_pct"]:.1f}' if np.isfinite(r['error_align_erd_pct']) else 'N/A'
        lines.append(
            f'| `{r["model"]}` | {r["base_acc_pct"]:.2f} | {r["cos_vs_gt_mubeta"]:+.3f} | '
            f'{r["r_within_riem"]:+.3f} | {r["r2_within_motor6_mubeta"]:.4f} | '
            f'{r["roi_spec_hand6_frac"]:.3f} | {r["spectral_purity_ratio"]:.2f}x | '
            f'{r["error_align_riem_pct"]:.1f} | {erd_s} |'
        )

    lines += [
        '',
        '## Layer 1B: Zero-Parameter Unbiased Linear CKA (Model Representations vs. Explicit Physiological Spaces)',
        '',
        '| Representation | Riem μ+β | FBCSP | Periodic μ+β | TimeDyn ERD | Conn wPLI | Nuisance (1/f+δ/γ) |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for r in cka_rows:
        lines.append(
            f'| `{r["representation"]}` | {r["Phys_Riem_MuBeta"]:.3f} | {r["Phys_FBCSP"]:.3f} | '
            f'{r["Phys_Periodic_MuBeta"]:.3f} | {r["Phys_TimeDyn_ERD"]:.3f} | '
            f'{r["Phys_Conn_wPLI"]:.3f} | {r["Phys_Nuisance"]:.3f} |'
        )

    lines += [
        '',
        '## Layer 2: Reverse Projection ("Low-Dim Explicit Physiology → Frozen Model Logits", Residual Onion-Peeling)',
        '',
        f'Chance level = **{chance:.1f}%**. If `Res-Ortho Acc` drops near chance, the model carries no discriminative signal beyond that physiological stage.',
        '',
        '| Model | Stage | Model Acc (%) | Explained Logit R² | Decision Agree (%) | Projected Acc (%) | Cal-Res Acc (%) | **Ortho-Res Acc (%) [95% CI]** |',
        '|---|---|---:|---:|---:|---:|---:|---|',
    ]
    for r in rev_rows:
        lines.append(
            f'| `{r["model"]}` | `{r["stage"]}` | {r["model_acc_pct"]:.2f} | {r["r2_logit"]:.3f} | '
            f'{r["agree_pct"]:.1f} | {r["proj_acc_pct"]:.2f} | {r["res_cal_acc_pct"]:.2f} | '
            f'**{r["res_ortho_acc_pct"]:.2f}** [{r["res_ortho_ci_lo"]:.2f}, {r["res_ortho_ci_hi"]:.2f}] |'
        )

    lines += [
        '',
        '## Layer 3: Controlled Forward Linear Probing (`Model Features → Explicit Physiology`, Exact Nested-CV Ridge, Zero MLP)',
        '',
        '| Representation | Motor Periodic μ/β R² | Riem 2nd-Order PCs R² | TimeDyn Slope R² | Conn wPLI R² | Nuisance (1/f+δ/γ) R² | Null Permuted R² | **Selectivity** |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in fwd_rows:
        lines.append(
            f'| `{r["representation"]}` | {r["MuBeta_Motor_Periodic"]:+.3f} | {r["Riem_2ndOrder_PCs"]:+.3f} | '
            f'{r["TimeDyn_EarlyLate_Slope"]:+.3f} | {r["Conn_Motor_wPLI"]:+.3f} | '
            f'{r["Nuisance_Aperiodic_Delta"]:+.3f} | {r["Null_Permuted"]:+.3f} | **{r["Selectivity"]:+.3f}** |'
        )

    lines += [
        '',
        '## Layer 4A: Zero-Probe Causal Interventions (Test Accuracy Drop in pp; higher = stronger causal reliance)',
        '',
        '| Model | Base Acc | Shared-Ph Full (Cov Kept) | Indep-Ph Full (Cov Broken) | Shared-Ph μβ | Indep-Ph μβ | Shuf 0.5s | Shuf 1.0s | BS δ | BS θ | BS μ | BS lo-β | BS hi-β | BS γ | Occl Motor6 | Occl NonMot6 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in causal_rows:
        lines.append(
            f'| `{r["model"]}` | {r["base_acc_pct"]:.2f} | {r["shared_phase_full"]:+.2f} | {r["indep_phase_full"]:+.2f} | '
            f'{r["shared_phase_mubeta"]:+.2f} | {r["indep_phase_mubeta"]:+.2f} | '
            f'{r["subwindow_shuffle_0.5s"]:+.2f} | {r["subwindow_shuffle_1.0s"]:+.2f} | '
            f'{r["bandstop_delta"]:+.2f} | {r["bandstop_theta"]:+.2f} | {r["bandstop_mu"]:+.2f} | '
            f'{r["bandstop_low_beta"]:+.2f} | {r["bandstop_high_beta"]:+.2f} | {r["bandstop_gamma"]:+.2f} | '
            f'{r["roi_occlude_motor6"]:+.2f} | {r["roi_occlude_nonmotor6"]:+.2f} |'
        )

    lines += [
        '',
        '## Layer 4B: Disagreement Trial Physiology Anatomy (Paired Subject-Level Means)',
        '',
        '| Pair (`A vs B`) | Acc A / B | Δ(A−B) [95% CI] (W/T/L) | SNR Q1 Δ (Weak 25%) | SNR Q2-3 Δ | SNR Q4 Δ (Strong 25%) | Typical Lat Δ | Atypical Lat Δ | Worst-3 Subj Δ | Best-3 Subj Δ | On A-only Wins: A-Proj2nd / A-ResOrtho Acc (%) |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in disagree_rows:
        lines.append(
            f'| `{r["pair"]}` | {r["acc_a"]:.2f} / {r["acc_b"]:.2f} | '
            f'{r["delta_a_minus_b"]:+.2f} [{r["ci_lo"]:+.2f}, {r["ci_hi"]:+.2f}] ({r["wtl"]}) | '
            f'{r["snr_q1_delta"]:+.2f} | {r["snr_q23_delta"]:+.2f} | {r["snr_q4_delta"]:+.2f} | '
            f'{r["lat_typical_delta"]:+.2f} | {r["lat_atypical_delta"]:+.2f} | '
            f'{r["worst3_subj_delta"]:+.2f} | {r["best3_subj_delta"]:+.2f} | '
            f'{r["a_only_a_proj2nd_acc"]:.1f} / {r["a_only_a_resortho_acc"]:.1f} |'
        )

    lines += [
        '',
        '## Generated Figures',
        '- `fig1_haufe_topomaps_within_class.png`',
        '- `fig2_reverse_residual_onion_peeling.png`',
        '- `fig3_forward_probe_controls_and_depth.png`',
        '- `fig4_causal_phase_covariance_and_disagreement.png`',
    ]

    require_report_output(rep_dir / 'report.md').write_text('\n'.join(lines) + '\n')
    summary_obj = {
        'dataset': dataset,
        'subjects': list(subjects),
        'seeds': list(seeds),
        'n_classes': n_classes,
        'parity_total_mismatches': parity_total_mismatches,
        'classical_baselines': {'riem_acc_pct': riem_acc, 'fbcsp_acc_pct': fbcsp_acc},
        'worst3_subjs': worst3_subjs,
        'best3_subjs': best3_subjs,
        'haufe': haufe_rows,
        'cka': cka_rows,
        'reverse': rev_rows,
        'forward': fwd_rows,
        'causal': causal_rows,
        'disagreement': disagree_rows,
    }
    require_report_output(rep_dir / 'summary.json').write_text(json.dumps(summary_obj, indent=2))
    print(f'[REPORT] Exported {dataset} report & 4 figures to {rep_dir}', flush=True)
    return summary_obj


def write_unified_report(summaries: dict[str, dict], out_name: str = 'physio_projection_audit_v1') -> Path:
    root_dir = REPORTS_ROOT / out_name
    root_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        '# Unified Cross-Dataset EEG Physiological Projection & Causal Audit (`physio_projection_audit_v1`)',
        '',
        'Strictly zero MLP, zero test leakage, 0-mismatch CE parity across all models, subjects, and seeds.',
        '',
    ]
    for ds, sm in summaries.items():
        chance = 100.0 / sm['n_classes']
        lines += [
            f'## Dataset: `{ds}` ({sm["n_classes"]}-class, Chance = {chance:.1f}%, Parity Mismatches = {sm["parity_total_mismatches"]})',
            f'- Classical anchors: **Riemannian TS+Ridge = {sm["classical_baselines"]["riem_acc_pct"]:.2f}%**, **FBCSP+LDA = {sm["classical_baselines"]["fbcsp_acc_pct"]:.2f}%**',
            f'- Full dataset report & 4 figures: `results/{out_name}/{ds}/report.md`',
            '',
            '| Model | Base Acc (%) | Haufe Within r(s,Riem) | ROI Spec (Hand6) | Stage-A 2nd-Order R² | **Stage-A Ortho-Res Acc (%)** | Shared-Ph Full Drop | Indep-Ph Full Drop | 0.5s Shuf Drop | Motor6 Occl Drop | NonMot6 Occl Drop |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
        ]
        haufe_by = {r['model']: r for r in sm['haufe']}
        revA_by = {r['model']: r for r in sm['reverse'] if r['stage'] == 'StageA_2ndOrder'}
        cau_by = {r['model']: r for r in sm['causal']}
        for mn in ALL_MODELS:
            h, rv, c = haufe_by[mn], revA_by[mn], cau_by[mn]
            lines.append(
                f'| `{mn}` | {h["base_acc_pct"]:.2f} | {h["r_within_riem"]:+.3f} | '
                f'{h["roi_spec_hand6_frac"]:.3f} | {rv["r2_logit"]:.3f} | **{rv["res_ortho_acc_pct"]:.2f}** | '
                f'{c["shared_phase_full"]:+.2f} | {c["indep_phase_full"]:+.2f} | {c["subwindow_shuffle_0.5s"]:+.2f} | '
                f'{c["roi_occlude_motor6"]:+.2f} | {c["roi_occlude_nonmotor6"]:+.2f} |'
            )
        lines.append('')

    # Cross-Dataset Verification of the 4 Universal Large-vs-Small Dualities
    lines += [
        '## Cross-Dataset Verification of the 4 Universal Large-vs-Small Dualities',
        '',
        '### Duality 1: Pretrained Shallow Peak vs. Fine-Tuned Deep Degradation (Forward Riem 2nd-Order PCs R²)',
        '| Dataset | MIRepNet (Rand→Froz→Tr-B1→Tr-B6) | CBraMod (Rand→Froz→Tr-B3→Tr-B12) | NeuroGPT (Rand→Froz→Tr-B1→Tr-B6) | All 3 Drop Froz→Deep? |',
        '|---|---|---|---|---|',
    ]
    for ds, sm in summaries.items():
        fwd_by = {r['representation']: r for r in sm['forward']}
        def _seq(m_n: str) -> tuple[str, bool]:
            r0 = fwd_by[f'{m_n}__random_init_best']['Riem_2ndOrder_PCs']
            rf = fwd_by[f'{m_n}__frozen_pretrained_best']['Riem_2ndOrder_PCs']
            rb = fwd_by[f'{m_n}__trained_best_block']['Riem_2ndOrder_PCs']
            rl = fwd_by[f'{m_n}__trained_last_block']['Riem_2ndOrder_PCs']
            return f'{r0:+.3f} → {rf:+.3f} → {rb:+.3f} → {rl:+.3f}', (rf > rl and rb >= rl - 1e-6)
        s_m, ok_m = _seq('mirepnet')
        s_c, ok_c = _seq('cbramod')
        s_n, ok_n = _seq('neurogpt')
        lines.append(f'| `{ds}` | {s_m} | {s_c} | {s_n} | {"YES (3/3)" if (ok_m and ok_c and ok_n) else f"{int(ok_m)+int(ok_c)+int(ok_n)}/3"} |')

    lines += [
        '',
        '### Duality 2 & 3: Global Topographic Prior (`Cos(A,GT) μ+β`) & Feature Nuisance Compression (`Nuisance R²` / `Selectivity`)',
        '| Dataset | Large Mean Cos(A,GT) vs Small Mean | Large Trained Nuisance R² (MIRep/CBra/NGPT) | Small Trained Nuisance R² (IF/ADF/EEG) | Large Mean Selectivity vs Small Mean |',
        '|---|---:|---|---|---:|',
    ]
    for ds, sm in summaries.items():
        haufe_by = {r['model']: r for r in sm['haufe']}
        fwd_by = {r['representation']: r for r in sm['forward']}
        lg_cos = float(np.mean([haufe_by[m]['cos_vs_gt_mubeta'] for m in TEACHERS]))
        sm_cos = float(np.mean([haufe_by[m]['cos_vs_gt_mubeta'] for m in STUDENTS]))
        lg_nuis = ' / '.join(f'{fwd_by[f"{m}__trained_prehead"]["Nuisance_Aperiodic_Delta"]:+.3f}' for m in TEACHERS)
        sm_nuis = ' / '.join(f'{fwd_by[f"{m}__trained_prehead"]["Nuisance_Aperiodic_Delta"]:+.3f}' for m in STUDENTS)
        lg_sel = float(np.mean([fwd_by[f'{m}__trained_prehead']['Selectivity'] for m in TEACHERS]))
        sm_sel = float(np.mean([fwd_by[f'{m}__trained_prehead']['Selectivity'] for m in STUDENTS]))
        lines.append(f'| `{ds}` | `{lg_cos:+.3f}` vs `{sm_cos:+.3f}` | {lg_nuis} | {sm_nuis} | `{lg_sel:+.3f}` vs `{sm_sel:+.3f}` |')

    lines += [
        '',
        '### Duality 4: Bias-Variance Regime & Weak-SNR (Q1) vs. Strong-SNR (Q4) Advantage',
        '| Dataset | Classical Riem / FBCSP (%) | MIRep−IFNet (All / Q1 / Q4) | IFNet−CBraMod (All / Q1 / Q4) | IFNet−NeuroGPT (All / Q1 / Q4) |',
        '|---|---:|---|---|---|',
    ]
    for ds, sm in summaries.items():
        dis_by = {r['pair']: r for r in sm['disagreement']}
        cb = sm['classical_baselines']
        def _fmt_d(pk: str) -> str:
            r = dis_by[pk]
            return f'{r["delta_a_minus_b"]:+.2f} / {r["snr_q1_delta"]:+.2f} / {r["snr_q4_delta"]:+.2f}'
        lines.append(
            f'| `{ds}` | {cb["riem_acc_pct"]:.2f} / {cb["fbcsp_acc_pct"]:.2f} | '
            f'{_fmt_d("mirepnet_vs_ifnet")} | {_fmt_d("ifnet_vs_cbramod")} | {_fmt_d("ifnet_vs_neurogpt")} |'
        )
    lines.append('')

    out_md = require_report_output(root_dir / 'report.md')
    out_md.write_text('\n'.join(lines) + '\n')
    require_report_output(root_dir / 'summary.json').write_text(json.dumps(summaries, indent=2))
    print(f'[UNIFIED REPORT] Exported to {out_md}', flush=True)
    return out_md


def run_queue(
    datasets: Sequence[str],
    subjects: Sequence[int] | None,
    seeds: Sequence[int],
    workers: int,
    poll_seconds: float,
    out_name: str,
    explicit_gpus: Sequence[int] | None = None,
    overwrite: bool = False,
) -> None:
    if workers < 1 or workers > 4:
        raise ValueError(f'workers must be in 1..4, got {workers}')
    if poll_seconds < 10.0:
        raise ValueError(f'poll_seconds must be >= 10s, got {poll_seconds}')

    repo_root = str(Path(__file__).resolve().parents[1])
    summaries: dict[str, dict] = {}

    for ds in datasets:
        ds_subjects = list(subjects) if subjects is not None else list(DATASET_SUBJECTS[ds])
        ext_root = external_dir(ds, out_name)
        ext_root.mkdir(parents=True, exist_ok=True)
        log_dir = ext_root / 'logs'
        log_dir.mkdir(parents=True, exist_ok=True)

        pending: list[tuple[int, int]] = []
        for sd in seeds:
            for s in ds_subjects:
                jp = ext_root / f's{s}_seed{sd}.json'
                npzp = ext_root / f's{s}_seed{sd}_maps.npz'
                if not overwrite and jp.is_file() and npzp.is_file():
                    continue
                pending.append((int(s), int(sd)))

        print(f'[QUEUE:{ds}] pending units={len(pending)} (subjects={len(ds_subjects)}, workers={workers}, poll={poll_seconds}s)', flush=True)
        running: list[dict] = []
        failures: list[str] = []

        while pending or running:
            still_running = []
            for item in running:
                ret = item['proc'].poll()
                if ret is None:
                    still_running.append(item)
                else:
                    item['log_fp'].close()
                    tag = f"{ds}_s{item['subject']}_seed{item['seed']}"
                    if ret != 0:
                        failures.append(f'{tag} exited with {ret} (log: {item["log_path"]})')
                        print(f'[FAIL] {tag} exit={ret}', flush=True)
                    else:
                        print(f'[COMPLETE] {tag} (pending={len(pending)}, active={len(still_running)})', flush=True)
            running = still_running

            if pending and len(running) < workers:
                if explicit_gpus:
                    avail = [int(g) for g in explicit_gpus]
                else:
                    avail = query_idle_gpus(min_free_mib=8192, max_procs_at_high_util=2)
                in_use = {r['gpu'] for r in running}
                free_gpus = [g for g in avail if g not in in_use]
                while pending and len(running) < workers and free_gpus:
                    gpu = free_gpus.pop(0)
                    s, sd = pending.pop(0)
                    stem = f's{s}_seed{sd}'
                    log_path = log_dir / f'{stem}.log'
                    log_fp = log_path.open('w')
                    cmd = [
                        'nice', '-n', '10',
                        sys.executable, '-u', '-B', '-m', 'diagnostics.physio_projection_audit',
                        '--mode', 'worker',
                        '--dataset', ds,
                        '--subject', str(s),
                        '--seed', str(sd),
                        '--gpu', str(gpu),
                        '--out-name', out_name,
                    ]
                    if overwrite:
                        cmd.append('--overwrite')
                    env = dict(os.environ)
                    for k in THREAD_KEYS:
                        env[k] = '1'
                    env['PYTHONPATH'] = repo_root
                    proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT, env=env, cwd=repo_root)
                    running.append({
                        'proc': proc, 'gpu': gpu, 'subject': s, 'seed': sd,
                        'log_fp': log_fp, 'log_path': log_path,
                    })
                    print(f'[LAUNCH] {ds} {stem} on cuda:{gpu} (pid={proc.pid})', flush=True)

            if pending or running:
                time.sleep(poll_seconds)

        if failures:
            raise RuntimeError(f'Workers failed on {ds}:\n' + '\n'.join(failures))

        summaries[ds] = aggregate_dataset_report(ds, ds_subjects, seeds, out_name)

    if summaries:
        write_unified_report(summaries, out_name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=('queue', 'worker', 'report'), default='queue')
    ap.add_argument('--datasets', nargs='+', default=['BNCI2014001', 'BNCI2014001-4'])
    ap.add_argument('--dataset', default='BNCI2014001')
    ap.add_argument('--subjects', type=int, nargs='+', default=None)
    ap.add_argument('--subject', type=int, default=0)
    ap.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS_DEFAULT))
    ap.add_argument('--seed', type=int, default=666)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--gpus', type=int, nargs='+', default=None)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--poll-seconds', type=float, default=10.0)
    ap.add_argument('--out-name', default='physio_projection_audit_v1')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    if args.mode == 'worker':
        run_worker_unit(args.dataset, args.subject, args.seed, args.gpu, args.out_name, overwrite=args.overwrite)
    elif args.mode == 'report':
        summaries = {
            ds: aggregate_dataset_report(
                ds, args.subjects if args.subjects is not None else list(DATASET_SUBJECTS[ds]),
                args.seeds, args.out_name,
            )
            for ds in args.datasets
        }
        write_unified_report(summaries, args.out_name)
    else:
        run_queue(
            args.datasets, args.subjects, args.seeds,
            workers=args.workers, poll_seconds=args.poll_seconds,
            out_name=args.out_name, explicit_gpus=args.gpus, overwrite=args.overwrite,
        )


if __name__ == '__main__':
    main()
