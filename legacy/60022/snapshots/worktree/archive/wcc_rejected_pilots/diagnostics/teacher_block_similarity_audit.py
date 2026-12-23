"""Inter-block similarity matrices (6x6, 12x12, 6x6) and Best-vs-Worst block feature relationship audit.

Computes across BNCI2014001 (9 subjects x 3 seeds = 81 fine-tuned CE teacher runs, 0-mismatch parity):
1. L x L Unbiased Linear CKA matrices (Song et al. 2012 / Kornblith et al. 2019, eliminating D >> N bias)
   for both full spatial-temporal features (Flatten) and pooled features (GAP), plus standard biased CKA for reference.
2. L x L Direct Residual-Stream Feature Cosine Similarity matrices (same coordinate basis across blocks).
3. L x L Probe Logit Margin Pearson Correlation & Prediction Agreement (%) matrices (loaded directly from
   the verified teacher_all_blocks_probe_v1 per-trial test logits).
4. Per-block Feature L2 Norm & Effective Rank (Roy & Vetterli 2007 spectral entropy effective rank & participation ratio).
5. Best-Accuracy Block vs. Lowest-Accuracy Block deep-dive comparison (both global peak/trough blocks and
   within-run peak/trough blocks, including 4-quadrant trial correctness breakdown).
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
from torch import Tensor, nn
from torch.nn import functional as F

import config
from diagnostics import wcc_step2_metrics as m
from diagnostics.teacher_all_blocks_probe import (
    BLOCK_COUNTS,
    SEEDS,
    SUBJECTS_001,
    TEACHERS,
    extract_gap_and_flat,
    get_block_modules,
    query_available_gpus,
)
from experiments.bidir import all45_nocam_vs_kd_protocol as p
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.storage import REPORTS_ROOT, SHARED_DATA_ROOT, require_external_output, require_report_output

STEP2_CBRAMOD_DIR = (
    SHARED_DATA_ROOT / 'results' / 'diagnostics' / 'wcc_nocam_folded_step2_v1' / 'teacher_terminals' / 'BNCI2014001'
)

# Global highest-accuracy vs lowest-accuracy blocks from teacher_all_blocks_probe_v1 (0-indexed):
# Flatten probes:
#   MIRepNet: Best = Block 1 (idx 0, 81.15%), Lowest = Block 2 (idx 1, 80.45%) & Block 5 (idx 4, 80.45%), Last = Block 6 (idx 5, 80.64%)
#   CBraMod:  Best = Block 3 (idx 2, 76.42%), Lowest = Block 1 (idx 0, 73.82%) & Deepest Lowest = Block 12 (idx 11, 73.89%)
#   NeuroGPT: Best = Block 1 (idx 0, 76.16%), Lowest = Block 4 (idx 3, 75.65%), Last = Block 6 (idx 5, 76.05%)
GLOBAL_PAIRS = {
    'mirepnet': [
        ('Best(B1) vs Lowest(B5)', 0, 4),
        ('Best(B1) vs Last(B6)', 0, 5),
        ('Best(B1) vs B2', 0, 1),
    ],
    'cbramod': [
        ('Best(B3) vs Lowest-Shallow(B1)', 2, 0),
        ('Best(B3) vs Lowest-Deep(B12)', 2, 11),
        ('First(B1) vs Last(B12)', 0, 11),
    ],
    'neurogpt': [
        ('Best(B1) vs Lowest(B4)', 0, 3),
        ('Best(B1) vs Last(B6)', 0, 5),
        ('GAP-Lowest(B1) vs GAP-Best(B4)', 0, 3),
    ],
}


def unbiased_hsic_from_uncentered_gram(K: np.ndarray, L: np.ndarray) -> float:
    """Song et al. (2012) / Kornblith et al. (2019) unbiased HSIC estimator on [N, N] linear Gram matrices."""
    n = K.shape[0]
    if n <= 3 or K.shape != (n, n) or L.shape != (n, n):
        raise ValueError(f'Unbiased HSIC requires matching [N>3, N] Gram matrices, got {K.shape}, {L.shape}')
    Kt = np.array(K, dtype=np.float64, copy=True)
    Lt = np.array(L, dtype=np.float64, copy=True)
    np.fill_diagonal(Kt, 0.0)
    np.fill_diagonal(Lt, 0.0)

    trace_kl = float(np.sum(Kt * Lt))
    sum_k = float(np.sum(Kt))
    sum_l = float(np.sum(Lt))
    row_k = np.sum(Kt, axis=1)
    row_l = np.sum(Lt, axis=1)
    cross_rows = float(np.dot(row_k, row_l))

    val = (
        trace_kl
        + (sum_k * sum_l) / ((n - 1.0) * (n - 2.0))
        - (2.0 / (n - 2.0)) * cross_rows
    ) / (n * (n - 3.0))
    return float(val)


def unbiased_linear_cka_matrix(uncentered_grams: Sequence[np.ndarray]) -> np.ndarray:
    """Compute L x L Unbiased Linear CKA matrix from uncentered sample Gram matrices K_l = X_l @ X_l.T."""
    L = len(uncentered_grams)
    self_hsic = [max(unbiased_hsic_from_uncentered_gram(G, G), 0.0) for G in uncentered_grams]
    mat = np.eye(L, dtype=np.float64)
    for i in range(L):
        for j in range(i + 1, L):
            denom = math.sqrt(self_hsic[i] * self_hsic[j])
            if denom <= 1e-15:
                val = 0.0
            else:
                val = unbiased_hsic_from_uncentered_gram(uncentered_grams[i], uncentered_grams[j]) / denom
                val = max(-1.0, min(1.0, val))
            mat[i, j] = mat[j, i] = val
    return mat


def standard_biased_linear_cka_matrix(centered_grams: Sequence[np.ndarray]) -> np.ndarray:
    """Compute standard (biased) L x L Linear CKA from sample-centered Gram matrices."""
    L = len(centered_grams)
    norms = [float(np.linalg.norm(G, ord='fro')) for G in centered_grams]
    mat = np.eye(L, dtype=np.float64)
    for i in range(L):
        for j in range(i + 1, L):
            denom = norms[i] * norms[j]
            val = float(np.sum(centered_grams[i] * centered_grams[j]) / denom) if denom > 1e-15 else 0.0
            mat[i, j] = mat[j, i] = val
    return mat


def feature_stats_from_matrix(X: np.ndarray) -> dict[str, float]:
    """Compute mean sample L2 norm, spectral entropy effective rank (Roy & Vetterli 2007), and participation ratio."""
    X64 = np.asarray(X, dtype=np.float64)
    l2_norm = float(np.mean(np.linalg.norm(X64, axis=1)))
    Xc = X64 - X64.mean(axis=0, keepdims=True)
    # Eigenvalues of centered sample Gram matrix Xc @ Xc.T equal squared singular values of Xc!
    gram_c = Xc @ Xc.T
    evals = np.linalg.eigvalsh(gram_c)
    evals = np.maximum(evals, 0.0)
    total = float(np.sum(evals))
    if total <= 1e-15:
        return {'mean_l2_norm': l2_norm, 'effective_rank': 0.0, 'participation_ratio': 0.0, 'top1_var_frac': 0.0}
    p_eig = evals / total
    mask = p_eig > 1e-15
    entropy = float(-np.sum(p_eig[mask] * np.log(p_eig[mask])))
    eff_rank = float(math.exp(entropy))
    part_ratio = float((total ** 2) / max(float(np.sum(evals ** 2)), 1e-15))
    top1_frac = float(np.max(evals) / total)
    return {
        'mean_l2_norm': l2_norm,
        'effective_rank': eff_rank,
        'participation_ratio': part_ratio,
        'top1_var_frac': top1_frac,
    }


def direct_cosine_matrix(features_per_block: Sequence[np.ndarray]) -> np.ndarray:
    """Mean per-trial cosine similarity cos(x_{l,n}, x_{m,n}) across blocks sharing identical dimensions."""
    L = len(features_per_block)
    normed = []
    for X in features_per_block:
        X64 = np.asarray(X, dtype=np.float64)
        nrm = np.linalg.norm(X64, axis=1, keepdims=True)
        normed.append(X64 / np.maximum(nrm, 1e-12))
    mat = np.eye(L, dtype=np.float64)
    for i in range(L):
        for j in range(i + 1, L):
            cos_per_trial = np.sum(normed[i] * normed[j], axis=1)
            mat[i, j] = mat[j, i] = float(np.mean(cos_per_trial))
    return mat


def logit_similarity_matrices(block_logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """From [L, N_test, K] test logits, return (L x L margin Pearson correlation, L x L argmax agreement %)."""
    L = block_logits.shape[0]
    logits64 = np.asarray(block_logits, dtype=np.float64)
    margins = logits64[:, :, 1] - logits64[:, :, 0]  # [L, N_test]
    preds = logits64.argmax(axis=2)  # [L, N_test]

    corr_mat = np.eye(L, dtype=np.float64)
    agree_mat = np.full((L, L), 100.0, dtype=np.float64)
    for i in range(L):
        for j in range(i + 1, L):
            if np.std(margins[i]) > 1e-12 and np.std(margins[j]) > 1e-12:
                c = float(np.corrcoef(margins[i], margins[j])[0, 1])
            else:
                c = 0.0
            corr_mat[i, j] = corr_mat[j, i] = c
            ag = float(np.mean(preds[i] == preds[j]) * 100.0)
            agree_mat[i, j] = agree_mat[j, i] = ag
    return corr_mat, agree_mat


def external_dir(dataset: str = 'BNCI2014001') -> Path:
    path = SHARED_DATA_ROOT / 'results' / 'diagnostics' / 'teacher_block_similarity_v1' / dataset
    return require_external_output(path)


def probe_logits_dir(dataset: str = 'BNCI2014001') -> Path:
    return require_external_output(
        SHARED_DATA_ROOT / 'results' / 'diagnostics' / 'teacher_all_blocks_probe_v1' / dataset
    )


def run_single_unit(
    model_name: str,
    dataset: str,
    subject: int,
    seed: int,
    gpu: int,
    overwrite: bool = False,
) -> Path:
    out_root = external_dir(dataset)
    out_root.mkdir(parents=True, exist_ok=True)
    stem = f'{model_name}_s{subject}_seed{seed}'
    json_path = out_root / f'{stem}.json'
    if not overwrite and json_path.is_file():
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
    ref = frozen['references'][p.ref_key(f'{model_name}_ifnet', dataset, subject, seed)]['ce'][model_name]
    classes = int(config.load_dataset_config(dataset)['num_classes'])
    _, split, _, test_uids = f.data_for(dataset, subject, seed, protocol)

    random.seed(seed)
    np.random.seed(seed)
    adapter, model, stream, _ = build_ce_replay(model_name, dataset, split, classes, seed, device, ref, protocol)
    x_cal, x_test, _ = f.prepare_input(model_name, dataset, split, adapter)

    t0 = time.monotonic()
    ckpt_path = STEP2_CBRAMOD_DIR / f's{subject}_seed{seed}.pt'
    native = ref['parameters']
    batch_size = int(native['batch_size'])

    if model_name == 'cbramod' and ckpt_path.is_file():
        saved = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        model.load_state_dict(saved['teacher'])
    else:
        opt_cls = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[native['optimizer_type']]
        opt = opt_cls(
            model.parameters(),
            lr=float(native['lr']),
            weight_decay=float(native['weight_decay']),
            eps=float(native['optimizer_eps']),
            betas=tuple(native['optimizer_betas']),
        )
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
            factor = 0.5 * (1.0 + float(np.cos(np.pi * (epoch + 1) / 100.0)))
            for group in opt.param_groups:
                group['lr'] = float(native['lr']) * factor

    # Attach read-only hooks to capture test-set block features in eval() mode
    block_names, block_mods = get_block_modules(model, model_name)
    L = len(block_mods)
    captured: dict[int, Tensor] = {}
    handles = [
        mod.register_forward_hook(lambda _m, _in, out, idx=idx: captured.__setitem__(idx, out.detach()))
        for idx, mod in enumerate(block_mods)
    ]

    try:
        model.eval()
        main_preds: list[torch.Tensor] = []
        gap_chunks: list[list[np.ndarray]] = [[] for _ in range(L)]
        flat_chunks: list[list[np.ndarray]] = [[] for _ in range(L)]

        with torch.no_grad():
            for chunk in x_test.split(batch_size):
                z_main = adapter.forward(model, chunk.to(device))[1]
                main_preds.append(z_main.argmax(dim=-1).cpu())
                for b_i in range(L):
                    g_f, fl_f = extract_gap_and_flat(captured[b_i], model_name, len(chunk))
                    gap_chunks[b_i].append(g_f.cpu().numpy().astype(np.float32))
                    flat_chunks[b_i].append(fl_f.cpu().numpy().astype(np.float32))
                captured.clear()
    finally:
        for h in handles:
            h.remove()

    y_test = np.asarray(split['y_test'], dtype=np.int64)
    pred_main = torch.cat(main_preds).numpy().astype(np.int64)
    u_ref, y_ref, pred_ref = p.prediction(ref['path'], model_name)
    m.verify_predictions(test_uids, y_test, pred_main, u_ref, y_ref, pred_ref)

    gap_blocks = [np.concatenate(parts, axis=0) for parts in gap_chunks]   # L arrays of [N_test, D_gap]
    flat_blocks = [np.concatenate(parts, axis=0) for parts in flat_chunks] # L arrays of [N_test, D_flat]

    # Compute uncentered & centered Gram matrices once per block ([N_test, N_test] float64)
    flat_grams_uncentered = []
    flat_grams_centered = []
    gap_grams_uncentered = []
    gap_grams_centered = []
    flat_stats = []
    gap_stats = []

    for b_i in range(L):
        Xf = flat_blocks[b_i].astype(np.float64)
        Xfc = Xf - Xf.mean(axis=0, keepdims=True)
        flat_grams_uncentered.append(Xf @ Xf.T)
        flat_grams_centered.append(Xfc @ Xfc.T)
        flat_stats.append({'block': b_i + 1, 'module': block_names[b_i], **feature_stats_from_matrix(Xf)})

        Xg = gap_blocks[b_i].astype(np.float64)
        Xgc = Xg - Xg.mean(axis=0, keepdims=True)
        gap_grams_uncentered.append(Xg @ Xg.T)
        gap_grams_centered.append(Xgc @ Xgc.T)
        gap_stats.append({'block': b_i + 1, 'module': block_names[b_i], **feature_stats_from_matrix(Xg)})

    cka_flat_unbiased = unbiased_linear_cka_matrix(flat_grams_uncentered)
    cka_flat_biased = standard_biased_linear_cka_matrix(flat_grams_centered)
    cka_gap_unbiased = unbiased_linear_cka_matrix(gap_grams_uncentered)
    cos_flat = direct_cosine_matrix(flat_blocks)
    cos_gap = direct_cosine_matrix(gap_blocks)

    # Load saved probe test logits from teacher_all_blocks_probe_v1
    probe_npz = np.load(probe_logits_dir(dataset) / f'{stem}_logits.npz', allow_pickle=False)
    if not np.array_equal(probe_npz['test_uids'].astype(str), np.asarray(test_uids, dtype=str)):
        raise ValueError('Probe logits UID order mismatch')
    flat_logits = probe_npz['flatten_block_logits']  # [L, N_test, K]
    gap_logits = probe_npz['gap_block_logits']       # [L, N_test, K]

    flat_logit_corr, flat_agree = logit_similarity_matrices(flat_logits)
    gap_logit_corr, gap_agree = logit_similarity_matrices(gap_logits)

    flat_accs = [float(np.mean(flat_logits[i].argmax(axis=1) == y_test) * 100.0) for i in range(L)]
    gap_accs = [float(np.mean(gap_logits[i].argmax(axis=1) == y_test) * 100.0) for i in range(L)]

    # Within-run peak vs trough (Flatten)
    best_i = int(np.argmax(flat_accs))
    worst_i = int(np.argmin(flat_accs))
    b_corr = (flat_logits[best_i].argmax(axis=1) == y_test)
    w_corr = (flat_logits[worst_i].argmax(axis=1) == y_test)
    within_run_pair = {
        'best_block': best_i + 1,
        'worst_block': worst_i + 1,
        'best_acc': flat_accs[best_i],
        'worst_acc': flat_accs[worst_i],
        'delta_acc': flat_accs[best_i] - flat_accs[worst_i],
        'unbiased_cka_flat': float(cka_flat_unbiased[best_i, worst_i]),
        'unbiased_cka_gap': float(cka_gap_unbiased[best_i, worst_i]),
        'direct_cosine_flat': float(cos_flat[best_i, worst_i]),
        'logit_margin_corr_flat': float(flat_logit_corr[best_i, worst_i]),
        'pred_agree_pct_flat': float(flat_agree[best_i, worst_i]),
        'both_correct_pct': float(np.mean(b_corr & w_corr) * 100.0),
        'best_only_correct_pct': float(np.mean(b_corr & (~w_corr)) * 100.0),
        'worst_only_correct_pct': float(np.mean((~b_corr) & w_corr) * 100.0),
        'both_wrong_pct': float(np.mean((~b_corr) & (~w_corr)) * 100.0),
    }

    global_pair_metrics = []
    for label, idx_a, idx_b in GLOBAL_PAIRS[model_name]:
        ca = (flat_logits[idx_a].argmax(axis=1) == y_test)
        cb = (flat_logits[idx_b].argmax(axis=1) == y_test)
        global_pair_metrics.append({
            'label': label,
            'block_a': idx_a + 1,
            'block_b': idx_b + 1,
            'acc_a_flat': flat_accs[idx_a],
            'acc_b_flat': flat_accs[idx_b],
            'acc_a_gap': gap_accs[idx_a],
            'acc_b_gap': gap_accs[idx_b],
            'unbiased_cka_flat': float(cka_flat_unbiased[idx_a, idx_b]),
            'biased_cka_flat': float(cka_flat_biased[idx_a, idx_b]),
            'unbiased_cka_gap': float(cka_gap_unbiased[idx_a, idx_b]),
            'direct_cosine_flat': float(cos_flat[idx_a, idx_b]),
            'direct_cosine_gap': float(cos_gap[idx_a, idx_b]),
            'logit_margin_corr_flat': float(flat_logit_corr[idx_a, idx_b]),
            'pred_agree_pct_flat': float(flat_agree[idx_a, idx_b]),
            'both_correct_pct': float(np.mean(ca & cb) * 100.0),
            'a_only_correct_pct': float(np.mean(ca & (~cb)) * 100.0),
            'b_only_correct_pct': float(np.mean((~ca) & cb) * 100.0),
            'both_wrong_pct': float(np.mean((~ca) & (~cb)) * 100.0),
            'norm_ratio_b_over_a': float(flat_stats[idx_b]['mean_l2_norm'] / max(flat_stats[idx_a]['mean_l2_norm'], 1e-12)),
            'eff_rank_a': float(flat_stats[idx_a]['effective_rank']),
            'eff_rank_b': float(flat_stats[idx_b]['effective_rank']),
        })

    payload = {
        'model': model_name,
        'dataset': dataset,
        'subject': int(subject),
        'seed': int(seed),
        'num_blocks': L,
        'parity_mismatch': 0,
        'wall_seconds': float(time.monotonic() - t0),
        'flat_accs': flat_accs,
        'gap_accs': gap_accs,
        'flat_stats': flat_stats,
        'gap_stats': gap_stats,
        'cka_flat_unbiased': cka_flat_unbiased.tolist(),
        'cka_flat_biased': cka_flat_biased.tolist(),
        'cka_gap_unbiased': cka_gap_unbiased.tolist(),
        'cos_flat': cos_flat.tolist(),
        'cos_gap': cos_gap.tolist(),
        'flat_logit_corr': flat_logit_corr.tolist(),
        'flat_agree': flat_agree.tolist(),
        'gap_logit_corr': gap_logit_corr.tolist(),
        'gap_agree': gap_agree.tolist(),
        'within_run_best_vs_worst': within_run_pair,
        'global_pairs': global_pair_metrics,
    }
    tmp_path = out_root / f'{stem}.tmp.json'
    tmp_path.write_text(json.dumps(payload, indent=2) + '\n')
    tmp_path.replace(json_path)
    print(
        f'[DONE] {stem} ({payload["wall_seconds"]:.1f}s) '
        f'B1_BL_CKA={cka_flat_unbiased[0, -1]:.3f} B1_BL_Cos={cos_flat[0, -1]:.3f} '
        f'B1_BL_LogitCorr={flat_logit_corr[0, -1]:.3f}',
        flush=True,
    )
    return json_path


def format_md_matrix(mat: np.ndarray, decimals: int = 3) -> list[str]:
    L = mat.shape[0]
    header = '| Blk | ' + ' | '.join(f'B{j + 1}' for j in range(L)) + ' |'
    sep = '|---:|' + '|'.join('---:' for _ in range(L)) + '|'
    rows = [header, sep]
    for i in range(L):
        cells = ' | '.join(f'{mat[i, j]:.{decimals}f}' for j in range(L))
        rows.append(f'| **B{i + 1}** | {cells} |')
    return rows


def aggregate_and_export(dataset: str, subjects: Sequence[int], seeds: Sequence[int], out_name: str) -> Path:
    ext_root = external_dir(dataset)
    rep_dir = REPORTS_ROOT / out_name
    rep_dir.mkdir(parents=True, exist_ok=True)

    records: dict[tuple[str, int, int], dict] = {}
    for m_name in TEACHERS:
        for s in subjects:
            for sd in seeds:
                jf = ext_root / f'{m_name}_s{s}_seed{sd}.json'
                if not jf.is_file():
                    raise FileNotFoundError(f'Missing similarity audit JSON: {jf}')
                records[(m_name, int(s), int(sd))] = json.loads(jf.read_text())

    def agg_mat(m_name: str, key: str) -> np.ndarray:
        by_seed = []
        for sd in seeds:
            by_subj = [np.asarray(records[(m_name, int(s), int(sd))][key], dtype=np.float64) for s in subjects]
            by_seed.append(np.mean(by_subj, axis=0))
        return np.mean(by_seed, axis=0)

    def agg_scalar(m_name: str, fn) -> float:
        by_seed = []
        for sd in seeds:
            by_seed.append(float(np.mean([float(fn(records[(m_name, int(s), int(sd))])) for s in subjects])))
        return float(np.mean(by_seed))

    summary_out = {}
    pair_csv_rows = []
    matrix_csv_rows = []

    lines = [
        '# Inter-Block Similarity Matrices (6x6, 12x12, 6x6) & Best-vs-Worst Block Relationship Audit',
        '',
        f'- **Dataset**: `{dataset}` (`9` subjects × `3` seeds `666/667/668` = `81` verified CE teacher runs, `0` parity mismatches)',
        '- **Metrics**:',
        '  1. **Unbiased Linear CKA** (Song et al. 2012 / Kornblith et al. 2019): rotation-invariant representational similarity removing finite-sample `D >> N` inflation.',
        '  2. **Direct Residual Cosine Similarity**: coordinate-aligned cosine `cos(F_i, F_j)` along the residual stream.',
        '  3. **Classifier Logit Margin Correlation**: Pearson correlation of `z_1 - z_0` between detached `Flatten+Linear` probes across blocks.',
        '  4. **Effective Rank & Feature Norm**: spectral-entropy effective rank of centered test representations across depth.',
        '',
    ]

    for m_name in TEACHERS:
        L = BLOCK_COUNTS[m_name]
        cka_flat = agg_mat(m_name, 'cka_flat_unbiased')
        cka_flat_b = agg_mat(m_name, 'cka_flat_biased')
        cka_gap = agg_mat(m_name, 'cka_gap_unbiased')
        cos_flat = agg_mat(m_name, 'cos_flat')
        logit_corr = agg_mat(m_name, 'flat_logit_corr')
        agree_mat = agg_mat(m_name, 'flat_agree')

        for i in range(L):
            for j in range(L):
                matrix_csv_rows.append({
                    'model': m_name,
                    'block_i': i + 1,
                    'block_j': j + 1,
                    'unbiased_cka_flatten': round(float(cka_flat[i, j]), 4),
                    'biased_cka_flatten': round(float(cka_flat_b[i, j]), 4),
                    'unbiased_cka_gap': round(float(cka_gap[i, j]), 4),
                    'direct_cosine_flatten': round(float(cos_flat[i, j]), 4),
                    'logit_margin_corr_flatten': round(float(logit_corr[i, j]), 4),
                    'pred_agree_pct_flatten': round(float(agree_mat[i, j]), 4),
                })

        block_profile = []
        for b_i in range(L):
            acc_f = agg_scalar(m_name, lambda r, i=b_i: r['flat_accs'][i])
            acc_g = agg_scalar(m_name, lambda r, i=b_i: r['gap_accs'][i])
            nrm_f = agg_scalar(m_name, lambda r, i=b_i: r['flat_stats'][i]['mean_l2_norm'])
            er_f = agg_scalar(m_name, lambda r, i=b_i: r['flat_stats'][i]['effective_rank'])
            pr_f = agg_scalar(m_name, lambda r, i=b_i: r['flat_stats'][i]['participation_ratio'])
            t1_f = agg_scalar(m_name, lambda r, i=b_i: r['flat_stats'][i]['top1_var_frac'])
            block_profile.append({
                'block': b_i + 1,
                'flatten_acc': acc_f,
                'gap_acc': acc_g,
                'mean_l2_norm': nrm_f,
                'effective_rank': er_f,
                'participation_ratio': pr_f,
                'top1_var_frac': t1_f,
            })

        gp_summaries = []
        for p_idx, (label, ia, ib) in enumerate(GLOBAL_PAIRS[m_name]):
            gp = {
                'label': label,
                'block_a': ia + 1,
                'block_b': ib + 1,
                'acc_a_flat': agg_scalar(m_name, lambda r, k=p_idx: r['global_pairs'][k]['acc_a_flat']),
                'acc_b_flat': agg_scalar(m_name, lambda r, k=p_idx: r['global_pairs'][k]['acc_b_flat']),
                'unbiased_cka_flat': agg_scalar(m_name, lambda r, k=p_idx: r['global_pairs'][k]['unbiased_cka_flat']),
                'unbiased_cka_gap': agg_scalar(m_name, lambda r, k=p_idx: r['global_pairs'][k]['unbiased_cka_gap']),
                'direct_cosine_flat': agg_scalar(m_name, lambda r, k=p_idx: r['global_pairs'][k]['direct_cosine_flat']),
                'logit_margin_corr_flat': agg_scalar(m_name, lambda r, k=p_idx: r['global_pairs'][k]['logit_margin_corr_flat']),
                'pred_agree_pct_flat': agg_scalar(m_name, lambda r, k=p_idx: r['global_pairs'][k]['pred_agree_pct_flat']),
                'both_correct_pct': agg_scalar(m_name, lambda r, k=p_idx: r['global_pairs'][k]['both_correct_pct']),
                'a_only_correct_pct': agg_scalar(m_name, lambda r, k=p_idx: r['global_pairs'][k]['a_only_correct_pct']),
                'b_only_correct_pct': agg_scalar(m_name, lambda r, k=p_idx: r['global_pairs'][k]['b_only_correct_pct']),
                'both_wrong_pct': agg_scalar(m_name, lambda r, k=p_idx: r['global_pairs'][k]['both_wrong_pct']),
                'norm_ratio_b_over_a': agg_scalar(m_name, lambda r, k=p_idx: r['global_pairs'][k]['norm_ratio_b_over_a']),
                'eff_rank_a': agg_scalar(m_name, lambda r, k=p_idx: r['global_pairs'][k]['eff_rank_a']),
                'eff_rank_b': agg_scalar(m_name, lambda r, k=p_idx: r['global_pairs'][k]['eff_rank_b']),
            }
            gp_summaries.append(gp)
            pair_csv_rows.append({'model': m_name, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in gp.items()}})

        within_summary = {
            k: agg_scalar(m_name, lambda r, key=k: r['within_run_best_vs_worst'][key])
            for k in (
                'best_acc', 'worst_acc', 'delta_acc', 'unbiased_cka_flat', 'unbiased_cka_gap',
                'direct_cosine_flat', 'logit_margin_corr_flat', 'pred_agree_pct_flat',
                'both_correct_pct', 'best_only_correct_pct', 'worst_only_correct_pct', 'both_wrong_pct',
            )
        }

        lines += [
            f'## {m_name.upper()} ({L}×{L} Matrices)',
            '',
            f'### A. {L}×{L} Unbiased Linear CKA Matrix (Full Spatial-Temporal `Flatten` Features)',
            *format_md_matrix(cka_flat, 3),
            '',
            f'### B. {L}×{L} Direct Residual Cosine Similarity Matrix (`cos(F_i, F_j)`)',
            *format_md_matrix(cos_flat, 3),
            '',
            f'### C. {L}×{L} Classifier Logit Margin Correlation Matrix (`r(z1 - z0)`)',
            *format_md_matrix(logit_corr, 3),
            '',
            '### D. Per-Block Feature Geometry Profile (Norm & Effective Rank)',
            '| Block | Flatten Acc (%) | GAP Acc (%) | Mean Feature L2 Norm | Effective Rank (exp H) | Participation Ratio | Top-1 Eigenvalue Share |',
            '|---:|---:|---:|---:|---:|---:|---:|',
        ]
        for bp in block_profile:
            lines.append(
                f'| B{bp["block"]} | {bp["flatten_acc"]:.2f} | {bp["gap_acc"]:.2f} | '
                f'{bp["mean_l2_norm"]:.2f} | {bp["effective_rank"]:.2f} | '
                f'{bp["participation_ratio"]:.2f} | {bp["top1_var_frac"]:.3f} |'
            )

        lines += [
            '',
            '### E. Highest-Accuracy vs. Lowest-Accuracy Block Relationship',
            '| Comparison (`A vs B`) | Acc A / B (%) | Feature Unbiased CKA | Direct Cosine | Logit Margin Corr | Pred Agree (%) | Both Right / A-only / B-only / Both Wrong (%) | Norm Ratio (B/A) | Eff-Rank (A → B) |',
            '|---|---|---|---|---:|---:|---|---:|---|',
        ]
        for gp in gp_summaries:
            quad = f'{gp["both_correct_pct"]:.1f} / {gp["a_only_correct_pct"]:.1f} / {gp["b_only_correct_pct"]:.1f} / {gp["both_wrong_pct"]:.1f}'
            lines.append(
                f'| `{gp["label"]}` | {gp["acc_a_flat"]:.2f} / {gp["acc_b_flat"]:.2f} | '
                f'**{gp["unbiased_cka_flat"]:.3f}** (GAP {gp["unbiased_cka_gap"]:.3f}) | '
                f'{gp["direct_cosine_flat"]:.3f} | **{gp["logit_margin_corr_flat"]:.3f}** | '
                f'{gp["pred_agree_pct_flat"]:.1f} | `{quad}` | '
                f'{gp["norm_ratio_b_over_a"]:.2f}x | {gp["eff_rank_a"]:.1f} → {gp["eff_rank_b"]:.1f} |'
            )
        ws = within_summary
        lines.append(
            f'- **Within-Run Dynamic Peak vs. Trough Block Average**: Peak `{ws["best_acc"]:.2f}%` vs. Trough `{ws["worst_acc"]:.2f}%` '
            f'(Δ=`+{ws["delta_acc"]:.2f} pp`), Unbiased CKA = **`{ws["unbiased_cka_flat"]:.3f}`**, '
            f'Direct Cosine = `{ws["direct_cosine_flat"]:.3f}`, Logit Corr = **`{ws["logit_margin_corr_flat"]:.3f}`**, '
            f'Pred Agree = `{ws["pred_agree_pct_flat"]:.1f}%` '
            f'(Both Right `{ws["both_correct_pct"]:.1f}%`, Peak-only `{ws["best_only_correct_pct"]:.1f}%`, Trough-only `{ws["worst_only_correct_pct"]:.1f}%`, Both Wrong `{ws["both_wrong_pct"]:.1f}%`).'
        )
        lines.append('')

        summary_out[m_name] = {
            'num_blocks': L,
            'cka_flat_unbiased': cka_flat.tolist(),
            'cka_flat_biased': cka_flat_b.tolist(),
            'cka_gap_unbiased': cka_gap.tolist(),
            'cos_flat': cos_flat.tolist(),
            'flat_logit_corr': logit_corr.tolist(),
            'flat_agree': agree_mat.tolist(),
            'block_profile': block_profile,
            'global_pairs': gp_summaries,
            'within_run_best_vs_worst': within_summary,
        }

    def write_csv(path: Path, rows: list[dict]) -> None:
        if not rows:
            return
        with require_report_output(path).open('w', newline='') as fp:
            w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(rep_dir / 'similarity_matrices.csv', matrix_csv_rows)
    write_csv(rep_dir / 'best_vs_worst_pairs.csv', pair_csv_rows)
    require_report_output(rep_dir / 'report.md').write_text('\n'.join(lines) + '\n')
    require_report_output(rep_dir / 'summary.json').write_text(json.dumps(summary_out, indent=2) + '\n')
    print(f'[REPORT] Exported block similarity matrices & audit to {rep_dir}', flush=True)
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
            for m_name in TEACHERS:
                if not overwrite and (ext_root / f'{m_name}_s{s}_seed{sd}.json').is_file():
                    continue
                pending.append((m_name, int(s), int(sd)))

    print(f'[QUEUE] Block similarity audit pending units: {len(pending)} (workers={workers}, poll={poll_seconds}s)', flush=True)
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
                tag = f"{item['model']}_s{item['subject']}_seed{item['seed']}"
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
                m_name, s, sd = pending.pop(0)
                stem = f'{m_name}_s{s}_seed{sd}'
                log_path = log_dir / f'{stem}.log'
                log_fp = log_path.open('w')
                cmd = [
                    'nice', '-n', '10',
                    sys.executable, '-u', '-B', '-m', 'diagnostics.teacher_block_similarity_audit',
                    '--mode', 'worker',
                    '--model', m_name,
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
                    'proc': proc, 'gpu': gpu, 'model': m_name, 'subject': s, 'seed': sd,
                    'log_fp': log_fp, 'log_path': log_path,
                })
                print(f'[LAUNCH] {stem} on cuda:{gpu} (pid={proc.pid})', flush=True)

        if pending or running:
            time.sleep(poll_seconds)

    if failures:
        raise RuntimeError('Some similarity audit workers failed:\n' + '\n'.join(failures))

    aggregate_and_export(dataset, subjects, seeds, out_name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=('queue', 'worker', 'report'), default='queue')
    ap.add_argument('--dataset', default='BNCI2014001')
    ap.add_argument('--model', choices=TEACHERS, default='mirepnet')
    ap.add_argument('--subject', type=int, default=0)
    ap.add_argument('--seed', type=int, default=666)
    ap.add_argument('--subjects', type=int, nargs='+', default=list(SUBJECTS_001))
    ap.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    ap.add_argument('--gpu', type=int, default=1)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--poll-seconds', type=float, default=10.0)
    ap.add_argument('--out-name', default='teacher_block_similarity_v1')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    if args.mode == 'worker':
        run_single_unit(args.model, args.dataset, args.subject, args.seed, args.gpu, args.overwrite)
    elif args.mode == 'report':
        aggregate_and_export(args.dataset, args.subjects, args.seeds, args.out_name)
    else:
        run_queue(args.dataset, args.subjects, args.seeds, args.workers, args.poll_seconds, args.out_name, args.overwrite)


if __name__ == '__main__':
    main()
