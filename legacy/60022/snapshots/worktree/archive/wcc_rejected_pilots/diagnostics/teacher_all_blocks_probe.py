"""All-block detached linear probing (GAP+Linear and Flatten+Linear) for MIRepNet, CBraMod, and NeuroGPT.

Strictly enforces:
- Single CPU thread across all numerical backends and PyTorch (intra-op=1, inter-op=1).
- Zero gradient leakage (.detach() inside forward hooks) and zero RNG perturbation (fork_rng on CPU).
- 0-mismatch exact prediction parity of the fine-tuned teacher native main head against frozen CE references.
- External raw logit storage under /data1/llx/BigSmallcollab/ and compact reports under checkout results/.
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
from experiments.bidir import all45_nocam_vs_kd_protocol as p
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.storage import REPORTS_ROOT, SHARED_DATA_ROOT, require_external_output, require_report_output

TEACHERS = ('mirepnet', 'cbramod', 'neurogpt')
SEEDS = (666, 667, 668)
SUBJECTS_001 = tuple(range(9))
BLOCK_COUNTS = {'mirepnet': 6, 'cbramod': 12, 'neurogpt': 6}
MODEL_SEED_OFFSETS = {'mirepnet': 1000, 'cbramod': 2000, 'neurogpt': 3000}


def get_block_modules(model: nn.Module, architecture: str) -> tuple[list[str], list[nn.Module]]:
    """Return ordered (module_names, module_objects) for every Transformer block."""
    if architecture == 'mirepnet':
        names = [f'transformer.{i}' for i in range(len(model.transformer))]
        mods = [model.transformer[i] for i in range(len(model.transformer))]
    elif architecture == 'cbramod':
        layers = model.backbone.encoder.layers
        names = [f'backbone.encoder.layers.{i}' for i in range(len(layers))]
        mods = [layers[i] for i in range(len(layers))]
    elif architecture == 'neurogpt':
        layers = model.encoder.transformer
        names = [f'encoder.transformer.{i}' for i in range(len(layers))]
        mods = [layers[i] for i in range(len(layers))]
    else:
        raise ValueError(f'Unsupported teacher architecture: {architecture!r}')
    expected = BLOCK_COUNTS[architecture]
    if len(mods) != expected:
        raise ValueError(f'Expected {expected} blocks for {architecture}, got {len(mods)}')
    return names, mods


def infer_probe_dims(architecture: str, x_tensor: Tensor) -> tuple[int, int]:
    """Infer (gap_dim, flat_dim) analytically from prepared model input without running model forward."""
    if architecture == 'mirepnet':
        # Prepared input [N, 1, C, Samples] or [N, C, Samples]; conv(1,25) -> pool(1,75,stride=15)
        samples = int(x_tensor.shape[-1])
        after_conv = samples - 25 + 1
        tokens = (after_conv - 75) // 15 + 1
        d = 256
        return d, tokens * d
    if architecture == 'cbramod':
        # Prepared input [N, C, P, 200] or [N, C, P*200]
        if x_tensor.ndim == 4:
            _, c, patches, _ = x_tensor.shape
        elif x_tensor.ndim == 3 and int(x_tensor.shape[-1]) % 200 == 0:
            _, c, total_t = x_tensor.shape
            patches = int(total_t) // 200
        else:
            raise ValueError(f'Expected CBraMod input [N,C,P,200] or [N,C,P*200], got {tuple(x_tensor.shape)}')
        d = 200
        return d, int(c) * int(patches) * d
    if architecture == 'neurogpt':
        # Prepared input [N, 22, 1000] -> 2 chunks of 500 -> conv(25) -> 476 -> pool(75,stride=15) -> 27 tokens/chunk
        samples = int(x_tensor.shape[-1])
        chunk_samples = samples // 2
        after_conv = chunk_samples - 25 + 1
        tokens_per_chunk = (after_conv - 75) // 15 + 1
        d = 40
        return d, 2 * tokens_per_chunk * d
    raise ValueError(f'Unsupported architecture: {architecture!r}')


def extract_gap_and_flat(raw: Tensor, architecture: str, batch_size: int) -> tuple[Tensor, Tensor]:
    """Convert detached raw block output into per-trial (gap_features [B, D], flat_features [B, F])."""
    detached = raw.detach()
    if architecture == 'mirepnet':
        if detached.ndim != 3 or detached.shape[0] != batch_size:
            raise ValueError(f'Expected MIRepNet block [B, T, D] with B={batch_size}, got {tuple(detached.shape)}')
        gap = detached.mean(dim=1)
        flat = detached.reshape(batch_size, -1)
        return gap, flat
    if architecture == 'cbramod':
        if detached.ndim != 4 or detached.shape[0] != batch_size:
            raise ValueError(f'Expected CBraMod block [B, C, P, D] with B={batch_size}, got {tuple(detached.shape)}')
        gap = detached.mean(dim=(1, 2))
        flat = detached.reshape(batch_size, -1)
        return gap, flat
    if architecture == 'neurogpt':
        if detached.ndim != 3 or detached.shape[0] != batch_size * 2:
            raise ValueError(
                f'Expected NeuroGPT block [2*B, T_chunk, D] with 2*B={batch_size * 2}, got {tuple(detached.shape)}'
            )
        trial = detached.reshape(batch_size, 2, detached.shape[1], detached.shape[2])
        gap = trial.mean(dim=(1, 2))
        flat = trial.reshape(batch_size, -1)
        return gap, flat
    raise ValueError(f'Unsupported architecture: {architecture!r}')


class DetachedAllBlocksProbes(nn.Module):
    """Simultaneous detached GAP+Linear and Flatten+Linear probes on every Transformer block."""

    def __init__(
        self,
        teacher: nn.Module,
        architecture: str,
        num_classes: int,
        gap_dim: int,
        flat_dim: int,
        base_seed: int,
    ):
        super().__init__()
        self.architecture = architecture
        self.num_classes = int(num_classes)
        self.gap_dim = int(gap_dim)
        self.flat_dim = int(flat_dim)
        self.block_names, block_modules = get_block_modules(teacher, architecture)
        self.num_blocks = len(block_modules)

        gap_heads: list[nn.Linear] = []
        flat_heads: list[nn.Linear] = []
        arch_offset = MODEL_SEED_OFFSETS[architecture]
        with torch.random.fork_rng(devices=[]):
            for idx in range(self.num_blocks):
                torch.default_generator.manual_seed(int(base_seed) + 920000 + arch_offset + idx * 2)
                gap_heads.append(nn.Linear(self.gap_dim, self.num_classes))
                torch.default_generator.manual_seed(int(base_seed) + 920000 + arch_offset + idx * 2 + 1)
                flat_heads.append(nn.Linear(self.flat_dim, self.num_classes))
        self.gap_heads = nn.ModuleList(gap_heads)
        self.flat_heads = nn.ModuleList(flat_heads)

        self._captured: dict[int, Tensor] = {}
        self._handles = [
            mod.register_forward_hook(self._make_hook(idx))
            for idx, mod in enumerate(block_modules)
        ]

    def _make_hook(self, idx: int):
        def _hook(_module: nn.Module, _inputs, output: Tensor):
            self._captured[idx] = output.detach()
        return _hook

    def take_logits(self, batch_size: int) -> tuple[list[Tensor], list[Tensor]]:
        """Consume captured detached block features and return (gap_logits_per_block, flat_logits_per_block)."""
        if len(self._captured) != self.num_blocks:
            missing = sorted(set(range(self.num_blocks)) - set(self._captured))
            self._captured.clear()
            raise RuntimeError(f'Missing captured block features for indices: {missing}')
        gap_logits: list[Tensor] = []
        flat_logits: list[Tensor] = []
        try:
            for idx in range(self.num_blocks):
                raw = self._captured[idx]
                gap_feat, flat_feat = extract_gap_and_flat(raw, self.architecture, batch_size)
                if gap_feat.shape[1] != self.gap_dim:
                    raise ValueError(f'Block {idx} GAP dim {gap_feat.shape[1]} != expected {self.gap_dim}')
                if flat_feat.shape[1] != self.flat_dim:
                    raise ValueError(f'Block {idx} Flatten dim {flat_feat.shape[1]} != expected {self.flat_dim}')
                gap_logits.append(self.gap_heads[idx](gap_feat))
                flat_logits.append(self.flat_heads[idx](flat_feat))
        finally:
            self._captured.clear()
        return gap_logits, flat_logits

    def clip_each_head_grad_norm_(self, max_norm: float = 1.0) -> None:
        """Clip gradient norm independently per individual linear probe head."""
        for head in self.gap_heads:
            torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm)
        for head in self.flat_heads:
            torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm)

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._captured.clear()


def compute_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def summarize_head_logits(logits: np.ndarray, y: np.ndarray, main_logits: np.ndarray) -> dict:
    """Compute classification metrics and detailed logit statistics on test split [N, K]."""
    logits64 = np.asarray(logits, dtype=np.float64)
    main64 = np.asarray(main_logits, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64)
    pred = logits64.argmax(axis=1)
    main_pred = main64.argmax(axis=1)

    acc = float(np.mean(pred == y_arr) * 100.0)
    classes = np.unique(y_arr)
    bacc = float(np.mean([np.mean(pred[y_arr == c] == c) for c in classes]) * 100.0)

    # Numerically stable log-softmax & softmax
    shifted = logits64 - logits64.max(axis=1, keepdims=True)
    exp_s = np.exp(shifted)
    probs = exp_s / exp_s.sum(axis=1, keepdims=True)
    log_probs = shifted - np.log(exp_s.sum(axis=1, keepdims=True))
    nll = float(-np.mean(log_probs[np.arange(len(y_arr)), y_arr]))
    ece = compute_ece(probs, y_arr)
    entropy = float(-np.mean(np.sum(probs * np.clip(log_probs, -50.0, 0.0), axis=1)))

    # True-minus-rival logit margin
    n_samples, k = logits64.shape
    true_logit = logits64[np.arange(n_samples), y_arr]
    mask_other = np.ones((n_samples, k), dtype=bool)
    mask_other[np.arange(n_samples), y_arr] = False
    max_rival_logit = logits64[mask_other].reshape(n_samples, k - 1).max(axis=1)
    true_margin = true_logit - max_rival_logit

    # Signed class-1 minus class-0 logit diff for binary correlation with native main head
    signed_diff = logits64[:, 1] - logits64[:, 0]
    main_diff = main64[:, 1] - main64[:, 0]
    if np.std(signed_diff) > 1e-12 and np.std(main_diff) > 1e-12:
        corr_with_main = float(np.corrcoef(signed_diff, main_diff)[0, 1])
    else:
        corr_with_main = 0.0

    agree_with_main = float(np.mean(pred == main_pred) * 100.0)
    mean_logits_all = logits64.mean(axis=0).tolist()
    std_logits_all = logits64.std(axis=0).tolist()
    l2_norm_mean = float(np.mean(np.linalg.norm(logits64, axis=1)))

    class_cond_mean = {}
    for c in range(k):
        idx_c = (y_arr == c)
        class_cond_mean[f'y{c}_mean_logits'] = logits64[idx_c].mean(axis=0).tolist() if np.any(idx_c) else [0.0] * k

    return {
        'accuracy': acc,
        'balanced_accuracy': bacc,
        'nll': nll,
        'ece': ece,
        'entropy': entropy,
        'agree_with_main_pct': agree_with_main,
        'margin_corr_with_main': corr_with_main,
        'mean_true_logit_margin': float(np.mean(true_margin)),
        'std_true_logit_margin': float(np.std(true_margin)),
        'mean_signed_z1_minus_z0': float(np.mean(signed_diff)),
        'mean_l2_norm': l2_norm_mean,
        'mean_logits': mean_logits_all,
        'std_logits': std_logits_all,
        **class_cond_mean,
    }


def external_dir(dataset: str = 'BNCI2014001') -> Path:
    path = SHARED_DATA_ROOT / 'results' / 'diagnostics' / 'teacher_all_blocks_probe_v1' / dataset
    return require_external_output(path)


def run_single_job(
    model_name: str,
    dataset: str,
    subject: int,
    seed: int,
    gpu: int,
    probe_lr: float = 1e-3,
    probe_wd: float = 1e-2,
    probe_clip: float = 1.0,
    overwrite: bool = False,
) -> Path:
    out_root = external_dir(dataset)
    out_root.mkdir(parents=True, exist_ok=True)
    stem = f'{model_name}_s{subject}_seed{seed}'
    json_path = out_root / f'{stem}.json'
    npz_path = out_root / f'{stem}_logits.npz'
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
    pair = f'{model_name}_ifnet'
    ref = frozen['references'][p.ref_key(pair, dataset, subject, seed)]['ce'][model_name]
    classes = int(config.load_dataset_config(dataset)['num_classes'])

    _, split, cal_uids, test_uids = f.data_for(dataset, subject, seed, protocol)

    random.seed(seed)
    np.random.seed(seed)
    adapter, model, stream, _ = build_ce_replay(model_name, dataset, split, classes, seed, device, ref, protocol)
    x_cal, x_test, _ = f.prepare_input(model_name, dataset, split, adapter)

    gap_dim, flat_dim = infer_probe_dims(model_name, x_cal)
    probes = DetachedAllBlocksProbes(
        teacher=model,
        architecture=model_name,
        num_classes=classes,
        gap_dim=gap_dim,
        flat_dim=flat_dim,
        base_seed=seed,
    ).to(device)

    t0 = time.monotonic()
    try:
        native = ref['parameters']
        opt_cls = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[native['optimizer_type']]
        opt = opt_cls(
            model.parameters(),
            lr=float(native['lr']),
            weight_decay=float(native['weight_decay']),
            eps=float(native['optimizer_eps']),
            betas=tuple(native['optimizer_betas']),
        )
        probe_opt = torch.optim.AdamW(probes.parameters(), lr=float(probe_lr), weight_decay=float(probe_wd))

        batch_size = int(native['batch_size'])
        labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
        generator = torch.Generator().manual_seed(seed + int(protocol['shuffle_seed_offset']))

        for epoch in range(100):
            model.train()
            probes.train()
            order = torch.randperm(len(labels), generator=generator)
            for rows in order.split(batch_size):
                opt.zero_grad(set_to_none=True)
                with stream.use(len(rows)):
                    z = adapter.forward(model, x_cal[rows].to(device))[1]
                y = labels[rows].to(device)
                gap_outs, flat_outs = probes.take_logits(len(rows))

                ce = F.cross_entropy(z, y, label_smoothing=float(native['label_smoothing']))
                ce.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(native['clip_grad_norm']))
                opt.step()

                probe_opt.zero_grad(set_to_none=True)
                probe_loss = sum(F.cross_entropy(gl, y) for gl in gap_outs) + sum(
                    F.cross_entropy(fl, y) for fl in flat_outs
                )
                probe_loss.backward()
                probes.clip_each_head_grad_norm_(float(probe_clip))
                probe_opt.step()

            factor = 0.5 * (1.0 + float(np.cos(np.pi * (epoch + 1) / 100.0)))
            for group in opt.param_groups:
                group['lr'] = float(native['lr']) * factor
            for group in probe_opt.param_groups:
                group['lr'] = float(probe_lr) * factor

        # Evaluation on 70% outer test set with 0-mismatch native CE parity verification
        model.eval()
        probes.eval()
        main_parts: list[np.ndarray] = []
        gap_parts: list[list[np.ndarray]] = [[] for _ in range(probes.num_blocks)]
        flat_parts: list[list[np.ndarray]] = [[] for _ in range(probes.num_blocks)]

        with torch.no_grad():
            for chunk in x_test.split(batch_size):
                z_main = adapter.forward(model, chunk.to(device))[1]
                g_list, f_list = probes.take_logits(len(chunk))
                main_parts.append(z_main.cpu().numpy().astype(np.float32))
                for b_idx in range(probes.num_blocks):
                    gap_parts[b_idx].append(g_list[b_idx].cpu().numpy().astype(np.float32))
                    flat_parts[b_idx].append(f_list[b_idx].cpu().numpy().astype(np.float32))

        native_main_logits = np.concatenate(main_parts, axis=0)  # [N_test, K]
        gap_block_logits = np.stack([np.concatenate(parts, axis=0) for parts in gap_parts], axis=0)  # [L, N_test, K]
        flatten_block_logits = np.stack([np.concatenate(parts, axis=0) for parts in flat_parts], axis=0)  # [L, N_test, K]

        y_test = np.asarray(split['y_test'], dtype=np.int64)
        u_ref, y_ref, pred_ref = p.prediction(ref['path'], model_name)
        m.verify_predictions(test_uids, y_test, native_main_logits.argmax(axis=1), u_ref, y_ref, pred_ref)

        wall_sec = float(time.monotonic() - t0)
        main_summary = summarize_head_logits(native_main_logits, y_test, native_main_logits)
        gap_summaries = [
            {'block_index': i, 'block_number': i + 1, 'module': probes.block_names[i],
             **summarize_head_logits(gap_block_logits[i], y_test, native_main_logits)}
            for i in range(probes.num_blocks)
        ]
        flat_summaries = [
            {'block_index': i, 'block_number': i + 1, 'module': probes.block_names[i],
             **summarize_head_logits(flatten_block_logits[i], y_test, native_main_logits)}
            for i in range(probes.num_blocks)
        ]

        tmp_npz = out_root / f'{stem}_logits.tmp.npz'
        np.savez_compressed(
            tmp_npz,
            native_main_logits=native_main_logits,
            gap_block_logits=gap_block_logits,
            flatten_block_logits=flatten_block_logits,
            y_test=y_test,
            test_uids=np.asarray(test_uids, dtype=str),
            block_names=np.asarray(probes.block_names, dtype=str),
        )
        tmp_npz.replace(npz_path)

        payload = {
            'model': model_name,
            'dataset': dataset,
            'subject': int(subject),
            'seed': int(seed),
            'num_blocks': probes.num_blocks,
            'gap_dim': gap_dim,
            'flat_dim': flat_dim,
            'n_cal': int(len(cal_uids)),
            'n_test': int(len(test_uids)),
            'native_ce_parity_mismatch': 0,
            'wall_seconds': wall_sec,
            'probe_recipe': {'lr': probe_lr, 'weight_decay': probe_wd, 'clip_grad_norm': probe_clip, 'epochs': 100},
            'native_main': main_summary,
            'gap_blocks': gap_summaries,
            'flatten_blocks': flat_summaries,
        }
        tmp_json = out_root / f'{stem}.tmp.json'
        tmp_json.write_text(json.dumps(payload, indent=2) + '\n')
        tmp_json.replace(json_path)
        print(
            f'[DONE] {model_name} s{subject} seed={seed} gpu={gpu} '
            f'main={main_summary["accuracy"]:.2f}% '
            f'gap_last={gap_summaries[-1]["accuracy"]:.2f}% '
            f'flat_last={flat_summaries[-1]["accuracy"]:.2f}% ({wall_sec:.1f}s)',
            flush=True,
        )
        return json_path
    finally:
        probes.close()


def query_available_gpus(min_free_mib: int = 8192, max_util: int = 60) -> list[int]:
    """Return GPU indices ordered by lowest utilization, then largest free memory."""
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu', '--format=csv,noheader,nounits'],
        text=True,
    )
    candidates: list[tuple[int, int, int]] = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(',')]
        if len(parts) != 3:
            continue
        idx, free_mib, util = int(parts[0]), int(parts[1]), int(parts[2])
        if free_mib >= min_free_mib and util <= max_util:
            candidates.append((util, -free_mib, idx))
    candidates.sort()
    return [c[2] for c in candidates]


def aggregate_and_export_report(dataset: str, subjects: Sequence[int], seeds: Sequence[int], out_name: str) -> Path:
    ext_root = external_dir(dataset)
    rep_dir = REPORTS_ROOT / out_name
    rep_dir.mkdir(parents=True, exist_ok=True)

    records: dict[tuple[str, int, int], dict] = {}
    for model_name in TEACHERS:
        for s in subjects:
            for sd in seeds:
                jf = ext_root / f'{model_name}_s{s}_seed{sd}.json'
                if not jf.is_file():
                    raise FileNotFoundError(f'Missing completed run JSON: {jf}')
                records[(model_name, int(s), int(sd))] = json.loads(jf.read_text())

    def agg_metric(model_name: str, extractor) -> tuple[float, dict[int, float]]:
        seed_means: dict[int, float] = {}
        for sd in seeds:
            vals = [float(extractor(records[(model_name, int(s), int(sd))])) for s in subjects]
            seed_means[int(sd)] = float(np.mean(vals))
        return float(np.mean(list(seed_means.values()))), seed_means

    def agg_vec(model_name: str, extractor, k: int = 2) -> list[float]:
        out_v = []
        for c in range(k):
            val, _ = agg_metric(model_name, lambda rec, c=c: extractor(rec)[c])
            out_v.append(val)
        return out_v

    score_rows: list[dict] = []
    logit_rows: list[dict] = []
    summary_models: dict[str, dict] = {}

    for model_name in TEACHERS:
        L = BLOCK_COUNTS[model_name]
        sample_rec = records[(model_name, int(subjects[0]), int(seeds[0]))]
        main_acc, main_seeds = agg_metric(model_name, lambda r: r['native_main']['accuracy'])
        main_bacc, _ = agg_metric(model_name, lambda r: r['native_main']['balanced_accuracy'])
        main_nll, _ = agg_metric(model_name, lambda r: r['native_main']['nll'])
        main_ece, _ = agg_metric(model_name, lambda r: r['native_main']['ece'])
        main_margin, _ = agg_metric(model_name, lambda r: r['native_main']['mean_true_logit_margin'])
        main_l2, _ = agg_metric(model_name, lambda r: r['native_main']['mean_l2_norm'])
        main_y0 = agg_vec(model_name, lambda r: r['native_main']['y0_mean_logits'])
        main_y1 = agg_vec(model_name, lambda r: r['native_main']['y1_mean_logits'])

        score_rows.append({
            'model': model_name,
            'head_type': 'native_main',
            'block_number': 'main',
            'module': 'native_classifier',
            'accuracy': round(main_acc, 4),
            'seed666_acc': round(main_seeds.get(666, float('nan')), 4),
            'seed667_acc': round(main_seeds.get(667, float('nan')), 4),
            'seed668_acc': round(main_seeds.get(668, float('nan')), 4),
            'balanced_accuracy': round(main_bacc, 4),
            'nll': round(main_nll, 4),
            'ece': round(main_ece, 4),
            'agree_with_main_pct': 100.0,
            'margin_corr_with_main': 1.0,
        })
        logit_rows.append({
            'model': model_name,
            'head_type': 'native_main',
            'block_number': 'main',
            'module': 'native_classifier',
            'y0_mean_z0': round(main_y0[0], 4),
            'y0_mean_z1': round(main_y0[1], 4),
            'y1_mean_z0': round(main_y1[0], 4),
            'y1_mean_z1': round(main_y1[1], 4),
            'mean_true_margin': round(main_margin, 4),
            'mean_l2_norm': round(main_l2, 4),
        })

        model_entry = {
            'num_blocks': L,
            'gap_dim': sample_rec['gap_dim'],
            'flat_dim': sample_rec['flat_dim'],
            'native_main': {
                'accuracy': main_acc,
                'seed_means': main_seeds,
                'balanced_accuracy': main_bacc,
                'nll': main_nll,
                'ece': main_ece,
                'y0_mean_logits': main_y0,
                'y1_mean_logits': main_y1,
                'mean_true_margin': main_margin,
                'mean_l2_norm': main_l2,
            },
            'gap_blocks': [],
            'flatten_blocks': [],
        }

        for head_key, head_label in (('gap_blocks', 'gap_linear'), ('flatten_blocks', 'flatten_linear')):
            for b_idx in range(L):
                mod_name = sample_rec[head_key][b_idx]['module']
                acc, s_means = agg_metric(model_name, lambda r, k=head_key, i=b_idx: r[k][i]['accuracy'])
                bacc, _ = agg_metric(model_name, lambda r, k=head_key, i=b_idx: r[k][i]['balanced_accuracy'])
                nll, _ = agg_metric(model_name, lambda r, k=head_key, i=b_idx: r[k][i]['nll'])
                ece, _ = agg_metric(model_name, lambda r, k=head_key, i=b_idx: r[k][i]['ece'])
                agree, _ = agg_metric(model_name, lambda r, k=head_key, i=b_idx: r[k][i]['agree_with_main_pct'])
                mcorr, _ = agg_metric(model_name, lambda r, k=head_key, i=b_idx: r[k][i]['margin_corr_with_main'])
                tmargin, _ = agg_metric(model_name, lambda r, k=head_key, i=b_idx: r[k][i]['mean_true_logit_margin'])
                l2n, _ = agg_metric(model_name, lambda r, k=head_key, i=b_idx: r[k][i]['mean_l2_norm'])
                y0_m = agg_vec(model_name, lambda r, k=head_key, i=b_idx: r[k][i]['y0_mean_logits'])
                y1_m = agg_vec(model_name, lambda r, k=head_key, i=b_idx: r[k][i]['y1_mean_logits'])

                score_rows.append({
                    'model': model_name,
                    'head_type': head_label,
                    'block_number': b_idx + 1,
                    'module': mod_name,
                    'accuracy': round(acc, 4),
                    'seed666_acc': round(s_means.get(666, float('nan')), 4),
                    'seed667_acc': round(s_means.get(667, float('nan')), 4),
                    'seed668_acc': round(s_means.get(668, float('nan')), 4),
                    'balanced_accuracy': round(bacc, 4),
                    'nll': round(nll, 4),
                    'ece': round(ece, 4),
                    'agree_with_main_pct': round(agree, 4),
                    'margin_corr_with_main': round(mcorr, 4),
                })
                logit_rows.append({
                    'model': model_name,
                    'head_type': head_label,
                    'block_number': b_idx + 1,
                    'module': mod_name,
                    'y0_mean_z0': round(y0_m[0], 4),
                    'y0_mean_z1': round(y0_m[1], 4),
                    'y1_mean_z0': round(y1_m[0], 4),
                    'y1_mean_z1': round(y1_m[1], 4),
                    'mean_true_margin': round(tmargin, 4),
                    'mean_l2_norm': round(l2n, 4),
                })
                model_entry[head_key].append({
                    'block_number': b_idx + 1,
                    'module': mod_name,
                    'accuracy': acc,
                    'seed_means': s_means,
                    'balanced_accuracy': bacc,
                    'nll': nll,
                    'ece': ece,
                    'agree_with_main_pct': agree,
                    'margin_corr_with_main': mcorr,
                    'y0_mean_logits': y0_m,
                    'y1_mean_logits': y1_m,
                    'mean_true_margin': tmargin,
                    'mean_l2_norm': l2n,
                })
        summary_models[model_name] = model_entry

    # Sample concrete raw per-trial logits across all blocks from Subject 0, Seed 666 (first 4 test trials: 2 y=0, 2 y=1)
    sample_trial_rows: list[dict] = []
    s0, sd0 = int(subjects[0]), int(seeds[0])
    # Select first two y=0 and first two y=1 test trials using mirepnet's aligned test_uids
    z_mi = np.load(ext_root / f'mirepnet_s{s0}_seed{sd0}_logits.npz', allow_pickle=False)
    y0_idx = np.where(z_mi['y_test'] == 0)[0][:2].tolist()
    y1_idx = np.where(z_mi['y_test'] == 1)[0][:2].tolist()
    chosen_indices = y0_idx + y1_idx

    for model_name in TEACHERS:
        z_data = np.load(ext_root / f'{model_name}_s{s0}_seed{sd0}_logits.npz', allow_pickle=False)
        y_arr = z_data['y_test']
        uids_arr = z_data['test_uids']
        main_l = z_data['native_main_logits']
        gap_l = z_data['gap_block_logits']
        flat_l = z_data['flatten_block_logits']
        bnames = z_data['block_names']
        for t_idx in chosen_indices:
            uid_val = str(uids_arr[t_idx])
            y_val = int(y_arr[t_idx])
            for b_i in range(len(bnames)):
                sample_trial_rows.append({
                    'model': model_name,
                    'subject': s0,
                    'seed': sd0,
                    'trial_index': int(t_idx),
                    'trial_uid': uid_val,
                    'true_label': y_val,
                    'block_number': b_i + 1,
                    'module': str(bnames[b_i]),
                    'gap_z0': round(float(gap_l[b_i, t_idx, 0]), 4),
                    'gap_z1': round(float(gap_l[b_i, t_idx, 1]), 4),
                    'gap_pred': int(np.argmax(gap_l[b_i, t_idx])),
                    'flatten_z0': round(float(flat_l[b_i, t_idx, 0]), 4),
                    'flatten_z1': round(float(flat_l[b_i, t_idx, 1]), 4),
                    'flatten_pred': int(np.argmax(flat_l[b_i, t_idx])),
                })
            sample_trial_rows.append({
                'model': model_name,
                'subject': s0,
                'seed': sd0,
                'trial_index': int(t_idx),
                'trial_uid': uid_val,
                'true_label': y_val,
                'block_number': 'native_main',
                'module': 'native_classifier',
                'gap_z0': round(float(main_l[t_idx, 0]), 4),
                'gap_z1': round(float(main_l[t_idx, 1]), 4),
                'gap_pred': int(np.argmax(main_l[t_idx])),
                'flatten_z0': round(float(main_l[t_idx, 0]), 4),
                'flatten_z1': round(float(main_l[t_idx, 1]), 4),
                'flatten_pred': int(np.argmax(main_l[t_idx])),
            })

    def write_csv(path: Path, rows: list[dict]) -> None:
        if not rows:
            return
        with require_report_output(path).open('w', newline='') as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(rep_dir / 'block_scores_summary.csv', score_rows)
    write_csv(rep_dir / 'block_logits_summary.csv', logit_rows)
    write_csv(rep_dir / 'sample_trial_logits.csv', sample_trial_rows)

    # Build Markdown report
    lines = [
        '# All-Block Detached Linear Probing: MIRepNet (6), CBraMod (12), NeuroGPT (6)',
        '',
        f'- **Dataset**: `{dataset}` (broadband 4s @ 250 Hz, 30% calibration / 70% test, `fewshot_fixed` protocol)',
        f'- **Subjects**: `{list(subjects)}` (n={len(subjects)}), **Seeds**: `{list(seeds)}` (total `{len(TEACHERS) * len(subjects) * len(seeds)}` runs)',
        '- **Backbone Parity**: `0` prediction mismatches across all 81 runs against frozen retained CE teacher references.',
        '- **Raw Per-Trial Logits Archive**: `/data1/llx/BigSmallcollab/results/diagnostics/teacher_all_blocks_probe_v1/BNCI2014001/*_logits.npz`',
        '',
    ]

    for model_name in TEACHERS:
        me = summary_models[model_name]
        nm = me['native_main']
        lines += [
            f'## {model_name.upper()} ({me["num_blocks"]} Blocks; GAP dim={me["gap_dim"]}, Flatten dim={me["flat_dim"]})',
            '',
            f'- **Native Main Classifier**: Acc = **{nm["accuracy"]:.2f}%** '
            f'(666: {nm["seed_means"].get(666, 0):.2f}%, 667: {nm["seed_means"].get(667, 0):.2f}%, 668: {nm["seed_means"].get(668, 0):.2f}%), '
            f'NLL = {nm["nll"]:.4f}, True-Margin = {nm["mean_true_margin"]:+.4f}, '
            f'Mean Logits (y=0) = `[{nm["y0_mean_logits"][0]:+.3f}, {nm["y0_mean_logits"][1]:+.3f}]`, '
            f'Mean Logits (y=1) = `[{nm["y1_mean_logits"][0]:+.3f}, {nm["y1_mean_logits"][1]:+.3f}]`',
            '',
            '| Block | Module | GAP Acc (%) | Flatten Acc (%) | GAP True-Margin | Flatten True-Margin | GAP Mean Logits (y=0 / y=1) | Flatten Mean Logits (y=0 / y=1) | Agree w/ Main (GAP / Flat %) |',
            '|---:|---|---:|---:|---:|---:|---|---|---|',
        ]
        for b_idx in range(me['num_blocks']):
            gb = me['gap_blocks'][b_idx]
            fb = me['flatten_blocks'][b_idx]
            g_y01 = f'[{gb["y0_mean_logits"][0]:+.2f},{gb["y0_mean_logits"][1]:+.2f}] / [{gb["y1_mean_logits"][0]:+.2f},{gb["y1_mean_logits"][1]:+.2f}]'
            f_y01 = f'[{fb["y0_mean_logits"][0]:+.2f},{fb["y0_mean_logits"][1]:+.2f}] / [{fb["y1_mean_logits"][0]:+.2f},{fb["y1_mean_logits"][1]:+.2f}]'
            lines.append(
                f'| {b_idx + 1} | `{gb["module"]}` | **{gb["accuracy"]:.2f}** | **{fb["accuracy"]:.2f}** | '
                f'{gb["mean_true_margin"]:+.3f} | {fb["mean_true_margin"]:+.3f} | '
                f'`{g_y01}` | `{f_y01}` | {gb["agree_with_main_pct"]:.1f} / {fb["agree_with_main_pct"]:.1f} |'
            )
        lines.append('')

    require_report_output(rep_dir / 'report.md').write_text('\n'.join(lines) + '\n')
    require_report_output(rep_dir / 'summary.json').write_text(
        json.dumps(
            {
                'dataset': dataset,
                'subjects': list(subjects),
                'seeds': list(seeds),
                'total_runs': len(records),
                'all_runs_zero_ce_parity_mismatch': True,
                'external_logits_dir': str(ext_root),
                'models': summary_models,
            },
            indent=2,
        )
        + '\n'
    )
    print(f'[REPORT] Exported full summary to {rep_dir}', flush=True)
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
        raise ValueError(f'workers must be between 1 and 4 per server redline, got {workers}')
    if poll_seconds < 10.0:
        raise ValueError(f'poll_seconds must be >= 10s per server redline, got {poll_seconds}')

    ext_root = external_dir(dataset)
    ext_root.mkdir(parents=True, exist_ok=True)
    log_dir = ext_root / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)

    pending: list[tuple[str, int, int]] = []
    # Put cbramod & neurogpt & mirepnet interleaved or ordered so GPUs stay balanced
    for sd in seeds:
        for s in subjects:
            for model_name in TEACHERS:
                stem = f'{model_name}_s{s}_seed{sd}'
                if not overwrite and (ext_root / f'{stem}.json').is_file() and (ext_root / f'{stem}_logits.npz').is_file():
                    continue
                pending.append((model_name, int(s), int(sd)))

    print(f'[QUEUE] Pending jobs: {len(pending)} (workers={workers}, poll={poll_seconds}s)', flush=True)
    running: list[dict] = []
    failures: list[str] = []

    while pending or running:
        # Reap finished workers
        still_running: list[dict] = []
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
                    print(f'[COMPLETE] {tag} (remaining pending={len(pending)}, active={len(still_running)})', flush=True)
        running = still_running

        # Dispatch new jobs up to workers limit
        if pending and len(running) < workers:
            avail_gpus = query_available_gpus(min_free_mib=8192, max_util=75)
            in_use = [r['gpu'] for r in running]
            # Prefer GPUs not currently occupied by our own workers first
            ordered_gpus = [g for g in avail_gpus if g not in in_use] + [g for g in avail_gpus if g in in_use]
            while pending and len(running) < workers and ordered_gpus:
                gpu = ordered_gpus.pop(0)
                model_name, s, sd = pending.pop(0)
                stem = f'{model_name}_s{s}_seed{sd}'
                log_path = log_dir / f'{stem}.log'
                log_fp = log_path.open('w')
                cmd = [
                    'nice', '-n', '10',
                    sys.executable, '-u', '-B', '-m', 'diagnostics.teacher_all_blocks_probe',
                    '--mode', 'worker',
                    '--model', model_name,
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
                repo_root = str(Path(__file__).resolve().parents[1])
                env['PYTHONPATH'] = repo_root
                proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT, env=env, cwd=repo_root)
                running.append({
                    'proc': proc, 'gpu': gpu, 'model': model_name, 'subject': s, 'seed': sd,
                    'log_fp': log_fp, 'log_path': log_path,
                })
                print(f'[LAUNCH] {stem} on cuda:{gpu} (pid={proc.pid})', flush=True)

        if pending or running:
            time.sleep(poll_seconds)

    if failures:
        raise RuntimeError('Some worker jobs failed:\n' + '\n'.join(failures))

    aggregate_and_export_report(dataset, subjects, seeds, out_name)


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
    ap.add_argument('--out-name', default='teacher_all_blocks_probe_v1')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    if args.mode == 'worker':
        run_single_job(
            model_name=args.model,
            dataset=args.dataset,
            subject=args.subject,
            seed=args.seed,
            gpu=args.gpu,
            overwrite=args.overwrite,
        )
    elif args.mode == 'report':
        aggregate_and_export_report(args.dataset, args.subjects, args.seeds, args.out_name)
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
