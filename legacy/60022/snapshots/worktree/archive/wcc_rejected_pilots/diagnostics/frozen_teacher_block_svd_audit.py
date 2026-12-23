"""Frozen pretrained BNCI2014001 block SVD audit; no backbone optimization.

Run: nice -n 10 <mirepnet-python> -B -m diagnostics.frozen_teacher_block_svd_audit
Only fit_* functions estimate parameters, and none accepts test data. Raw block
features, bases and probe weights are ephemeral; provenance/predictions are external.
"""
from __future__ import annotations

import os

THREAD_KEYS = (
    'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
    'OMP_THREAD_LIMIT', 'NUMEXPR_MAX_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS',
)
for _key in THREAD_KEYS:
    os.environ[_key] = '1'

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
from scipy.linalg import svd
from scipy.stats import t as student_t
import torch
from threadpoolctl import threadpool_info, threadpool_limits

import config
from diagnostics.frozen_fm_identity_audit import build_frozen, model_state_hash
from diagnostics.teacher_all_blocks_probe import (
    BLOCK_COUNTS, SEEDS, SUBJECTS_001, TEACHERS, extract_gap_and_flat, get_block_modules,
)
from diagnostics.teacher_block_similarity_audit import (
    direct_cosine_matrix, feature_stats_from_matrix, format_md_matrix,
    unbiased_linear_cka_matrix,
)
from experiments.bidir import fixed_fewshot as fixed
from experiments.storage import (
    PROJECT_DATA_ROOT, REPORTS_ROOT, require_external_output, require_report_output,
)

EXPERIMENT = 'frozen_teacher_block_svd_audit_v1'
DATASET = 'BNCI2014001'
ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = PROJECT_DATA_ROOT / 'results/diagnostics' / EXPERIMENT
REPORT = REPORTS_ROOT / EXPERIMENT
CEVR_RANKS = (4, 8, 12, 16, 24, 32, 48, 64)
RAW_RANKS = (4, 8, 16, 32, 64)
WHITE_RANKS = (16, 32)
ALPHA = 1.0
WHITEN_EPS = 1e-6


def matrix(x):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all():
        raise ValueError('expected a nonempty finite feature matrix')
    return a


@dataclass(frozen=True)
class Normalizer:
    mu_cal: np.ndarray
    rms_cal: float

    def transform(self, x):
        a = matrix(x)
        if a.shape[1] != self.mu_cal.shape[1]:
            raise ValueError('feature dimension mismatch')
        return (a - self.mu_cal) / self.rms_cal


def fit_normalizer(x_cal):
    x = matrix(x_cal)
    mu = x.mean(axis=0, keepdims=True)
    rms = float(np.sqrt(np.mean(np.sum((x - mu) ** 2, axis=1))))
    if not np.isfinite(rms) or rms <= 0:
        raise ValueError('zero calibration variance')
    return Normalizer(mu, rms)


@dataclass(frozen=True)
class CalibrationSVD:
    normalizer: Normalizer
    S: np.ndarray
    V: np.ndarray
    n_cal: int

    @property
    def rank(self):
        return len(self.S)

    def project(self, x, rank, whitened=False):
        r = min(int(rank), self.rank)
        if r < 1:
            raise ValueError('positive rank required')
        scores = self.normalizer.transform(x) @ self.V[:, :r]
        if whitened:
            scores = scores / (self.S[:r] / np.sqrt(self.n_cal) + WHITEN_EPS)
        return scores


def fit_calibration_svd(x_cal):
    """Thin float64 SVD, centered/scalar-RMS scaled using calibration alone."""
    normalizer = fit_normalizer(x_cal)
    x = normalizer.transform(x_cal)
    _, s, vt = svd(x, full_matrices=False, check_finite=True, lapack_driver='gesdd')
    tol = max(x.shape) * np.finfo(np.float64).eps * s[0]
    rank = int(np.count_nonzero(s > tol))
    if rank == 0:
        raise ValueError('zero calibration rank')
    return CalibrationSVD(normalizer, s[:rank].copy(), vt[:rank].T.copy(), len(x))


def spectrum_summary(x_cal, space):
    # Reuse the fine-tuned audit's exact variance-entropy convention exp H(p),
    # where p_j = S_j^2 / sum S^2 (not entropy of normalized singular values).
    stats = feature_stats_from_matrix(x_cal)
    energy = space.S ** 2
    cumulative = np.clip(np.cumsum(energy) / energy.sum(), 0., 1.)
    cumulative[-1] = 1.
    cevr = {f'cevr_{r}': float(cumulative[min(r, space.rank) - 1]) for r in CEVR_RANKS}
    ranks = {f'r{int(100 * q)}': int(np.searchsorted(cumulative, q) + 1) for q in (.8, .9, .95)}
    return dict(n_cal=space.n_cal, flat_dim=int(np.shape(x_cal)[1]), rank=space.rank,
                rms_cal=space.normalizer.rms_cal, **stats, **cevr, **ranks)


@dataclass(frozen=True)
class Ridge:
    weights: np.ndarray
    intercept: np.ndarray
    classes: np.ndarray
    solver: str

    def logits(self, x):
        result = matrix(x) @ self.weights + self.intercept
        if not np.isfinite(result).all():
            raise ValueError('nonfinite probe logits')
        return result

    def predict(self, x):
        return self.classes[self.logits(x).argmax(axis=1)]


def fit_ridge(x_cal, y_cal, alpha=ALPHA):
    """Exact float64 primal/dual solve, one-hot targets, unpenalized intercept.

    Callers supply calibration-centered features. Centering again here also
    makes this function correct for arbitrary caller features (incl. whitening).
    No iterative solver, per-coordinate feature standardization, or tuning.
    """
    x = matrix(x_cal)
    y = np.asarray(y_cal)
    if y.shape != (len(x),) or not np.isfinite(y).all() or alpha <= 0:
        raise ValueError('invalid labels or ridge alpha')
    classes = np.unique(y)
    if len(classes) < 2:
        raise ValueError('at least two calibration classes required')
    target = (y[:, None] == classes[None, :]).astype(np.float64)
    xmean, ymean = x.mean(axis=0), target.mean(axis=0)
    xc, yc = x - xmean, target - ymean
    if x.shape[1] <= x.shape[0]:
        w = np.linalg.solve(xc.T @ xc + alpha * np.eye(x.shape[1]), xc.T @ yc)
        solver = 'primal_float64'
    else:
        w = xc.T @ np.linalg.solve(xc @ xc.T + alpha * np.eye(len(x)), yc)
        solver = 'dual_float64'
    if not np.isfinite(w).all():
        raise ValueError('nonfinite ridge weights')
    return Ridge(w, ymean - xmean @ w, classes, solver)


@dataclass(frozen=True)
class FittedBlock:
    space: CalibrationSVD
    gap_normalizer: Normalizer
    probes: dict

    def fingerprint(self):
        """Includes all fitted arrays; prediction must leave this bitwise stable."""
        arrays = dict(mu_cal=self.space.normalizer.mu_cal,
                      rms_cal=np.array(self.space.normalizer.rms_cal),
                      V=self.space.V, S=self.space.S,
                      gap_mu=self.gap_normalizer.mu_cal,
                      gap_rms=np.array(self.gap_normalizer.rms_cal))
        for name, (_, _, ridge) in self.probes.items():
            arrays[name + '_weights'] = ridge.weights
            arrays[name + '_intercept'] = ridge.intercept
            arrays[name + '_classes'] = ridge.classes
        return {key: fixed.array_sha(value) for key, value in arrays.items()}

    def evaluate(self, flat_test, gap_test):
        logits = {}
        normalized = self.space.normalizer.transform(flat_test)
        pc_scores = normalized @ self.space.V
        for name, (rank, whitened, ridge) in self.probes.items():
            if name == 'GAP':
                x = self.gap_normalizer.transform(gap_test)
            elif rank is None:
                x = normalized
            else:
                x = pc_scores[:, :rank]
                if whitened:
                    x = x / (self.space.S[:rank] / np.sqrt(self.space.n_cal) + WHITEN_EPS)
            logits[name] = ridge.logits(x)
        return logits


def fit_block_calibration(flat_cal, gap_cal, y_cal):
    space = fit_calibration_svd(flat_cal)
    gap_norm = fit_normalizer(gap_cal)
    normalized = space.normalizer.transform(flat_cal)
    pc_scores = normalized @ space.V
    probes = {'Full-Flatten': (None, False, fit_ridge(normalized, y_cal)),
              'GAP': (None, False, fit_ridge(gap_norm.transform(gap_cal), y_cal))}
    for ranks, whitened in ((RAW_RANKS, False), (WHITE_RANKS, True)):
        for r in ranks:
            name = f'SVD-{r}' + (' (whitened)' if whitened else ' (raw scores)')
            rank = min(r, space.rank)
            x = pc_scores[:, :rank]
            if whitened:
                x = x / (space.S[:rank] / np.sqrt(space.n_cal) + WHITEN_EPS)
            probes[name] = (rank, whitened, fit_ridge(x, y_cal))
    probes['SVD-full-rank'] = (space.rank, False,
                             fit_ridge(pc_scores, y_cal))
    return FittedBlock(space, gap_norm, probes)


def scores(y, pred):
    y = np.asarray(y)
    return dict(accuracy=float(100 * np.mean(pred == y)),
                balanced_accuracy=float(100 * np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)])))


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def implementation_hashes():
    paths = [Path(__file__), ROOT / 'tests/test_frozen_teacher_block_svd_audit.py',
             fixed.PROTOCOL, ROOT / 'config.py', ROOT / 'data/loso_source.py',
             ROOT / 'data/preproc.py', ROOT / 'data/channels.py', ROOT / 'data/split.py',
             ROOT / 'configs/datasets/BNCI2014001.yaml',
             ROOT / 'diagnostics/frozen_fm_identity_audit.py',
             ROOT / 'diagnostics/teacher_all_blocks_probe.py',
             ROOT / 'diagnostics/teacher_block_similarity_audit.py', Path(fixed.__file__),
             ROOT / 'experiments/bidir/run_mirepnet_fewshot_8_30.py',
             ROOT / 'experiments/distill/run_fewshot_structure_kd.py', ROOT / 'experiments/storage.py']
    for name in TEACHERS:
        paths += sorted((ROOT / 'models' / name).glob('*.py'))
        paths.append(ROOT / f'configs/models/{name}.yaml')
    return {str(p.relative_to(ROOT)): fixed.sha(p) for p in paths}


def verify_official_encoder(name, model, model_evidence):
    """Verify tensor equality, not just a successfully constructed model."""
    checkpoint = torch.load(model_evidence['checkpoint'], map_location='cpu', weights_only=False)
    if name == 'mirepnet':
        pairs = [(k, v) for k, v in model.state_dict().items() if k.startswith(('embedding.', 'transformer.'))]
        source = checkpoint
    elif name == 'cbramod':
        pairs = list(model.backbone.state_dict().items())  # proj_out was removed by the native loader
        source = checkpoint
    else:
        from models.neurogpt.neurogpt import _checkpoint_state
        source, _ = _checkpoint_state(checkpoint)
        pairs = list(model.encoder.state_dict().items())
    bad = [k for k, v in pairs if k not in source or not torch.equal(v.cpu(), source[k])]
    if bad or not pairs:
        raise RuntimeError(f'official frozen encoder mismatch: {name} {bad[:8]}')
    return dict(verified_encoder_tensors=len(pairs), mismatched_encoder_tensors=0)


def extract_blocks(adapter, model, name, x, device, batch_size):
    if any(mod.training for mod in model.modules()) or any(p.requires_grad for p in model.parameters()):
        raise RuntimeError('frozen eval mode required')
    block_names, modules = get_block_modules(model, name)
    captured = {}
    gap_parts, flat_parts = [[] for _ in modules], [[] for _ in modules]

    def hook(index):
        def capture(_module, _inputs, output):
            if torch.is_grad_enabled() or output.requires_grad or not torch.isfinite(output).all():
                raise RuntimeError('gradient or nonfinite block feature')
            captured[index] = output.detach()
        return capture

    handles = [mod.register_forward_hook(hook(i)) for i, mod in enumerate(modules)]
    try:
        with torch.no_grad():
            for chunk in x.split(batch_size):
                adapter.forward(model, chunk.to(device))
                if len(captured) != len(modules):
                    raise RuntimeError('missing block captures')
                for i in range(len(modules)):
                    gap, flat = extract_gap_and_flat(captured[i], name, len(chunk))
                    gap_parts[i].append(gap.cpu().numpy().copy())
                    flat_parts[i].append(flat.cpu().numpy().copy())
                captured.clear()
    finally:
        for handle in handles:
            handle.remove()
    gaps = [np.concatenate(chunks) for chunks in gap_parts]
    flats = [np.concatenate(chunks) for chunks in flat_parts]
    for x in gaps + flats:
        matrix(x)
    return block_names, gaps, flats


def select_device():
    """One sequential inference process, selected with the shared resource policy."""
    from experiments.bidir.gpu_dispatch import eligible_gpus, settings, snapshot
    from experiments.bidir.queue_nine_tuning import RESOURCE_LOCK, workers
    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise RuntimeError('launch with nice -n 10')
    policy = settings()
    RESOURCE_LOCK.parent.mkdir(parents=True, exist_ok=True)
    while True:
        with RESOURCE_LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            active, records = workers(), snapshot()
            choices = eligible_gpus(records, active, policy)
            if len(active) < 10 and choices:
                chosen = choices[0]
                device = torch.device(f"cuda:{chosen['gpu']}")
                torch.cuda.set_device(device)
                # Register CUDA while holding the dispatch lock, before any next assignment.
                torch.empty(1, device=device)
                torch.cuda.synchronize(device)
                return device, dict(policy=policy, snapshot=records, selected=chosen,
                                    shared_workers=len(active), nice=os.getpriority(os.PRIO_PROCESS, 0))
        print('Waiting for shared GPU/worker budget', flush=True)
        time.sleep(10)


def run_unit(name, subject, seed, adapter, model, device, batch_size, base_identity):
    started = time.monotonic()
    source, split, cal_uids, test_uids = fixed.data_for(DATASET, subject, seed, base_identity['protocol'])
    expected_source = Path('/data1/llx/BNCI2014001/wide_fre_band').resolve()
    if source.source_path.resolve() != expected_source:
        raise RuntimeError('noncanonical broadband source')
    if len(cal_uids) != len(set(cal_uids)) or len(test_uids) != len(set(test_uids)) or set(cal_uids) & set(test_uids):
        raise RuntimeError('duplicate/overlapping trials')
    x_cal, x_test, preprocessing = fixed.prepare_input(name, DATASET, split, adapter)
    if name == 'mirepnet' and preprocessing['fit_trials'] != 'calibration_only':
        raise RuntimeError('EA must fit calibration only')
    before = model_state_hash(model)
    block_names, gap_cal, flat_cal = extract_blocks(adapter, model, name, x_cal, device, batch_size)
    # All transforms and classifiers are fitted before test feature extraction.
    fitted = [fit_block_calibration(fc, gc, split['y_cal']) for fc, gc in zip(flat_cal, gap_cal)]
    fit_hashes = [item.fingerprint() for item in fitted]
    _, gap_test, flat_test = extract_blocks(adapter, model, name, x_test, device, batch_size)
    grams = [matrix(x) @ matrix(x).T for x in flat_cal]
    cka, cosine = unbiased_linear_cka_matrix(grams), direct_cosine_matrix(flat_cal)
    spectra, probes, predictions, max_error = [], [], {}, 0.
    for i, fit in enumerate(fitted):
        spectra.append(dict(block=i + 1, module=block_names[i], **spectrum_summary(flat_cal[i], fit.space)))
        logits = fit.evaluate(flat_test[i], gap_test[i])
        error = float(np.max(np.abs(logits['Full-Flatten'] - logits['SVD-full-rank'])))
        if error >= 1e-10 or fit.fingerprint() != fit_hashes[i]:
            raise RuntimeError(f'full-rank equivalence or fitted-state mutation at B{i+1}: {error}')
        max_error = max(max_error, error)
        full_pred = fit.probes['Full-Flatten'][2].classes[logits['Full-Flatten'].argmax(axis=1)]
        for method, values in logits.items():
            if method == 'SVD-full-rank':
                continue
            rank, whitened, ridge = fit.probes[method]
            pred = ridge.classes[values.argmax(axis=1)]
            agreement = float(np.mean(pred == full_pred) * 100.)
            probes.append(dict(block=i + 1, method=method, actual_rank=rank, whitened=whitened,
                               solver=ridge.solver, **scores(split['y_test'], pred),
                               pred_agree_full_pct=agreement))
            predictions[f'B{i+1}_{method}'] = pred
    after = model_state_hash(model)
    if before != after or any(mod.training for mod in model.modules()):
        raise RuntimeError('frozen model mutated')
    path = require_external_output(EXTERNAL / f'{name}_s{subject}_seed{seed}.json')
    prediction_path = require_external_output(path.with_suffix('.predictions.npz'))
    with prediction_path.with_suffix('.tmp').open('wb') as stream:
        np.savez_compressed(stream, y_test=split['y_test'], test_uids=np.asarray(test_uids), **predictions)
    prediction_path.with_suffix('.tmp').replace(prediction_path)
    payload = dict(experiment=EXPERIMENT, teacher=name, subject=subject, seed=seed, status='complete',
                   identity=base_identity, source=dict(path=str(source.source_path),
                   manifest_sha256=source.source_manifest_sha256, class_mapping=source.class_mapping),
                   cal_uids=cal_uids, test_uids=test_uids, n_cal=len(cal_uids), n_test=len(test_uids),
                   preprocessing=preprocessing, feature_fit_scope='calibration_only',
                   feature_nonfinite_count=0, errors=0, frozen_eval_no_grad=True,
                   state_sha256_before=before, state_sha256_after=after,
                   fit_fingerprints=fit_hashes, max_full_rank_logit_error=max_error,
                   singular_values_normalized=[item.space.S.tolist() for item in fitted],
                   cka_flat_unbiased=cka.tolist(), cos_flat=cosine.tolist(),
                   spectra=spectra, probes=probes, predictions_file=str(prediction_path),
                   predictions_sha256=fixed.sha(prediction_path), wall_seconds=time.monotonic() - started)
    atomic_json(path, payload)
    print(f'DONE {name} s{subject} seed{seed} {payload["wall_seconds"]:.2f}s '
          f'full-rank-error={max_error:.2g}', flush=True)
    return payload


def describe(values):
    """Seed-average within each subject, then uncertainty across nine subjects."""
    a = np.asarray(values, dtype=np.float64).reshape(len(SUBJECTS_001), len(SEEDS))
    per_subject = a.mean(axis=1)
    mean = float(per_subject.mean())
    sd = float(per_subject.std(ddof=1))
    half = float(student_t.ppf(.975, len(per_subject) - 1) * sd / np.sqrt(len(per_subject)))
    return dict(mean=mean, subject_sd=sd, ci95_low=mean - half, ci95_high=mean + half,
                min_seed_mean=float(a.mean(axis=0).min()), max_seed_mean=float(a.mean(axis=0).max()),
                per_subject_seed_mean=per_subject.tolist())


def write_csv(name, rows):
    path = require_report_output(REPORT / name)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_reports(records, resource, wall_seconds):
    expected = {(n, s, sd) for n in TEACHERS for s in SUBJECTS_001 for sd in SEEDS}
    observed = {(r['teacher'], r['subject'], r['seed']) for r in records}
    if len(records) != 81 or observed != expected or any(r['status'] != 'complete' for r in records):
        raise RuntimeError('incomplete or duplicate audit inventory')
    report_dir = require_report_output(REPORT / 'summary.json').parent
    report_dir.mkdir(parents=True, exist_ok=True)
    previous_path = REPORTS_ROOT / 'teacher_block_similarity_v1/summary.json'
    previous = json.loads(previous_path.read_text()) if previous_path.exists() else {}
    summary = dict(experiment=EXPERIMENT, dataset=DATASET, subjects=list(SUBJECTS_001), seeds=list(SEEDS),
                   completed_runs=81, expected_runs=81, feature_nonfinite_count=0, errors=0,
                   max_full_rank_logit_error=max(r['max_full_rank_logit_error'] for r in records),
                   alpha=ALPHA, whitening_epsilon=WHITEN_EPS, resource=resource,
                   aggregation='equal subjects within seed then equal seeds; uncertainty: seed-averaged subjects, t CI n=9',
                   feature_fit_scope='calibration_only', wall_seconds=wall_seconds,
                   fine_tuned_reference=str(previous_path) if previous else None,
                   fine_tuned_reference_sha256=fixed.sha(previous_path) if previous else None,
                   comparison_caveat='Frozen statistics use calibration; existing fine-tuned statistics use outer test, different N. Not a paired causal fine-tuning estimate.',
                   runs=[dict(teacher=r['teacher'], subject=r['subject'], seed=r['seed'],
                              provenance=str(EXTERNAL / f"{r['teacher']}_s{r['subject']}_seed{r['seed']}.json")) for r in records],
                   teachers={})
    lines = ['# Frozen pretrained teacher block SVD audit', '',
             '81/81 completed: 9 subjects (0–8) × seeds 666/667/668 × three teachers. '
             'BNCI2014001 binary task; verified broadband source; fixed stratified 30% calibration / 70% test.', '',
             'Backbones stay frozen in eval/no_grad; official encoder tensor equality and unchanged model hashes verified. '
             'MIRepNet uses 8–30 Hz filtering and calibration-only EA. Native CBraMod uses no EA; NeuroGPT uses per-trial z-scoring and the official 22-channel map.', '',
             'All centering, scalar RMS, SVD bases, whitening and exact float64 Ridge (alpha=1, one-hot targets, '
             'unpenalized intercept) fit calibration only. RMS = sqrt(mean squared centered sample L2 norm). '
             'Raw PC scores preserve singular-value scaling; whitened scores divide by S/sqrt(N_cal)+1e-6. '
             'Requested ranks cap at numerical calibration rank. CEVR and exp H use squared singular values. '
             'Similarity and spectra use calibration Flatten only; direct cosine is uncentered per-trial cosine.', '',
             'Metrics are Accuracy (%) / Balanced Accuracy (%); aggregate: equal subjects within seed, then equal seeds. '
             'Paired deltas and 95% t intervals use nine subject means after averaging seeds; seeds are correlated splits. '
             'The outer-test tables are final descriptive evaluation, with all ranks fixed in advance: no block/rank selection '
             'or architecture retention decision is made from test scores. Future choices require internal calibration validation.', '',
             f'Zero nonfinite block features/errors. Maximum full-rank SVD vs Full-Flatten test-logit difference: '
             f'{summary["max_full_rank_logit_error"]:.3g}. Raw features/bases/weights were not saved. '
             f'External provenance and predictions: `{EXTERNAL}`.', '']
    matrix_rows, spectrum_rows, probe_rows, comparison_rows = [], [], [], []
    for name in TEACHERS:
        runs = sorted([r for r in records if r['teacher'] == name], key=lambda r: (r['subject'], r['seed']))
        n = BLOCK_COUNTS[name]
        cka = np.mean([r['cka_flat_unbiased'] for r in runs], axis=0)
        cos = np.mean([r['cos_flat'] for r in runs], axis=0)
        first, strided = [1, 2, 3, 4], ([1, 2, 4, 6] if n == 6 else [1, 4, 8, 12])
        def offdiag(blocks, mat):
            return float(np.mean([mat[a-1, b-1] for a in blocks for b in blocks if a != b]))
        sets = {label: dict(blocks=blocks, mean_offdiag_cka=offdiag(blocks, cka),
                            mean_offdiag_cosine=offdiag(blocks, cos))
                for label, blocks in (('first_four', first), ('strided_four', strided))}
        teacher_summary = dict(num_blocks=n, cka_flat_unbiased=cka.tolist(), cos_flat=cos.tolist(),
                               block_sets=sets, blocks=[])
        summary['teachers'][name] = teacher_summary
        for i in range(n):
            for j in range(n):
                matrix_rows.append(dict(teacher=name, block_i=i+1, block_j=j+1,
                                        unbiased_cka_flatten=float(cka[i, j]), direct_cosine_flatten=float(cos[i, j])))
        lines += [f'## {name}', '', 'Unbiased Linear CKA (calibration Flatten; negative estimates are valid):', '']
        lines += format_md_matrix(cka, 3) + ['', 'Direct Residual Cosine:', ''] + format_md_matrix(cos, 3) + ['']
        for label, value in sets.items():
            lines += [f'{label} {value["blocks"]}: off-diagonal mean CKA={value["mean_offdiag_cka"]:.4f}, '
                      f'cosine={value["mean_offdiag_cosine"]:.4f}.']
        lines += ['', 'Lower similarity identifies candidate diversity, not demonstrated complementary task information.', '',
                  '| Block | L2 | exp H | PR | Top-1 | CEVR16 | CEVR32 | r80 | r90 | r95 |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for b in range(n):
            spec = {k: float(np.mean([r['spectra'][b][k] for r in runs]))
                    for k in runs[0]['spectra'][b] if k not in ('block', 'module')}
            spectrum_rows.append(dict(teacher=name, block=b+1, **spec))
            block = dict(block=b+1, spectrum=spec, probes={})
            teacher_summary['blocks'].append(block)
            lines += [f'| B{b+1} | {spec["mean_l2_norm"]:.2f} | {spec["effective_rank"]:.2f} | '
                      f'{spec["participation_ratio"]:.2f} | {spec["top1_var_frac"]:.3f} | '
                      f'{spec["cevr_16"]:.3f} | {spec["cevr_32"]:.3f} | '
                      f'{spec["r80"]:.1f} | {spec["r90"]:.1f} | {spec["r95"]:.1f} |']
            selected = [[p for p in r['probes'] if p['block'] == b+1] for r in runs]
            for index, p in enumerate(selected[0]):
                method = p['method']
                result = {metric: describe([items[index][metric] for items in selected])
                          for metric in ('accuracy', 'balanced_accuracy', 'pred_agree_full_pct')}
                for metric in ('accuracy', 'balanced_accuracy'):
                    deltas = [items[index][metric] - next(x[metric] for x in items if x['method'] == 'Full-Flatten')
                              for items in selected]
                    result['paired_delta_full_' + metric] = describe(deltas)
                result['actual_rank_min'] = min(items[index]['actual_rank'] or 0 for items in selected)
                result['actual_rank_max'] = max(items[index]['actual_rank'] or 0 for items in selected)
                block['probes'][method] = result
                row = dict(teacher=name, block=b+1, method=method,
                           actual_rank_min=result['actual_rank_min'], actual_rank_max=result['actual_rank_max'])
                for metric in ('accuracy', 'balanced_accuracy', 'pred_agree_full_pct',
                               'paired_delta_full_accuracy', 'paired_delta_full_balanced_accuracy'):
                    row.update({f'{metric}_{k}': v for k, v in result[metric].items() if k != 'per_subject_seed_mean'})
                probe_rows.append(row)
        lines += ['', 'All fixed probes (Accuracy / Balanced Accuracy %, agreement with Full-Flatten %; '
                  'delta is paired Accuracy pp with 95% subject interval):', '',
                  '| Block | Probe | Acc | BAcc | Agree | Δ Full [95% CI] |', '|---|---|---:|---:|---:|---:|']
        for block in teacher_summary['blocks']:
            for method, result in block['probes'].items():
                delta = result['paired_delta_full_accuracy']
                lines += [f'| B{block["block"]} | {method} | {result["accuracy"]["mean"]:.2f} | '
                          f'{result["balanced_accuracy"]["mean"]:.2f} | {result["pred_agree_full_pct"]["mean"]:.2f} | '
                          f'{delta["mean"]:+.2f} [{delta["ci95_low"]:+.2f}, {delta["ci95_high"]:+.2f}] |']
        # Per-teacher summary across blocks is descriptive, never a winning-block selection.
        def blockmean(method, metric='accuracy'):
            return float(np.mean([b['probes'][method][metric]['mean'] for b in teacher_summary['blocks']]))
        teacher_summary['all_block_mean_accuracy'] = {method: blockmean(method) for method in teacher_summary['blocks'][0]['probes']}
        lines += ['', 'Across all blocks (equal block weights; descriptive): ' + ', '.join(
            f'{method} {value:.2f}%' for method, value in teacher_summary['all_block_mean_accuracy'].items()) + '.', '',
            'High CEVR does not certify label-signal retention. Raw/whitened differences also change Ridge geometry '
            'and effective per-PC regularization; any improvement is not proof that background EEG was removed.', '']
        if name in previous:
            old = previous[name]
            pairs = [(1, 4), (1, n)] + ([(3, 12)] if n == 12 else [])
            for a, b in pairs:
                comparison_rows.append(dict(teacher=name, metric=f'CKA B{a}/B{b}', frozen=float(cka[a-1, b-1]),
                                            fine_tuned=float(old['cka_flat_unbiased'][a-1][b-1])))
            for b in (1, n):
                comparison_rows.append(dict(teacher=name, metric=f'exp H B{b}',
                                            frozen=teacher_summary['blocks'][b-1]['spectrum']['effective_rank'],
                                            fine_tuned=old['block_profile'][b-1]['effective_rank']))
            comparison_rows.append(dict(teacher=name, metric='L2 Last/B1 (ratio of aggregate means)',
                                        frozen=teacher_summary['blocks'][-1]['spectrum']['mean_l2_norm'] / teacher_summary['blocks'][0]['spectrum']['mean_l2_norm'],
                                        fine_tuned=old['block_profile'][-1]['mean_l2_norm'] / old['block_profile'][0]['mean_l2_norm']))
    if comparison_rows:
        summary['frozen_vs_fine_tuned'] = comparison_rows
        lines += ['## Frozen vs. Fine-Tuned (descriptive)', '', summary['comparison_caveat'], '',
                  '| Teacher | Metric | Frozen calibration | Fine-tuned test | Difference |', '|---|---|---:|---:|---:|---:|']
        for row in comparison_rows:
            row['difference'] = row['frozen'] - row['fine_tuned']
            lines += [f'| {row["teacher"]} | {row["metric"]} | {row["frozen"]:.4f} | '
                      f'{row["fine_tuned"]:.4f} | {row["difference"]:+.4f} |']
        lines += ['', f'Reference: `{previous_path}`. Different feature samples and sample counts especially affect effective rank; '
                  'a calibration-matched fine-tuned extraction would be needed to isolate training effects.']
    lines += ['', f'Compute: {wall_seconds:.1f}s wall time, one sequential GPU process, numerical CPU threads=1, '
              f'PyTorch intra/inter-op=1, DataLoader workers=0, nice={resource["nice"]}.', '',
              'Complete calibration spectra (including CEVR4/8/12/16/24/32/48/64), every probe, paired uncertainty '
              'and per-subject seed means are in the CSV/JSON reports. External JSON records retain exact split UIDs, '
              'all normalized singular values, fitted-array hashes, official-weight and source hashes, and prediction checksums.']
    write_csv('similarity_matrices.csv', matrix_rows)
    write_csv('svd_spectrum_summary.csv', spectrum_rows)
    write_csv('svd_probe_accuracy.csv', probe_rows)
    atomic_json(require_report_output(REPORT / 'summary.json'), summary)
    require_report_output(REPORT / 'report.md').write_text('\n'.join(lines) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('positive batch size required')
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    external = require_external_output(EXTERNAL)
    external.mkdir(parents=True, exist_ok=True)
    with (external / 'audit.lock').open('a') as lock, threadpool_limits(limits=1):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if list(external.glob('*_seed*.json')):
            raise FileExistsError('existing audit results; inspect instead of silently overwriting or reusing')
        protocol = fixed.load_protocol()
        plan = dict(experiment=EXPERIMENT, protocol=protocol, alpha=ALPHA, raw_ranks=RAW_RANKS,
                    white_ranks=WHITE_RANKS, cevr_ranks=CEVR_RANKS, fitting='calibration_only',
                    inference='strictly_frozen_pretrained_eval_no_grad',
                    test_use='fixed final descriptive evaluation only; no selection of blocks, ranks, or architecture',
                    block_sets='first four vs fixed strided four [1,2,4,6] / [1,4,8,12]',
                    created_utc=datetime.now(timezone.utc).isoformat(), code_sha256=implementation_hashes())
        atomic_json(require_external_output(external / 'plan.json'), plan)
        device, resource = select_device()
        resource.update(executable=sys.executable, python=platform.python_version(), torch=torch.__version__,
                        numpy=np.__version__, cpu_environment={key: os.environ[key] for key in THREAD_KEYS},
                        threadpools=threadpool_info(), torch_num_threads=torch.get_num_threads(),
                        torch_num_interop_threads=torch.get_num_interop_threads(), dataloader_workers=0,
                        batch_size=args.batch_size, device=str(device))
        atomic_json(require_external_output(external / 'resource.json'), resource)
        start = time.monotonic()
        records = []
        for name in TEACHERS:
            adapter, model, evidence = build_frozen(name, DATASET, 22, device)
            # Native CBraMod per-set EA would leak; this verified protocol disables it.
            if name == 'cbramod' and adapter._as_bool(adapter.cfg.get('apply_EA', False)):
                raise RuntimeError('CBraMod native EA must be disabled for this protocol')
            evidence.update(verify_official_encoder(name, model, evidence))
            identity = dict(plan=plan, protocol=protocol, model=evidence, backbone_seed=666,
                            note='Official backbone fixed across split seeds; randomly initialized task head is unused by probes')
            for subject in SUBJECTS_001:
                for seed in SEEDS:
                    records.append(run_unit(name, subject, seed, adapter, model, device, args.batch_size, identity))
            del model, adapter
            torch.cuda.empty_cache()
        summary = export_reports(records, resource, time.monotonic() - start)
        print(f'COMPLETE {summary["completed_runs"]}/81; reports: {REPORT}', flush=True)


if __name__ == '__main__':
    main()
