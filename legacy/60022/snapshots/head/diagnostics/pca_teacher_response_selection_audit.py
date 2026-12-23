"""Calibration-only teacher response selection; native CE replay is parity-gated.

Run with nice -n 10 and the mirepnet interpreter. No feature/model caches are
written. Test labels enter only evaluate_unit's final descriptive statistics.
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
import copy
from contextlib import contextmanager
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
from scipy.stats import spearmanr
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_info, threadpool_limits

from diagnostics import frozen_teacher_block_svd_audit as teacher
from experiments.bidir import all45_nocam_vs_kd_protocol as references
from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.storage import (PROJECT_DATA_ROOT, REPORTS_ROOT,
                                 require_external_output, require_report_output)

EXPERIMENT = 'pca_teacher_response_selection_audit_v1'
DATASET = 'BNCI2014001'
STUDENTS, STAGES = ('ifnet', 'eegnet'), ('epoch10', 'epoch100')
SOURCES = ('mirepnet_B1', 'mirepnet_B6', 'cbramod_B1')
RANKS, SEEDS, SUBJECTS = (4, 8, 16), (666, 667, 668), tuple(range(9))
EXTERNAL = PROJECT_DATA_ROOT / 'results/diagnostics' / EXPERIMENT
REPORT = REPORTS_ROOT / EXPERIMENT
T_CRIT = 2.306004


def left_vectors(x_cal, space):
    # The shared helper retains V/S but not U. Repeat its identical LAPACK SVD
    # to retain orthonormal U even for very small singular values (no QR rotation).
    u, s, vt = teacher.svd(space.normalizer.transform(x_cal), full_matrices=False,
                            check_finite=True, lapack_driver='gesdd')
    np.testing.assert_array_equal(s[:space.rank], space.S)
    np.testing.assert_array_equal(vt[:space.rank].T, space.V)
    u = u[:, :space.rank].copy()
    validate_basis(u)
    np.testing.assert_allclose(space.project(x_cal, space.rank), u * space.S,
                               atol=1e-10, rtol=1e-10)
    return u


def validate_basis(u):
    u = teacher.matrix(u)
    if (np.max(np.abs(u.T @ u - np.eye(u.shape[1]))) >= 1e-10 or
            np.max(np.abs(u.mean(axis=0))) >= 1e-10):
        raise ValueError('calibration U must have orthonormal zero-mean columns')
    return u


def response_scores(u_s, u_t):
    u_s, u_t = validate_basis(u_s), validate_basis(u_t)
    if len(u_s) != len(u_t):
        raise ValueError('unaligned calibration rows')
    m = u_s.T @ u_t
    response = np.sum(m * m, axis=1)
    if (response.min() < -1e-12 or response.max() > 1 + 1e-12 or
            abs(response.sum() - np.linalg.norm(m, 'fro') ** 2) >= 1e-12 or
            response.sum() > min(u_s.shape[1], u_t.shape[1]) + 1e-10):
        raise ValueError('response projector identity failed')
    return response


def null_responses(u_s, u_t, seed):
    rng = np.random.default_rng(seed)
    permutations, responses = [], []
    for _ in range(5):
        perm = rng.permutation(len(u_t))
        while np.array_equal(perm, np.arange(len(u_t))):
            perm = rng.permutation(len(u_t))
        permutations.append(perm)
        responses.append(response_scores(u_s, u_t[perm]))
    return np.stack(responses), np.stack(permutations)


def squared_label_correlations(z, labels):
    x = teacher.matrix(z)
    y = np.asarray(labels, dtype=np.float64)
    if y.shape != (len(x),) or not np.isfinite(y).all():
        raise ValueError('invalid labels')
    xc, yc = x - x.mean(axis=0), y - y.mean()
    denominator = np.sum(xc * xc, axis=0) * (yc @ yc)
    if np.any(denominator <= 0):
        raise ValueError('undefined constant PC or label correlation')
    return np.clip((xc.T @ yc) ** 2 / denominator, 0, 1)


def rho(a, b):
    value = float(spearmanr(a, b).statistic)
    if not np.isfinite(value):
        raise ValueError('undefined Spearman correlation')
    return value


def subspace_filter(space, x_test, weights):
    z = space.project(x_test, space.rank)
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (space.rank,) or not np.isfinite(w).all():
        raise ValueError('invalid PC filter')
    return space.normalizer.mu_cal + ((z * w) @ space.V.T) * space.normalizer.rms_cal


@dataclass(frozen=True)
class Arm:
    indices: np.ndarray
    weights: np.ndarray
    whitened: bool
    ridge: teacher.Ridge


@dataclass(frozen=True)
class FittedSelection:
    space: teacher.CalibrationSVD
    u_s: np.ndarray
    r2: np.ndarray
    null_r2: np.ndarray
    permutations: np.ndarray
    arms: dict
    filters: dict

    def fingerprint(self):
        arrays = dict(V=self.space.V, S=self.space.S,
                      mu=self.space.normalizer.mu_cal,
                      rms=np.asarray(self.space.normalizer.rms_cal), U=self.u_s,
                      R2_real=self.r2, R2_null=self.null_r2, permutations=self.permutations)
        for name, arm in self.arms.items():
            arrays.update({name + '_' + k: v for k, v in dict(
                indices=arm.indices, weights=arm.weights, ridge_weights=arm.ridge.weights,
                ridge_intercept=arm.ridge.intercept, classes=arm.ridge.classes).items()})
        arrays.update({'filter_' + k: v for k, v in self.filters.items()})
        return {k: fixed.array_sha(v) for k, v in arrays.items()}

    def predict(self, x_test):
        z = self.space.project(x_test, self.space.rank)
        white = self.space.S / np.sqrt(self.space.n_cal) + teacher.WHITEN_EPS
        result = {}
        for name, arm in self.arms.items():
            values = z / white if arm.whitened else z
            result[name] = arm.ridge.predict(values[:, arm.indices] * arm.weights)
        return result


def fit_selection(x_cal, y_cal, u_t, teacher_rank, null_seed, *, space=None, u_s=None):
    """All learned quantities, rankings, filters and probes fit BEFORE seeing test.

    Deliberately has no test-feature/label argument. The five independent row
    permutations feed the descriptive null; permutation zero alone feeds Ridge.
    """
    space = teacher.fit_calibration_svd(x_cal) if space is None else space
    u_s = left_vectors(x_cal, space) if u_s is None else u_s
    u_t = validate_basis(u_t)
    if not 0 < teacher_rank <= u_t.shape[1]:
        raise ValueError('invalid teacher rank')
    r2 = response_scores(u_s, u_t[:, :teacher_rank])
    shuffled, permutations = null_responses(u_s, u_t[:, :teacher_rank], null_seed)
    rank = space.rank
    if rank < 16:
        raise ValueError('student needs >=16 calibration PCs')
    high = np.argsort(-r2, kind='stable')
    low = np.argsort(r2, kind='stable')
    shuf = np.argsort(-shuffled[0], kind='stable')
    soft = r2 / r2.mean()
    exp = np.exp((r2 - r2.max()) / .1)
    softmax = rank * exp / exp.sum()
    all_pc = np.arange(rank)
    z = space.project(x_cal, rank)
    white = space.S / np.sqrt(space.n_cal) + teacher.WHITEN_EPS
    arms = {}

    def add(name, indices, weights=None, whitened=False):
        indices = np.asarray(indices).copy()
        weights = np.ones(len(indices)) if weights is None else np.asarray(weights).copy()
        values = z / white if whitened else z
        arms[name] = Arm(indices, weights, whitened,
                         teacher.fit_ridge(values[:, indices] * weights, y_cal, alpha=1.))

    add('Full_PC_Ridge', all_pc)
    for k in (8, 16):
        for label, order in (('Var', all_pc), ('HighR2', high), ('LowR2', low), ('ShufR2', shuf)):
            add(f'{"Bot" if label == "LowR2" else "Top"}{k}_{label}_Raw', order[:k])
    add('Soft_R2_Raw', all_pc, soft)
    add('Soft_SoftmaxT01_Raw', all_pc, softmax)
    add('Full_PC_Whitened', all_pc, whitened=True)
    for label, order in (('Var', all_pc), ('HighR2', high), ('LowR2', low), ('ShufR2', shuf)):
        add(f'{"Bot" if label == "LowR2" else "Top"}16_{label}_Whitened', order[:16], whitened=True)
    add('Soft_R2_Whitened', all_pc, soft, True)
    filters = {}
    for label, order in (('Top16_HighR2', high), ('Top16_Var', all_pc), ('Bot16_LowR2', low)):
        mask = np.zeros(rank)
        mask[order[:16]] = 1
        filters['NativeFilter_' + label] = mask
    filters['NativeFilter_Soft_R2'] = soft.copy()
    # Necessary span-loss control: all ones still drops test components outside
    # the calibration span. This control prevents attributing that loss to R2.
    filters['NativeFilter_Full'] = np.ones(rank)
    return FittedSelection(space, u_s, r2, shuffled, permutations, arms, filters)


@contextmanager
def isolated_snapshot(model, device):
    """Restore eval-side maxnorm mutation, every module mode and RNG exactly."""
    state = copy.deepcopy(model.state_dict())
    modes = {m: m.training for m in model.modules()}
    numpy_state, python_state = np.random.get_state(), random.getstate()
    before = fixed.state_hash(model)
    devices = [device.index] if device.type == 'cuda' else []
    try:
        with torch.random.fork_rng(devices=devices):
            model.eval()
            with torch.no_grad():
                yield
    finally:
        model.load_state_dict(state)
        for module, mode in modes.items():
            module.training = mode
        np.random.set_state(numpy_state)
        random.setstate(python_state)
        if fixed.state_hash(model) != before:
            raise RuntimeError('snapshot changed native training tensors')


def student_snapshot(adapter, model, name, x_cal, x_test, device, batch_size):
    head = model.fc if name == 'ifnet' else model.fc1
    values = []
    captured = []

    def pre_hook(_module, inputs):
        if model.training or torch.is_grad_enabled() or inputs[0].requires_grad:
            raise RuntimeError('snapshot must be eval/no_grad')
        captured.append(inputs[0].detach().cpu().numpy().copy())

    hook = head.register_forward_pre_hook(pre_hook)
    try:
        with isolated_snapshot(model, device):
            # Exactly materialize LinearWithConstraint's effective weight once,
            # as fold_aux_fc does; subsequent native forwards are idempotent.
            if name == 'ifnet':
                head.weight.data = torch.renorm(head.weight.data, p=2, dim=0, maxnorm=head.max_norm)
            weight = head.weight.detach().cpu().numpy().astype(np.float64).copy()
            bias = head.bias.detach().cpu().numpy().astype(np.float64).copy()
            for x in (x_cal, x_test):
                parts = []
                captured.clear()
                for chunk in x.split(batch_size):
                    logits = adapter.forward(model, chunk.to(device))[1]
                    parts.append(logits.detach().cpu().numpy().copy())
                values.append((teacher.matrix(np.concatenate(captured)), teacher.matrix(np.concatenate(parts))))
            if not np.array_equal(head.weight.detach().cpu().numpy(), weight.astype(np.float32)):
                raise RuntimeError('native effective head changed during snapshot')
    finally:
        hook.remove()
    cal, cal_logits = values[0]
    test, logits = values[1]
    error = max(float(np.max(np.abs(cal @ weight.T + bias - cal_logits))),
                float(np.max(np.abs(test @ weight.T + bias - logits))))
    if error >= 1e-4 or cal.shape[1] != {'ifnet': 512, 'eegnet': 496}[name]:
        raise RuntimeError(f'native flatten/head identity failed: {name}, {error}, {cal.shape}')
    if not np.array_equal((test @ weight.T + bias).argmax(1), logits.argmax(1)):
        raise RuntimeError('float64 native head changed test predictions')
    return dict(cal=cal, test=test, logits=logits, weight=weight, bias=bias,
                affine_max_abs_error=error, native_prediction=logits.argmax(1))


def verified_split(subject, seed, protocol):
    source, split, cal_uids, test_uids = fixed.data_for(DATASET, subject, seed, protocol)
    if (source.source_path.resolve() != Path('/data1/llx/BNCI2014001/wide_fre_band').resolve() or
            len(cal_uids) != 43 or len(test_uids) != 101 or
            len(set(cal_uids)) != len(cal_uids) or len(set(test_uids)) != len(test_uids) or
            set(cal_uids) & set(test_uids)):
        raise RuntimeError('unexpected source/split or calibration/test overlap')
    return source, split, cal_uids, test_uids


def load_ce_references(protocol):
    path = references.ROOT / 'frozen.json'
    frozen = references.read(path)
    if frozen['protocol'] != protocol:
        raise ValueError('retained protocol differs from fewshot_fixed.yaml')
    refs = {}
    for name in STUDENTS:
        for subject in SUBJECTS:
            for seed in SEEDS:
                ref = frozen['references'][references.ref_key('cbramod_' + name, DATASET, subject, seed)]['ce'][name]
                doc = references.verify_record(ref)
                if ref['identity'] != doc['identity'] or fixed.digest(ref['parameters']) != ref['parameter_sha256']:
                    raise ValueError('CE identity/parameter record differs')
                params = ref['parameters']
                required = dict(epochs=100, seeds=list(SEEDS), train_percentage=.3, test_percentage=.7,
                                lr_scheduler='epoch_cosine', scheduler_update='epoch_end', warmup_epochs=0,
                                cpu_threads=1, dataloader_workers=0)
                if any(params[k] != v for k, v in required.items()):
                    raise ValueError('unsupported native CE schedule')
                refs[name, subject, seed] = ref
    return refs, dict(path=str(path), sha256=fixed.sha(path))


def replay_student(name, subject, seed, device, protocol, ref):
    source, split, cal_uids, test_uids = verified_split(subject, seed, protocol)
    rid = ref['identity']
    if (source.source_manifest_sha256 != rid['source_manifest_sha256'] or
            fixed.uid_hash(cal_uids) != rid['train_uid_sha256'] or
            fixed.uid_hash(test_uids) != rid['test_uid_sha256']):
        raise ValueError('CE source/split identity differs')
    random.seed(seed)
    np.random.seed(seed)
    adapter, model, stream, trace = build_ce_replay(name, DATASET, split, 2, seed, device, ref, protocol)
    x_cal, x_test, preprocessing = fixed.prepare_input(name, DATASET, split, adapter)
    params = ref['parameters']
    batch = int(params['batch_size'])
    opt = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[params['optimizer_type']](
        model.parameters(), lr=float(params['lr']), weight_decay=float(params['weight_decay']),
        eps=float(params['optimizer_eps']), betas=tuple(params['optimizer_betas']))
    labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
    generator = torch.Generator().manual_seed(seed + protocol['shuffle_seed_offset'])
    snapshots = {}
    history = []
    for epoch in range(1, 101):
        model.train()
        order = torch.randperm(len(labels), generator=generator)
        losses = []
        for rows in order.split(batch):
            opt.zero_grad(set_to_none=True)
            with stream.use(len(rows)):
                logits = adapter.forward(model, x_cal[rows].to(device))[1]
            loss = F.cross_entropy(logits, labels[rows].to(device),
                                   label_smoothing=float(params['label_smoothing']))
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite native CE loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(params['clip_grad_norm']))
            if not torch.isfinite(norm):
                raise FloatingPointError('nonfinite native CE gradient')
            opt.step()
            losses.append(float(loss.detach()))
        factor = .5 * (1 + float(np.cos(np.pi * epoch / 100)))
        for group in opt.param_groups:
            group['lr'] = float(params['lr']) * factor
        if epoch in (10, 100):
            cpu_before = torch.get_rng_state().clone()
            cuda_before = torch.cuda.get_rng_state(device).clone()
            sampler_before = generator.get_state().clone()
            stream_before = copy.deepcopy(stream.save())
            snapshots[f'epoch{epoch}'] = student_snapshot(adapter, model, name, x_cal, x_test, device, batch)
            if (not torch.equal(cpu_before, torch.get_rng_state()) or
                    not torch.equal(cuda_before, torch.cuda.get_rng_state(device)) or
                    not torch.equal(sampler_before, generator.get_state())):
                raise RuntimeError('snapshot changed native RNG/sampler')
            # Both supported stream implementations carry tensors or scalar counters.
            after = stream.save()
            if set(after) != set(stream_before) or any(
                    not torch.equal(v, after[k]) if isinstance(v, torch.Tensor) else v != after[k]
                    for k, v in stream_before.items()):
                raise RuntimeError('snapshot changed replay stream')
            history.append(dict(epoch=epoch, mean_batch_ce=float(np.mean(losses)),
                                native_scores=teacher.scores(split['y_test'], snapshots[f'epoch{epoch}']['native_prediction']),
                                rng_model_sampler_restored=True))
    uids, y_ref, pred_ref = references.prediction(ref['path'], name)
    if not np.array_equal(np.asarray(test_uids), uids) or not np.array_equal(split['y_test'], y_ref):
        raise ValueError('retained prediction rows/labels differ')
    mismatch = int(np.count_nonzero(snapshots['epoch100']['native_prediction'] != pred_ref))
    if mismatch:
        raise RuntimeError(f'CE PARITY FAILURE {name} s{subject} seed{seed}: {mismatch}')
    provenance = dict(reference=ref, trace=trace, preprocessing=preprocessing,
                      source_path=str(source.source_path), source_manifest_sha256=source.source_manifest_sha256,
                      cal_uids=cal_uids, test_uids=test_uids, n_cal=43, n_test=101,
                      epoch100_parity_mismatches=mismatch, training_history=history,
                      cpu_threads=1, dataloader_workers=0, terminal_stream_steps=stream.save().get('steps'),
                      feature_location='input to fc' if name == 'ifnet' else 'input to fc1')
    del opt, model, adapter
    torch.cuda.empty_cache()
    return snapshots, split, provenance


def teacher_bases(device, protocol, batch_size):
    bases, records = {}, []
    for name, blocks in (('mirepnet', (1, 6)), ('cbramod', (1,))):
        adapter, model, evidence = teacher.build_frozen(name, DATASET, 22, device)
        evidence.update(teacher.verify_official_encoder(name, model, evidence))
        if name == 'cbramod' and adapter._as_bool(adapter.cfg.get('apply_EA', False)):
            raise RuntimeError('per-set EA would leak test information')
        before = teacher.model_state_hash(model)
        for subject in SUBJECTS:
            for seed in SEEDS:
                started = time.monotonic()
                source, split, cal_uids, test_uids = verified_split(subject, seed, protocol)
                x_cal, _, prep = fixed.prepare_input(name, DATASET, split, adapter)
                if name == 'mirepnet' and prep['fit_trials'] != 'calibration_only':
                    raise RuntimeError('MIRepNet EA must fit calibration only')
                block_names, _, flats = teacher.extract_blocks(adapter, model, name, x_cal, device, batch_size)
                after = teacher.model_state_hash(model)
                if after != before:
                    raise RuntimeError('frozen teacher hash changed')
                entries = {}
                for block in blocks:
                    features = flats[block - 1]
                    space = teacher.fit_calibration_svd(features)
                    if space.rank != 42 or features.shape[1] != (15616 if name == 'mirepnet' else 17600):
                        raise RuntimeError('unexpected teacher rank/dimension')
                    u = left_vectors(features, space)
                    key = f'{name}_B{block}'
                    bases[key, subject, seed] = u
                    entries[key] = dict(rank=space.rank, flat_dim=features.shape[1],
                                        module=block_names[block-1], U_sha256=fixed.array_sha(u),
                                        singular_values=space.S.tolist(), V_sha256=fixed.array_sha(space.V),
                                        orthogonality_max_abs=float(np.abs(u.T @ u - np.eye(42)).max()))
                record = dict(teacher=name, subject=subject, seed=seed, official=evidence,
                              state_sha256_before=before, state_sha256_after=after,
                              preprocessing=prep, source_path=str(source.source_path),
                              source_manifest_sha256=source.source_manifest_sha256,
                              cal_uids=cal_uids, test_uids=test_uids, blocks=entries,
                              eval_no_grad_frozen=True, teacher_test_feature_extractions=0,
                              nonfinite_count=0, wall_seconds=time.monotonic()-started)
                teacher.atomic_json(require_external_output(EXTERNAL / f'teacher_{name}_s{subject}_seed{seed}.json'), record)
                records.append(record)
                print(f'TEACHER {name} s{subject} seed{seed} {record["wall_seconds"]:.1f}s', flush=True)
        del model, adapter
        torch.cuda.empty_cache()
    return bases, records


def evaluate_unit(name, subject, seed, stage, snapshot, split, bases):
    x_cal, x_test = snapshot['cal'], snapshot['test']
    y_cal, y_test = split['y_cal'], split['y_test']
    space = teacher.fit_calibration_svd(x_cal)
    if space.rank != 42:
        raise RuntimeError(f'unexpected student rank {space.rank}')
    u_s = left_vectors(x_cal, space)
    # Fit EVERY arm before any test projection, prediction or post-hoc label use.
    fitted = {(src, rank): fit_selection(x_cal, y_cal, bases[src, subject, seed], rank,
              seed + 777000 + subject * 31 + rank, space=space, u_s=u_s)
              for src in SOURCES for rank in RANKS}
    cal_label = squared_label_correlations(space.project(x_cal, space.rank), y_cal)
    variance = space.S ** 2 / np.sum(space.S ** 2)
    test_label = squared_label_correlations(space.project(x_test, space.rank), y_test)
    test_order = np.argsort(-test_label, kind='stable')  # POST-HOC only; never fed to fit/filter
    correlations, classification, arrays, fitted_evidence = [], [], {}, {}
    for (src, rank), fit in fitted.items():
        tag = f'{stage}_{src}_r{rank}'
        identity = dict(student=name, stage=stage, teacher_source=src, teacher_rank=rank,
                        subject=subject, seed=seed)
        before = fit.fingerprint()
        null_rho = [rho(v, test_label) for v in fit.null_r2]
        top, bottom = test_order[:8], test_order[-8:]
        correlations.append(dict(**identity,
            rho_real_test=rho(fit.r2, test_label), rho_shuf_test=float(np.mean(null_rho)),
            rho_variance_test=rho(variance, test_label), rho_real_variance=rho(fit.r2, variance),
            rho_real_cal=rho(fit.r2, cal_label),
            R2_real_top8_test=float(fit.r2[top].mean()), R2_real_bottom8_test=float(fit.r2[bottom].mean()),
            R2_shuf_top8_test=float(fit.null_r2[:, top].mean()), R2_shuf_bottom8_test=float(fit.null_r2[:, bottom].mean()),
            mean_R2_real=float(fit.r2.mean()), mean_R2_shuf=float(fit.null_r2.mean()),
            null_expected_R2=rank / 42., response_sum=float(fit.r2.sum()),
            null_rho_per_permutation=null_rho))
        predictions = fit.predict(x_test)
        predictions['Native_CE_Head'] = snapshot['native_prediction']
        if stage == 'epoch100':
            for method, weights in fit.filters.items():
                filtered = subspace_filter(space, x_test, weights)
                logits = filtered @ snapshot['weight'].T + snapshot['bias']
                teacher.matrix(logits)
                predictions[method] = logits.argmax(1)
        if fit.fingerprint() != before:
            raise RuntimeError('test evaluation mutated fitted quantities')
        for method, pred in predictions.items():
            classification.append(dict(**identity, method=method, **teacher.scores(y_test, pred)))
            arrays[tag + '_' + method] = pred
        arrays.update({tag + '_' + k: v for k, v in dict(R2_real=fit.r2, R2_shuf5=fit.null_r2,
            permutations=fit.permutations, r_cal_label_sq=cal_label, r_test_label_sq=test_label,
            var_frac=variance, singular_values=space.S).items()})
        fitted_evidence[tag] = dict(fingerprint=before,
            selected_indices={k: a.indices.tolist() for k, a in fit.arms.items()},
            weights={k: a.weights.tolist() for k, a in fit.arms.items()},
            filters={k: v.tolist() for k, v in fit.filters.items()},
            solver='primal_float64', alpha=1.)
    return correlations, classification, arrays, fitted_evidence


def describe(values):
    # Reuse the shared aggregation helper; use the explicitly requested rounded
    # t critical value in the exported endpoints (difference is <1e-6 pp).
    result = teacher.describe(values)
    half = T_CRIT * result['subject_sd'] / 3
    result.update(ci95_low=result['mean']-half, ci95_high=result['mean']+half)
    return result


def contrast_pairs(stage):
    pairs = []
    for k in (8, 16):
        high = f'Top{k}_HighR2_Raw'
        pairs.extend((high, control) for control in (f'Bot{k}_LowR2_Raw', f'Top{k}_ShufR2_Raw',
                     f'Top{k}_Var_Raw', 'Full_PC_Ridge', 'Native_CE_Head'))
    pairs.extend(('Top16_HighR2_Whitened', control) for control in (
        'Bot16_LowR2_Whitened', 'Top16_ShufR2_Whitened', 'Top16_Var_Whitened',
        'Full_PC_Whitened', 'Native_CE_Head'))
    for method, full in (('Soft_R2_Raw', 'Full_PC_Ridge'), ('Soft_SoftmaxT01_Raw', 'Full_PC_Ridge'),
                         ('Soft_R2_Whitened', 'Full_PC_Whitened')):
        pairs.extend((method, control) for control in (full, 'Native_CE_Head'))
    if stage == 'epoch100':
        for method in ('NativeFilter_Top16_HighR2', 'NativeFilter_Top16_Var',
                       'NativeFilter_Bot16_LowR2', 'NativeFilter_Soft_R2', 'NativeFilter_Full'):
            pairs.append((method, 'Native_CE_Head'))
        pairs.extend(('NativeFilter_Top16_HighR2', control) for control in (
            'NativeFilter_Top16_Var', 'NativeFilter_Bot16_LowR2', 'NativeFilter_Full'))
    return pairs


def write_csv(filename, rows):
    path = require_report_output(REPORT / filename)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_reports(records, teacher_records, resource, plan, wall_seconds):
    expected = {(n, s, z) for n in STUDENTS for s in SUBJECTS for z in SEEDS}
    if (len(records) != 54 or {(r['student'], r['subject'], r['seed']) for r in records} != expected or
            any(r['provenance']['epoch100_parity_mismatches'] for r in records) or len(teacher_records) != 54):
        raise RuntimeError('incomplete/duplicate/parity-failed inventory')
    corr_rows, cls_rows, paired, groups = [], [], [], []
    for name in STUDENTS:
        ordered = [next(r for r in records if (r['student'], r['subject'], r['seed']) == (name, s, z))
                   for s in SUBJECTS for z in SEEDS]
        for stage in STAGES:
            for src in SOURCES:
                for rank in RANKS:
                    identity = dict(student=name, stage=stage, teacher_source=src, teacher_rank=rank)
                    corr = [next(c for c in r['correlations'] if (c['stage'], c['teacher_source'], c['teacher_rank']) ==
                                 (stage, src, rank)) for r in ordered]
                    statistics = {}
                    for metric in corr[0]:
                        if metric in identity or metric in ('subject', 'seed', 'null_rho_per_permutation'):
                            continue
                        statistics[metric] = describe([c[metric] for c in corr])
                    statistics['rho_real_minus_shuf'] = describe([c['rho_real_test']-c['rho_shuf_test'] for c in corr])
                    statistics['rho_real_minus_variance'] = describe([c['rho_real_test']-c['rho_variance_test'] for c in corr])
                    statistics['R2_real_top8_minus_bottom8'] = describe([c['R2_real_top8_test']-c['R2_real_bottom8_test'] for c in corr])
                    for metric, desc in statistics.items():
                        corr_rows.append(dict(**identity, metric=metric, **{k: v for k, v in desc.items() if k != 'per_subject_seed_mean'}))
                    result_maps = [{c['method']: c for c in r['classification'] if
                        (c['stage'], c['teacher_source'], c['teacher_rank']) == (stage, src, rank)} for r in ordered]
                    methods = result_maps[0].keys()
                    if any(set(m) != set(methods) for m in result_maps):
                        raise RuntimeError('inconsistent classification inventory')
                    accuracy = {}
                    for method in methods:
                        accuracy[method] = {}
                        for metric in ('accuracy', 'balanced_accuracy'):
                            desc = describe([m[method][metric] for m in result_maps])
                            accuracy[method][metric] = desc
                            cls_rows.append(dict(**identity, method=method, metric=metric,
                                **{k: v for k, v in desc.items() if k != 'per_subject_seed_mean'}))
                    differences = {}
                    for method, control in contrast_pairs(stage):
                        differences[method + ' minus ' + control] = {}
                        for metric in ('accuracy', 'balanced_accuracy'):
                            deltas = np.asarray([m[method][metric]-m[control][metric] for m in result_maps])
                            desc = describe(deltas)
                            differences[method + ' minus ' + control][metric] = desc
                            paired.append(dict(**identity, method=method, control=control, metric=metric,
                                **{k: v for k, v in desc.items() if k != 'per_subject_seed_mean'},
                                subjects_improved=int(np.count_nonzero(np.asarray(desc['per_subject_seed_mean']) > 0)),
                                runs_improved=int(np.count_nonzero(deltas > 0)), runs_worse=int(np.count_nonzero(deltas < 0))))
                    # Predeclared, descriptive evidence gate; never selects an arm.
                    key_controls = ['Bot16_LowR2_Whitened', 'Top16_ShufR2_Whitened', 'Top16_Var_Whitened']
                    supports = statistics['rho_real_minus_shuf']['ci95_low'] > 0 and all(
                        differences['Top16_HighR2_Whitened minus ' + c]['accuracy']['ci95_low'] > 0 for c in key_controls)
                    groups.append(dict(**identity, correlations=statistics, classification=accuracy,
                        paired_contrasts=differences, predeclared_mechanistic_gate='supported' if supports else 'not_established'))
    summary = dict(experiment=EXPERIMENT, dataset=DATASET, completed_student_runs=54, expected_student_runs=54,
        teacher_extraction_units=54, stages=list(STAGES), subjects=list(SUBJECTS), seeds=list(SEEDS),
        n_cal=43, r_max=42, epoch100_parity_mismatches=0, feature_nonfinite_count=0, errors=0,
        aggregation='3 seed mean per subject, then equal mean of 9 subjects; paired t CI df=8',
        t_critical=T_CRIT, confidence_intervals='pointwise 95%, exploratory, no multiplicity correction',
        test_scope='final evaluation and explicitly post-hoc PC relevance only; no tuning, selection or refitting',
        null_scope='five nonidentity calibration-row permutations; mean of five Spearman values; Ridge uses permutation zero',
        native_filter_caveat='Full calibration rank reconstructs only calibration span on test; NativeFilter_Full controls lost orthogonal components.',
        warmup_caveat='epoch10 is the requested pre-distillation timepoint; native CE has warmup_epochs=0, no optimizer warmup added.',
        geometry_caveat='With all 42 student PCs, sum R2=r_T and mean R2=r_T/42 for real and every permutation; overall mean is algebraically uninformative.',
        resource=resource, plan=plan, wall_seconds=wall_seconds, groups=groups,
        units=[dict(student=r['student'], subject=r['subject'], seed=r['seed'],
                    path=str(EXTERNAL / f"{r['student']}_s{r['subject']}_seed{r['seed']}.json")) for r in records])
    require_report_output(REPORT / 'summary.json').parent.mkdir(parents=True, exist_ok=True)
    write_csv('pc_correlation_summary.csv', corr_rows)
    write_csv('classification_summary.csv', cls_rows)
    write_csv('paired_contrasts.csv', paired)
    teacher.atomic_json(require_report_output(REPORT / 'summary.json'), summary)
    lines = [f'# {EXPERIMENT}', '',
        'BNCI2014001 broadband; 9 subjects × seeds 666/667/668; 43 calibration / 101 held-out trials.',
        '54 native CE replays completed; Epoch 100 retained-prediction mismatches: **0**. Nonfinite features/errors: **0**.',
        'All PCA, EA, teacher response rankings/weights and float64 Ridge(alpha=1) fits use calibration only. '
        'Epoch 10 snapshots restore model tensors, modes, CPU/current-device CUDA RNG, NumPy/Python RNG and preserve replay/sampler state.', '',
        'Epoch 10 is the requested pre-distillation snapshot; frozen native CE recipes have no optimizer warmup. '
        'Test-PC relevance, top/bottom-eight relevance groups, and every reported contrast are final descriptive analyses. '
        'No test result selects a teacher, rank, PC, weight, probe or training change.', '',
        'Means average three seeds per subject then nine subjects equally. CIs use paired seed-averaged subjects, '
        'df=8, t=2.306004. These are exploratory pointwise intervals without multiplicity correction.', '',
        '## Per-PC mechanism (all prespecified teachers/ranks)', '',
        '| Student | Stage | Teacher | rT | rho real | rho shuffled | real−shuffled [95% CI] | rho variance | rho(R2,var) |',
        '|---|---|---|---:|---:|---:|---|---:|---:|']
    for g in groups:
        c = g['correlations']; d = c['rho_real_minus_shuf']
        lines.append(f'| {g["student"]} | {g["stage"]} | {g["teacher_source"]} | {g["teacher_rank"]} | '
            f'{c["rho_real_test"]["mean"]:.3f} | {c["rho_shuf_test"]["mean"]:.3f} | '
            f'{d["mean"]:+.3f} [{d["ci95_low"]:+.3f}, {d["ci95_high"]:+.3f}] | '
            f'{c["rho_variance_test"]["mean"]:.3f} | {c["rho_real_variance"]["mean"]:.3f} |')
    lines += ['', '## Classification: prespecified k=16 whitened contrast', '',
        '| Student | Stage | Teacher | rT | Native Acc | HighR2 Acc / BA | High−Var [95% CI] | High−Shuf [95% CI] | High−Low [95% CI] |',
        '|---|---|---|---:|---:|---:|---|---|---|']
    interval = lambda d: f'{d["mean"]:+.2f} [{d["ci95_low"]:+.2f}, {d["ci95_high"]:+.2f}]'
    for g in groups:
        a = g['classification']; p = g['paired_contrasts']
        deltas = [interval(p['Top16_HighR2_Whitened minus ' + control]['accuracy']) for control in
                  ('Top16_Var_Whitened', 'Top16_ShufR2_Whitened', 'Bot16_LowR2_Whitened')]
        lines.append(f'| {g["student"]} | {g["stage"]} | {g["teacher_source"]} | {g["teacher_rank"]} | '
            f'{a["Native_CE_Head"]["accuracy"]["mean"]:.2f} | '
            f'{a["Top16_HighR2_Whitened"]["accuracy"]["mean"]:.2f} / '
            f'{a["Top16_HighR2_Whitened"]["balanced_accuracy"]["mean"]:.2f} | ' + ' | '.join(deltas) + ' |')
    lines += ['', '## Zero-retraining Epoch 100 native-head filtering', '',
        '| Student | Teacher | rT | Native Acc | High16 Acc | Var16 Acc | Low16 Acc | Soft Acc | Full-span Acc | High16−Native [95% CI] |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for g in groups:
        if g['stage'] != 'epoch100':
            continue
        a = g['classification']; d = g['paired_contrasts']['NativeFilter_Top16_HighR2 minus Native_CE_Head']['accuracy']
        vals = [a[m]['accuracy']['mean'] for m in ('Native_CE_Head', 'NativeFilter_Top16_HighR2',
                'NativeFilter_Top16_Var', 'NativeFilter_Bot16_LowR2', 'NativeFilter_Soft_R2', 'NativeFilter_Full')]
        lines.append(f'| {g["student"]} | {g["teacher_source"]} | {g["teacher_rank"]} | ' +
                     ' | '.join(f'{v:.2f}' for v in vals) + ' | ' + interval(d) + ' |')
    gates = sum(g['predeclared_mechanistic_gate'] == 'supported' for g in groups)
    lines += ['', f'Predeclared mechanism gate supported in {gates}/36 contexts: positive lower CI for real−shuffled '
        'Spearman and High16 whitened accuracy over Low16, Shuf16 and Var16 simultaneously. '
        'This gate is a descriptive check, not a deployment or tuning decision.', '',
        summary['geometry_caveat'], summary['native_filter_caveat'],
        'Raw versus whitened scores and soft weighting alter effective Ridge regularization; gains alone do not prove '
        'transfer or removal of task-irrelevant activity. An interval crossing zero does not establish preserved accuracy. '
        'Epoch 10 and Epoch 100 geometry alone cannot establish that adding a training loss would help.', '',
        f'Wall time: {wall_seconds:.1f}s; one sequential process on {resource["device"]}; '
        'CPU numerical threads and PyTorch intra/inter-op=1, DataLoader workers=0, nice=10.', '',
        f'External provenance and per-unit PC metrics/predictions: `{EXTERNAL}`.',
        f'Reports: `{REPORT}`. All raw/whitened k=8/16 arms, soft arms, Accuracy/Balanced Accuracy '
        'and paired intervals appear in CSV/JSON. No model weights, features or preprocessing/teacher-target caches are retained.']
    require_report_output(REPORT / 'report.md').write_text('\n'.join(lines) + '\n')
    return summary


def implementation_hashes():
    files = teacher.implementation_hashes()
    for path in (Path(__file__), fixed.ROOT / 'tests/test_pca_teacher_response_selection_audit.py',
                 fixed.ROOT / 'experiments/bidir/ce_rng_replay.py',
                 fixed.ROOT / 'docs/pca_teacher_response_selection_audit_v1.md'):
        files[str(path.relative_to(fixed.ROOT))] = fixed.sha(path)
    for name in STUDENTS:
        for path in sorted((fixed.ROOT / 'models' / name).glob('*.py')) + [fixed.ROOT / f'configs/models/{name}.yaml']:
            files[str(path.relative_to(fixed.ROOT))] = fixed.sha(path)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-size', type=int, default=16, help='teacher extraction only; CE uses its frozen native batch')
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
        if (external / 'plan.json').exists():
            raise FileExistsError('existing audit; inspect it instead of silently overwriting/retraining')
        protocol = fixed.load_protocol()
        refs, reference_evidence = load_ce_references(protocol)
        plan = dict(experiment=EXPERIMENT, created_utc=datetime.now(timezone.utc).isoformat(),
            protocol=protocol, sources=list(SOURCES), teacher_ranks=list(RANKS), students=list(STUDENTS),
            stages=list(STAGES), k=[8,16], ridge_alpha=1., whiten_eps=1e-6, softmax_temperature=.1,
            null_permutations=5, null_seed='seed+777000+subject*31+rT; PC Ridge uses first permutation',
            fit_scope='calibration only', test_use='final descriptive only; never selection or tuning',
            snapshot='restore tensors, modes, CPU/current-device CUDA/NumPy/Python RNG; preserve sampler/replay',
            primary_gate='real-minus-shuf rho lower CI>0 AND High16 whitened Acc lower paired CI>0 vs Low16, Shuf16, Var16',
            preserve_criterion='paired lower CI vs native >=0 (zero noninferiority margin); crossing zero is inconclusive',
            code_sha256=implementation_hashes(), references=reference_evidence,
            artifact_retention='only small provenance, per-PC metrics, selection/fit hashes and predictions; no features/weights')
        teacher.atomic_json(require_external_output(external / 'plan.json'), plan)
        device, resource = teacher.select_device()
        resource.update(device=str(device), executable=sys.executable, torch=torch.__version__, numpy=np.__version__,
            cpu_environment={k: os.environ[k] for k in THREAD_KEYS}, threadpools=threadpool_info(),
            torch_num_threads=torch.get_num_threads(), torch_num_interop_threads=torch.get_num_interop_threads(),
            dataloader_workers=0, sequential_gpu_processes=1)
        if (resource['torch_num_threads'] != 1 or resource['torch_num_interop_threads'] != 1 or
                any(p['num_threads'] != 1 for p in resource['threadpools'])):
            raise RuntimeError('CPU budget exceeded')
        teacher.atomic_json(require_external_output(external / 'resource.json'), resource)
        started = time.monotonic()
        records = []
        try:
            bases, teacher_records = teacher_bases(device, protocol, args.batch_size)
            for name in STUDENTS:
                for subject in SUBJECTS:
                    for seed in SEEDS:
                        unit_started = time.monotonic()
                        snapshots, split, provenance = replay_student(name, subject, seed, device, protocol, refs[name, subject, seed])
                        correlations, classification, arrays, evidence = [], [], dict(y_test=split['y_test']), {}
                        for stage in STAGES:
                            corr, cls, kept, fitted = evaluate_unit(name, subject, seed, stage, snapshots[stage], split, bases)
                            correlations.extend(corr); classification.extend(cls); arrays.update(kept); evidence.update(fitted)
                        path = require_external_output(external / f'{name}_s{subject}_seed{seed}.npz')
                        with path.with_suffix('.tmp').open('wb') as stream:
                            np.savez_compressed(stream, **arrays)
                        path.with_suffix('.tmp').replace(path)
                        record = dict(experiment=EXPERIMENT, status='complete', student=name, subject=subject, seed=seed,
                            provenance=provenance, correlations=correlations, classification=classification,
                            fitted_evidence=evidence, predictions_pc_metrics=str(path), artifact_sha256=fixed.sha(path),
                            affine_errors={s: snapshots[s]['affine_max_abs_error'] for s in STAGES},
                            feature_nonfinite_count=0, errors=0, wall_seconds=time.monotonic()-unit_started)
                        teacher.atomic_json(require_external_output(path.with_suffix('.json')), record)
                        records.append(record)
                        print(f'DONE {name} s{subject} seed{seed} parity=0 {record["wall_seconds"]:.1f}s '
                            f'({len(records)}/54)', flush=True)
            export_reports(records, teacher_records, resource, plan, time.monotonic()-started)
            print(f'COMPLETE {REPORT / "report.md"}', flush=True)
        except BaseException as exc:
            teacher.atomic_json(require_external_output(external / 'failure.json'),
                dict(type=type(exc).__name__, message=str(exc), completed_student_runs=len(records)))
            raise


if __name__ == '__main__':
    main()
