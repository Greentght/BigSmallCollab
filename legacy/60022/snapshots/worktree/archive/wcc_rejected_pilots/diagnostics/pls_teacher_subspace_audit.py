"""Leak-free frozen-teacher PLS diagnostic, with label-only and geometry controls.

Run pytest first, then nice -n 10 <mirepnet-python> -B -m
 diagnostics.pls_teacher_subspace_audit. All fit_* APIs accept calibration only.
No feature, target, model or fitted-weight caches are retained.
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
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from threadpoolctl import threadpool_info, threadpool_limits

from diagnostics import frozen_teacher_block_svd_audit as teacher
from diagnostics import pca_teacher_response_selection_audit as pca
from experiments.bidir import fixed_fewshot as fixed
from experiments.storage import (PROJECT_DATA_ROOT, REPORTS_ROOT,
                                 require_external_output, require_report_output)

EXPERIMENT = 'pls_teacher_subspace_audit_v1'
DATASET = pca.DATASET
STUDENTS, STAGES, SOURCES = pca.STUDENTS, pca.STAGES, pca.SOURCES
SEEDS, SUBJECTS = pca.SEEDS, pca.SUBJECTS
RANKS = (1, 2, 4, 8)
ALL_SOURCES = SOURCES + ('neurogpt_B1',)
EXTERNAL = PROJECT_DATA_ROOT / 'results/diagnostics' / EXPERIMENT
REPORT = REPORTS_ROOT / EXPERIMENT


def hashes(**arrays):
    return {k: fixed.array_sha(np.asarray(v)) for k, v in arrays.items()}


@dataclass(frozen=True)
class PLS1:
    rotations: np.ndarray  # W* = W (P'W)^-1; applies to ORIGINAL centered X
    weights: np.ndarray
    loadings: np.ndarray
    q: np.ndarray
    scores: np.ndarray
    y_mean: float

    def project(self, x):
        return teacher.matrix(x) @ self.rotations

    def regression(self, x, k):
        return self.y_mean + self.project(x)[:, :k] @ self.q[:k]

    def fingerprint(self):
        return hashes(rotations=self.rotations, W=self.weights, P=self.loadings,
                      q=self.q, T=self.scores, y_mean=self.y_mean)


def fit_nipals_pls1(x_cal_centered, y_bin, components=8):
    """Exact float64 PLS1 NIPALS (scalar response needs no inner iteration).

    No per-feature scaling. Both X and centered y are deflated by each score.
    Score orientation is fixed by positive covariance with the deflated target.
    Inputs are already calibration-centered/scalar-RMS-normalized.
    """
    x = teacher.matrix(x_cal_centered)
    y = np.asarray(y_bin, dtype=np.float64)
    if (y.shape != (len(x),) or not np.isfinite(y).all() or
            not 1 <= components <= min(len(x)-1, x.shape[1]) or
            np.max(np.abs(x.mean(axis=0))) > 1e-10):
        raise ValueError('invalid centered PLS calibration inputs')
    e, f = x.copy(), y - y.mean()
    ws, ps, qs, ts = [], [], [], []
    for _ in range(components):
        w = e.T @ f
        norm = np.linalg.norm(w)
        if norm <= np.finfo(np.float64).eps * np.linalg.norm(x) * np.linalg.norm(y):
            raise ValueError('PLS response exhausted before requested rank')
        w /= norm
        t = e @ w
        tt = t @ t
        p, q = e.T @ t / tt, float(f @ t / tt)
        ws.append(w); ps.append(p); qs.append(q); ts.append(t)
        e -= np.outer(t, p)
        f -= t * q
    w, p = np.column_stack(ws), np.column_stack(ps)
    rotations = np.linalg.solve((p.T @ w).T, w.T).T
    scores = np.column_stack(ts)
    np.testing.assert_allclose(x @ rotations, scores, atol=1e-11, rtol=1e-11)
    return PLS1(rotations, w, p, np.asarray(qs), scores, float(y.mean()))


def orthonormal_scores(t_cal):
    t = teacher.matrix(t_cal)
    centered = t - t.mean(axis=0)
    if np.linalg.matrix_rank(centered) != t.shape[1]:
        raise ValueError('rank-deficient PLS scores')
    u = np.linalg.qr(centered, mode='reduced')[0]
    if np.max(np.abs(u.T @ u - np.eye(u.shape[1]))) >= 1e-12:
        raise ValueError('PLS orthogonality failed')
    return pca.validate_basis(u)


def within_class_permutations(y_cal, seed, count=5):
    """Preserve label at EVERY row; break trial geometry before PLS fitting."""
    y = np.asarray(y_cal)
    if y.ndim != 1 or len(np.unique(y)) != 2:
        raise ValueError('binary labels required')
    rng = np.random.default_rng(seed)
    identity = np.arange(len(y))
    result = []
    for _ in range(count):
        perm = identity.copy()
        for cls in np.unique(y):
            rows = identity[y == cls]
            if len(rows) < 2:
                raise ValueError('at least two trials per class required')
            shuffled = rng.permutation(rows)
            while np.array_equal(shuffled, rows):
                shuffled = rng.permutation(rows)
            perm[rows] = shuffled
        np.testing.assert_array_equal(y[perm], y)
        result.append(perm)
    return np.stack(result)


@dataclass(frozen=True)
class TeacherFit:
    space: teacher.CalibrationSVD
    pls: PLS1
    within: tuple
    permutations: np.ndarray
    probes: dict

    def fingerprint(self):
        result = hashes(mu=self.space.normalizer.mu_cal, rms=self.space.normalizer.rms_cal,
                        V=self.space.V, S=self.space.S, permutations=self.permutations)
        result['pls'] = self.pls.fingerprint()
        result['within'] = [p.fingerprint() for p in self.within]
        result['probes'] = {n: hashes(weights=p.weights, intercept=p.intercept)
                            for n, (_, _, _, p) in self.probes.items()}
        # Explicit provenance for full-dimensional W*; never save that matrix.
        result['W_star_full_sha256'] = fixed.array_sha(self.space.V @ self.pls.rotations)
        return result

    def predict(self, x_test):
        z = self.space.project(x_test, self.space.rank)
        t = self.pls.project(z)
        normalized = self.space.normalizer.transform(x_test)
        out = {f'PLS-{k}_Direct': (self.pls.y_mean + t[:, :k] @ self.pls.q[:k] >= 0).astype(int)
               for k in RANKS}
        for name, (kind, k, scale, probe) in self.probes.items():
            a = normalized if kind == 'flat' else z[:, :k] if kind == 'svd' else t[:, :k] / scale
            out[name] = probe.predict(a)
        return out, t


def fit_teacher_calibration(x_cal, y_cal, seed):
    space = teacher.fit_calibration_svd(x_cal)
    z = space.project(x_cal, space.rank)
    pls = fit_nipals_pls1(z, 2*np.asarray(y_cal)-1)
    permutations = within_class_permutations(y_cal, seed)
    within = tuple(fit_nipals_pls1(z[p], 2*np.asarray(y_cal)-1) for p in permutations)
    probes = {'Full-Flatten_Ridge': ('flat', space.rank, 1.,
               teacher.fit_ridge(space.normalizer.transform(x_cal), y_cal))}
    for k in (4, 8, 16):
        probes[f'SVD-{k}_Raw'] = ('svd', k, 1., teacher.fit_ridge(z[:, :k], y_cal))
    for k in RANKS:
        for white in (False, True):
            scale = np.sqrt(np.mean(pls.scores[:, :k]**2, axis=0)) + teacher.WHITEN_EPS if white else np.ones(k)
            probes[f'PLS-{k}_Ridge_' + ('Whitened' if white else 'Raw')] = (
                'pls', k, scale, teacher.fit_ridge(pls.scores[:, :k]/scale, y_cal))
    return TeacherFit(space, pls, within, permutations, probes)


@dataclass(frozen=True)
class Selection:
    core: pca.FittedSelection
    label_r2: np.ndarray
    within_r2: np.ndarray

    def fingerprint(self):
        return dict(core=self.core.fingerprint(),
                    extra=hashes(label_r2=self.label_r2, within_r2=self.within_r2))


def fit_selection(x_cal, y_cal, t_cal, within_t_cal, rank, seed, *, space=None, u_s=None):
    space = teacher.fit_calibration_svd(x_cal) if space is None else space
    u_s = pca.left_vectors(x_cal, space) if u_s is None else u_s
    if space.rank < 16:
        raise ValueError('student rank must be >=16')
    u_t = orthonormal_scores(t_cal[:, :rank])
    r2 = pca.response_scores(u_s, u_t)
    within = np.stack([pca.response_scores(u_s, orthonormal_scores(t[:, :rank])) for t in within_t_cal])
    null, permutations = pca.null_responses(u_s, u_t, seed)
    label = pca.squared_label_correlations(u_s, y_cal)
    orders = dict(HighPLS=np.argsort(-r2, kind='stable'), Var=np.arange(space.rank),
                  LabelR2=np.argsort(-label, kind='stable'),
                  WithinClassShufPLS=np.argsort(-within[0], kind='stable'),
                  FullShufPLS=np.argsort(-null[0], kind='stable'),
                  LowR2=np.argsort(r2, kind='stable'))
    z = space.project(x_cal, space.rank)
    white_scale = space.S / np.sqrt(space.n_cal) + teacher.WHITEN_EPS
    arms, filters = {}, {}

    def add(name, indices, white=False, weights=None):
        indices = np.asarray(indices).copy()
        weights = np.ones(len(indices)) if weights is None else np.asarray(weights).copy()
        values = z / white_scale if white else z
        arms[name] = pca.Arm(indices, weights, white,
                             teacher.fit_ridge(values[:, indices]*weights, y_cal))

    for k, white in ((8, False), (16, False), (16, True)):
        for label_name, order in orders.items():
            add(f'{"Bot" if label_name == "LowR2" else "Top"}{k}_{label_name}_' +
                ('Whitened' if white else 'Raw'), order[:k], white)
    all_pc, soft = np.arange(space.rank), r2/r2.mean()
    add('Full_PC_Ridge', all_pc)
    add('Full_PC_Whitened', all_pc, True)
    add('Soft_R2_PLS_Raw', all_pc, weights=soft)
    add('Soft_R2_PLS_Whitened', all_pc, True, soft)
    for label_name, order in orders.items():
        mask = np.zeros(space.rank)
        mask[order[:16]] = 1.
        filters['NativeFilter_' + label_name] = mask
    filters['NativeFilter_Soft_R2_PLS'] = soft.copy()
    filters['NativeFilter_Full'] = np.ones(space.rank)
    return Selection(pca.FittedSelection(space, u_s, r2, null, permutations, arms, filters), label, within)


@dataclass(frozen=True)
class Regression:
    weights: np.ndarray
    intercept: np.ndarray

    def predict(self, x):
        return teacher.matrix(x) @ self.weights + self.intercept


def fit_regression(x_cal, targets_cal, alpha=1.):
    x, y = teacher.matrix(x_cal), teacher.matrix(targets_cal)
    if len(x) != len(y) or alpha <= 0:
        raise ValueError('invalid calibration regression')
    xm, ym = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x-xm, y-ym
    if x.shape[1] > len(x):
        w = xc.T @ np.linalg.solve(xc @ xc.T + alpha*np.eye(len(x)), yc)
    else:
        w = np.linalg.solve(xc.T @ xc + alpha*np.eye(x.shape[1]), xc.T @ yc)
    return Regression(w, ym-xm@w)


@dataclass(frozen=True)
class Alignment:
    normalizer: teacher.Normalizer
    map1: Regression
    map4: Regression
    residual_cal: np.ndarray

    def fingerprint(self):
        return hashes(mu=self.normalizer.mu_cal, rms=self.normalizer.rms_cal,
                      P1=self.map1.weights, b1=self.map1.intercept,
                      P4=self.map4.weights, b4=self.map4.intercept,
                      residual_cal=self.residual_cal)

    def predict(self, x_test):
        x = self.normalizer.transform(x_test)
        return self.map1.predict(x), self.map4.predict(x)


def fit_alignment(student_cal, teacher_t_cal):
    normalizer = teacher.fit_normalizer(student_cal)
    x = normalizer.transform(student_cal)
    map1 = fit_regression(x, teacher_t_cal[:, :1])
    map4 = fit_regression(x, teacher_t_cal[:, :4])
    np.testing.assert_allclose(map1.predict(x)[:, 0], map4.predict(x)[:, 0], atol=1e-12, rtol=0)
    return Alignment(normalizer, map1, map4, teacher_t_cal[:, :1] - map1.predict(x))


def pearson(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    a, b = a-a.mean(), b-b.mean()
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    if denom <= 0:
        raise ValueError('undefined Pearson correlation')
    return float(a@b/denom)


def predictive_r2(target, predicted):
    target, predicted = np.asarray(target), np.asarray(predicted)
    return float(1.-np.sum((target-predicted)**2)/np.sum((target-target.mean())**2))


def residual_metrics(alignment, snapshot, t_test, q, y_test, full_pc_pred):
    before = alignment.fingerprint()
    hat1, hat4 = alignment.predict(snapshot['test'])
    t1, h1 = t_test[:, 0], hat1[:, 0]
    residual = t1-h1  # fixed calibration mapping; NEVER fit a test regression
    teacher_pred = (t1 >= 0).astype(int)
    student_pred = snapshot['native_prediction']
    via1, via4 = (h1 >= 0).astype(int), (hat4 @ q[:4] >= 0).astype(int)
    tr, sr = teacher_pred == y_test, student_pred == y_test
    metrics = dict(t1_test_pearson=pearson(h1, t1), t1_test_r2=predictive_r2(t1,h1),
                   residual_test_label_r=pearson(residual,y_test),
                   residual_test_auc=float(roc_auc_score(y_test,residual)))
    for j in range(4):
        metrics[f't{j+1}_map4_test_pearson'] = pearson(hat4[:, j], t_test[:, j])
        metrics[f't{j+1}_map4_test_r2'] = predictive_r2(t_test[:, j],hat4[:, j])
    for name, pred in dict(Teacher_PLS1=teacher_pred, Student_via_Teacher1=via1,
                           Student_via_Teacher4=via4, Native_CE_Head=student_pred,
                           Full_PC_Ridge=full_pc_pred, Teacher_minus_Student_Residual=(residual>=0).astype(int)).items():
        for metric, value in teacher.scores(y_test,pred).items():
            metrics[name+'_'+metric] = value
    for label, mask in dict(Both_Right=tr&sr, Teacher_Only=tr&~sr,
                            Student_Only=~tr&sr, Both_Wrong=~tr&~sr).items():
        metrics[label+'_count'] = int(mask.sum())
        metrics[label+'_pct'] = float(100*mask.mean())
    metrics['via1_minus_native_accuracy'] = metrics['Student_via_Teacher1_accuracy']-metrics['Native_CE_Head_accuracy']
    metrics['via1_minus_fullpc_accuracy'] = metrics['Student_via_Teacher1_accuracy']-metrics['Full_PC_Ridge_accuracy']
    if before != alignment.fingerprint():
        raise RuntimeError('test evaluation mutated alignment')
    return metrics, dict(hat_t1_test=h1, hat_t4_test=hat4, residual_test=residual,
                         teacher_pls1_prediction=teacher_pred, via1_prediction=via1, via4_prediction=via4)


def teacher_targets(device, protocol, batch_size):
    targets, records = {}, []
    for name, blocks in (('mirepnet',(1,6)), ('cbramod',(1,)), ('neurogpt',(1,))):
        adapter, model, evidence = teacher.build_frozen(name, DATASET, 22, device)
        evidence.update(teacher.verify_official_encoder(name,model,evidence))
        if name == 'cbramod' and adapter._as_bool(adapter.cfg.get('apply_EA',False)):
            raise RuntimeError('per-set EA forbidden')
        before = teacher.model_state_hash(model)
        for subject in SUBJECTS:
            for seed in SEEDS:
                source, split, cal_uids, test_uids = pca.verified_split(subject,seed,protocol)
                x_cal,x_test,prep = fixed.prepare_input(name,DATASET,split,adapter)
                if name == 'mirepnet' and prep['fit_trials'] != 'calibration_only':
                    raise RuntimeError('EA calibration scope failed')
                block_names,_,cal = teacher.extract_blocks(adapter,model,name,x_cal,device,batch_size)
                fits = {b: fit_teacher_calibration(cal[b-1],split['y_cal'],seed+871000+31*subject) for b in blocks}
                fingerprints = {b:f.fingerprint() for b,f in fits.items()}
                if any(f.space.rank != 42 for f in fits.values()):
                    raise RuntimeError('teacher calibration rank must be 42')
                _,_,test = teacher.extract_blocks(adapter,model,name,x_test,device,batch_size)
                rows, kept, entries = [], dict(y_test=split['y_test'],test_uids=np.asarray(test_uids)), {}
                for b,fit in fits.items():
                    key = f'{name}_B{b}'
                    predictions,t_test = fit.predict(test[b-1])
                    # Check the full-dimensional rotation on both sets, not only coordinate predictions.
                    w_full = fit.space.V @ fit.pls.rotations
                    max_error = max(float(np.abs(fit.space.normalizer.transform(a)@w_full-z).max())
                                    for a,z in ((cal[b-1],fit.pls.scores),(test[b-1],t_test)))
                    if max_error >= 1e-11 or fit.fingerprint() != fingerprints[b]:
                        raise RuntimeError('PLS coordinate equivalence / test mutation failed')
                    for method,pred in predictions.items():
                        rows.append(dict(teacher_source=key,subject=subject,seed=seed,method=method,
                                         **teacher.scores(split['y_test'],pred)))
                        kept[key+'_'+method] = pred
                    t_cal = fit.pls.scores.copy()
                    # Raw scores only remain ephemeral in RAM; small U/R2/predictions retained on disk.
                    targets[key,subject,seed] = dict(t_cal=t_cal,t_test=t_test.copy(),q=fit.pls.q.copy(),
                        within_t_cal=tuple(f.scores.copy() for f in fit.within))
                    kept[key+'_t_test'] = t_test
                    kept[key+'_within_permutations'] = fit.permutations
                    entries[key] = dict(module=block_names[b-1],flat_dim=cal[b-1].shape[1],rank=fit.space.rank,
                        max_full_rotation_error=max_error,fit_fingerprint=fingerprints[b],
                        score_orthogonality_max=float(np.abs(orthonormal_scores(t_cal).T@orthonormal_scores(t_cal)-np.eye(8)).max()),
                        score_label_covariance=(t_cal.T@(2*np.asarray(split['y_cal'])-1)).tolist())
                after = teacher.model_state_hash(model)
                if before != after or any(m.training for m in model.modules()):
                    raise RuntimeError('frozen teacher changed')
                path = require_external_output(EXTERNAL/f'teacher_{name}_s{subject}_seed{seed}.npz')
                save_arrays(path,kept)
                record = dict(teacher=name,subject=subject,seed=seed,official=evidence,
                    state_sha256_before=before,state_sha256_after=after,eval_no_grad_frozen=True,
                    source_path=str(source.source_path),source_manifest_sha256=source.source_manifest_sha256,
                    cal_uids=cal_uids,test_uids=test_uids,preprocessing=prep,n_cal=43,n_test=101,
                    blocks=entries,classification=rows,predictions_file=str(path),artifact_sha256=fixed.sha(path),
                    feature_nonfinite_count=0,errors=0)
                teacher.atomic_json(require_external_output(path.with_suffix('.json')),record)
                records.append(record)
                print(f'TEACHER {name} s{subject} seed{seed} ({len(records)}/81)',flush=True)
                del fits,cal,test
        del model,adapter
        torch.cuda.empty_cache()
    return targets,records


def save_arrays(path,arrays):
    path = require_external_output(path)
    for value in arrays.values():
        a = np.asarray(value)
        if a.dtype.kind in 'fc' and not np.isfinite(a).all():
            raise ValueError('nonfinite retained artifact')
    with path.with_suffix('.tmp').open('wb') as stream:
        np.savez_compressed(stream,**arrays)
    path.with_suffix('.tmp').replace(path)


def evaluate_student_stage(name,subject,seed,stage,snapshot,split,targets):
    x_cal,x_test = snapshot['cal'],snapshot['test']
    y_cal,y_test = split['y_cal'],split['y_test']
    space = teacher.fit_calibration_svd(x_cal)
    if space.rank != 42:
        raise RuntimeError('student rank must be 42')
    u_s = pca.left_vectors(x_cal,space)
    selections = {(src,k):fit_selection(x_cal,y_cal,targets[src,subject,seed]['t_cal'],
        targets[src,subject,seed]['within_t_cal'],k,seed+973000+31*subject+k,space=space,u_s=u_s)
        for src in SOURCES for k in RANKS}
    alignments = {src:fit_alignment(x_cal,targets[src,subject,seed]['t_cal']) for src in SOURCES}
    # All rankings, probe weights and residual mappings are frozen above.
    test_label = pca.squared_label_correlations(space.project(x_test,space.rank),y_test)
    variance = space.S**2/np.sum(space.S**2)
    correlations,classification,residuals,arrays,evidence = [],[],[],{},{}
    full_pc_pred = None
    for (src,k),fit in selections.items():
        tag = f'{stage}_{src}_r{k}'
        identity = dict(student=name,stage=stage,teacher_source=src,teacher_rank=k,subject=subject,seed=seed)
        before = fit.fingerprint()
        core = fit.core
        within_rhos = [pca.rho(r,test_label) for r in fit.within_r2]
        full_rhos = [pca.rho(r,test_label) for r in core.null_r2]
        correlations.append(dict(**identity,rho_pls_test=pca.rho(core.r2,test_label),
            rho_label_test=pca.rho(fit.label_r2,test_label),rho_within_test=float(np.mean(within_rhos)),
            rho_fullshuf_test=float(np.mean(full_rhos)),rho_var_test=pca.rho(variance,test_label),
            rho_pls_var=pca.rho(core.r2,variance),rho_pls_label=pca.rho(core.r2,fit.label_r2),
            rho_pls_minus_label=pca.rho(core.r2,test_label)-pca.rho(fit.label_r2,test_label),
            rho_pls_minus_within=pca.rho(core.r2,test_label)-float(np.mean(within_rhos)),
            rho_pls_minus_var=pca.rho(core.r2,test_label)-pca.rho(variance,test_label)))
        predictions = core.predict(x_test)
        full_pc_pred = predictions['Full_PC_Ridge']
        predictions['Native_CE_Head'] = snapshot['native_prediction']
        if stage == 'epoch100':
            for method,weights in core.filters.items():
                filtered = pca.subspace_filter(space,x_test,weights)
                logits = filtered@snapshot['weight'].T+snapshot['bias']
                teacher.matrix(logits)
                predictions[method] = logits.argmax(1)
        if fit.fingerprint() != before:
            raise RuntimeError('test mutated selection state')
        for method,pred in predictions.items():
            classification.append(dict(**identity,method=method,**teacher.scores(y_test,pred)))
            arrays[tag+'_'+method] = pred
        arrays.update({tag+'_'+n:v for n,v in dict(R2_pls=core.r2,LabelR2=fit.label_r2,
            WithinClassShufPLS_5=fit.within_r2,FullShufPLS_5=core.null_r2,
            full_permutations=core.permutations,within_rho5=within_rhos,full_rho5=full_rhos,
            test_label_sq=test_label,var_frac=variance).items()})
        evidence[tag] = dict(fingerprint=before,selected_indices={m:a.indices.tolist() for m,a in core.arms.items()},
                             filters={m:v.tolist() for m,v in core.filters.items()})
    for src,alignment in alignments.items():
        target = targets[src,subject,seed]
        metrics,kept = residual_metrics(alignment,snapshot,target['t_test'],target['q'],y_test,full_pc_pred)
        residuals.append(dict(student=name,stage=stage,teacher_source=src,subject=subject,seed=seed,**metrics))
        tag = f'{stage}_{src}_alignment'
        evidence[tag] = alignment.fingerprint()
        arrays.update({tag+'_'+n:v for n,v in kept.items()})
    return correlations,classification,residuals,arrays,evidence


def contrast_pairs(stage):
    result = []
    for k,suffix in ((8,'Raw'),(16,'Raw'),(16,'Whitened')):
        high = f'Top{k}_HighPLS_{suffix}'
        for label in ('Var','LabelR2','WithinClassShufPLS','FullShufPLS','LowR2'):
            result.append((high,f'{"Bot" if label == "LowR2" else "Top"}{k}_{label}_{suffix}'))
        result.extend((high,c) for c in ('Native_CE_Head','Full_PC_Whitened' if suffix=='Whitened' else 'Full_PC_Ridge'))
    for suffix,full in (('Raw','Full_PC_Ridge'),('Whitened','Full_PC_Whitened')):
        result.extend((f'Soft_R2_PLS_{suffix}',c) for c in (full,'Native_CE_Head'))
    if stage == 'epoch100':
        result.extend(('NativeFilter_HighPLS','NativeFilter_'+c)
                      for c in ('Var','LabelR2','WithinClassShufPLS','FullShufPLS','LowR2','Full'))
        result.extend(('NativeFilter_'+c,'Native_CE_Head') for c in
                      ('HighPLS','Var','LabelR2','WithinClassShufPLS','LowR2','Soft_R2_PLS','Full'))
    return result


def compact_describe(values):
    return {k:v for k,v in pca.describe(values).items() if k != 'per_subject_seed_mean'}


def aggregate_rows(rows,keys,metrics):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        groups.setdefault(key,[]).append(row)
    out = []
    expected = {(s,z) for s in SUBJECTS for z in SEEDS}
    for key,items in groups.items():
        if len(items) != 27 or {(r['subject'],r['seed']) for r in items} != expected:
            raise RuntimeError('incomplete or duplicate aggregate group')
        lookup = {(r['subject'],r['seed']):r for r in items}
        ordered = [lookup[s,z] for s in SUBJECTS for z in SEEDS]
        for metric in metrics:
            out.append(dict(zip(keys,key),metric=metric,**compact_describe([r[metric] for r in ordered])))
    return out


def export_reports(records,teacher_records,resource,plan,wall_seconds):
    expected = {(n,s,z) for n in STUDENTS for s in SUBJECTS for z in SEEDS}
    if (len(records)!=54 or {(r['student'],r['subject'],r['seed']) for r in records}!=expected or
            any(r['provenance']['epoch100_parity_mismatches'] for r in records)):
        raise RuntimeError('incomplete/duplicate/parity-failed student inventory')
    expected_teachers = {(n,s,z) for n in ('mirepnet','cbramod','neurogpt') for s in SUBJECTS for z in SEEDS}
    if len(teacher_records)!=81 or {(r['teacher'],r['subject'],r['seed']) for r in teacher_records}!=expected_teachers:
        raise RuntimeError('incomplete teacher inventory')
    ids = ('student','stage','teacher_source','teacher_rank')
    cls = [r for record in records for r in record['classification']]
    corr = [r for record in records for r in record['correlations']]
    residual = [r for record in records for r in record['residuals']]
    standalone = aggregate_rows([r for record in teacher_records for r in record['classification']],
                               ('teacher_source','method'),('accuracy','balanced_accuracy'))
    selection = aggregate_rows(cls,ids+('method',),('accuracy','balanced_accuracy'))
    correlation_metrics = [k for k in corr[0] if k not in (*ids,'subject','seed')]
    corr_summary = aggregate_rows(corr,ids,correlation_metrics)
    residual_summary = aggregate_rows(residual,('student','stage','teacher_source'),
                                     [k for k in residual[0] if k not in ('student','stage','teacher_source','subject','seed')])
    pairs = []
    look = {(r['student'],r['stage'],r['teacher_source'],r['teacher_rank'],r['subject'],r['seed'],r['method']):r for r in cls}
    for name in STUDENTS:
        for stage in STAGES:
            for src in SOURCES:
                for rank in RANKS:
                    identity = dict(student=name,stage=stage,teacher_source=src,teacher_rank=rank)
                    for method,control in contrast_pairs(stage):
                        for metric in ('accuracy','balanced_accuracy'):
                            deltas = [look[name,stage,src,rank,s,z,method][metric]-look[name,stage,src,rank,s,z,control][metric]
                                      for s in SUBJECTS for z in SEEDS]
                            desc = pca.describe(deltas)
                            pairs.append(dict(**identity,method=method,control=control,metric=metric,
                                **{k:v for k,v in desc.items() if k!='per_subject_seed_mean'},
                                subjects_improved=int(np.count_nonzero(np.asarray(desc['per_subject_seed_mean'])>0)),
                                runs_improved=int(np.count_nonzero(np.asarray(deltas)>0)),
                                runs_worse=int(np.count_nonzero(np.asarray(deltas)<0))))
    def find(rows,**identity):
        matches = [r for r in rows if all(r[k]==v for k,v in identity.items())]
        if len(matches)!=1:
            raise RuntimeError(f'ambiguous report lookup: {identity}')
        return matches[0]
    gates = []
    for name in STUDENTS:
        for stage in STAGES:
            for src in SOURCES:
                for rank in RANKS:
                    identity = dict(student=name,stage=stage,teacher_source=src,teacher_rank=rank)
                    for suffix in ('Raw','Whitened'):
                        controls = ['Top16_'+c+'_'+suffix for c in ('Var','LabelR2','WithinClassShufPLS')]+['Bot16_LowR2_'+suffix]
                        cls_gate = all(find(pairs,**identity,method='Top16_HighPLS_'+suffix,control=c,metric='accuracy')['ci95_low']>0 for c in controls)
                        rho_gate = all(find(corr_summary,**identity,metric=m)['ci95_low']>0
                                       for m in ('rho_pls_minus_label','rho_pls_minus_within','rho_pls_minus_var'))
                        gates.append(dict(**identity,score_type=suffix,teacher_over_label_classification=cls_gate,
                                          mechanism_supported=cls_gate and rho_gate))
    summary = dict(experiment=EXPERIMENT,dataset=DATASET,completed_student_runs=54,expected_student_runs=54,
        teacher_extraction_units=81,teacher_block_contexts=108,epoch100_parity_mismatches=0,
        feature_nonfinite_count=0,errors=0,subjects=list(SUBJECTS),seeds=list(SEEDS),n_cal=43,n_test=101,r_max=42,
        aggregation='seed mean within subject, then equal mean over 9 subjects; paired t df=8, t=2.306004',
        confidence_intervals='exploratory pointwise 95%, no multiplicity correction',
        max_full_rotation_error=max(b['max_full_rotation_error'] for r in teacher_records for b in r['blocks'].values()),
        fit_scope='calibration only; no test-dependent tuning, sign selection, threshold fitting or residual regression',
        score_orientation='NIPALS deflated-target covariance positive; binary y=2*label-1, direct regression includes calibration y mean',
        controls='5 within-class permutations BEFORE PLS; mean of 5 Spearman values, first for classification; full null permutes U rows',
        geometry_caveat='sum response=kT and mean=kT/42 at student rank42 for all controls; not evidence of transfer',
        native_filter_caveat='full-span filter removes calibration-orthogonal test components; native head is unchanged',
        residual_caveat='teacher residual is t1 minus calibration-fitted student prediction; test labels used only for signed descriptive evaluation',
        training_caveat='offline predictability or residual signal does not establish that a training alignment loss improves the student',
        resource=resource,plan=plan,wall_seconds=wall_seconds,gates=gates,
        teacher_standalone=standalone,selection=selection,correlations=corr_summary,
        residual_audit=residual_summary,paired_contrasts=pairs,
        units=[str(EXTERNAL/f"{r['student']}_s{r['subject']}_seed{r['seed']}.json") for r in records])
    require_report_output(REPORT/'summary.json').parent.mkdir(parents=True,exist_ok=True)
    write_csv('teacher_pls_standalone.csv',standalone)
    write_csv('pls_selection_summary.csv',[
        dict(analysis='classification',**r) for r in selection]+[
        dict(analysis='pc_correlation',method='per_PC',**r) for r in corr_summary])
    write_csv('pls_residual_audit.csv',residual_summary)
    write_csv('paired_contrasts.csv',pairs)
    teacher.atomic_json(require_report_output(REPORT/'summary.json'),summary)
    interval = lambda r:f'{r["mean"]:+.2f} [{r["ci95_low"]:+.2f}, {r["ci95_high"]:+.2f}]'
    lines = [f'# {EXPERIMENT}', '',
        'BNCI2014001 verified broadband; subjects 0..8 × seeds 666,667,668; 43 calibration / 101 held-out test.',
        '54 native CE replays, Epoch 100 prediction mismatches **0**; nonfinite features/errors **0**. Frozen official encoders verified.',
        'All preprocessing statistics, PLS, SVD, PC selection, Ridge(alpha=1) and residual mappings use calibration only. '
        'Every fit is fingerprinted and remains unchanged after test evaluation. Test-PC label correlations are post-hoc only.',
        'Exact float64 PLS1 NIPALS in the complete rank-42 calibration SVD basis; no coordinate standardization. '
        'Score whitening uses calibration RMS + 1e-6. PLS score signs are fixed using calibration target covariance.',
        'All means average seeds within subjects then nine subjects equally. Paired 95% t intervals: df=8, t=2.306004; '
        'exploratory pointwise, no multiplicity correction. No result selects a teacher, rank or method.', '',
        '## Part 1: frozen teacher standalone Accuracy (%)', '',
        '| Teacher | Full Flatten | SVD4 | SVD8 | SVD16 | PLS1 direct | PLS2 direct | PLS4 direct | PLS8 direct |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for src in ALL_SOURCES:
        methods = ['Full-Flatten_Ridge','SVD-4_Raw','SVD-8_Raw','SVD-16_Raw']+[f'PLS-{k}_Direct' for k in RANKS]
        vals = [find(standalone,teacher_source=src,method=m,metric='accuracy')['mean'] for m in methods]
        lines.append('| '+src+' | '+' | '.join(f'{v:.2f}' for v in vals)+' |')
    lines += ['', 'All direct/raw/whitened PLS probes and both Accuracy / Balanced Accuracy are in teacher_pls_standalone.csv.', '',
        '## Part 2: PLS teacher-over-label and teacher-over-geometry tests', '',
        'The label-only arm selects directly by calibration squared Pearson correlation with labels. Within-class shuffling '
        'preserves each row label and class means, and occurs before fitting PLS. Correlations average five deterministic '
        'permutation-specific Spearman coefficients; classification uses permutation zero. Full shuffle is a separate U-row null.', '',
        '| Student | Stage | Teacher | kT | rho PLS / label / within / var | rho(PLS,var) / rho(PLS,label) |',
        '|---|---|---|---:|---|---|']
    for name in STUDENTS:
        for stage in STAGES:
            for src in SOURCES:
                for rank in RANKS:
                    ident = dict(student=name,stage=stage,teacher_source=src,teacher_rank=rank)
                    vals = [find(corr_summary,**ident,metric=m)['mean'] for m in
                            ('rho_pls_test','rho_label_test','rho_within_test','rho_var_test','rho_pls_var','rho_pls_label')]
                    lines.append(f'| {name} | {stage} | {src} | {rank} | '+
                                 ' / '.join(f'{v:.3f}' for v in vals[:4])+' | '+' / '.join(f'{v:.3f}' for v in vals[4:])+' |')
    for suffix in ('Whitened','Raw'):
        lines += ['',f'### k=16 {suffix}: Accuracy (%) and paired differences (pp)', '',
            '| Student | Stage | Teacher | kT | High16 | High−Var [CI] | High−Label [CI] | High−Within [CI] | High−Low [CI] |',
            '|---|---|---|---:|---:|---|---|---|---|']
        for name in STUDENTS:
            for stage in STAGES:
                for src in SOURCES:
                    for rank in RANKS:
                        ident = dict(student=name,stage=stage,teacher_source=src,teacher_rank=rank)
                        method = 'Top16_HighPLS_'+suffix
                        high = find(selection,**ident,method=method,metric='accuracy')['mean']
                        controls = ['Top16_'+c+'_'+suffix for c in ('Var','LabelR2','WithinClassShufPLS')]+['Bot16_LowR2_'+suffix]
                        deltas = [interval(find(pairs,**ident,method=method,control=c,metric='accuracy')) for c in controls]
                        lines.append(f'| {name} | {stage} | {src} | {rank} | {high:.2f} | '+' | '.join(deltas)+' |')
    lines += ['', 'All k=8 raw, soft, Epoch 100 native filtering, both metrics and paired contrasts are in CSV/JSON.', '',
        '## Part 3: alignment and complementary teacher residual', '',
        'Student→teacher mappings fit normalized full student features to raw PLS1 and PLS1..4 scores with Ridge(alpha=1). '
        'Via1 uses sign of the predicted PLS1 score, with only student features at test. Via4 uses fixed teacher calibration PLS4 '
        'regression coefficients. Residual e_test=t1_test−hat_t1_test uses the calibration mapping without any test regression. '
        'Teacher PLS1 in quadrant comparisons uses sign(t1), as does the requested via1 comparison; direct PLS regression above includes its calibration intercept.', '',
        '| Student | Stage | Teacher | t1 r / R² | Via1 Acc | Native Acc | FullPC Acc | Residual Acc / AUC / label r | Both right / Teacher only / Student only / Both wrong (%) |',
        '|---|---|---|---|---:|---:|---:|---|---|']
    for name in STUDENTS:
        for stage in STAGES:
            for src in SOURCES:
                ident = dict(student=name,stage=stage,teacher_source=src)
                value = lambda m:find(residual_summary,**ident,metric=m)['mean']
                lines.append(f'| {name} | {stage} | {src} | {value("t1_test_pearson"):.3f} / {value("t1_test_r2"):.3f} | '
                    f'{value("Student_via_Teacher1_accuracy"):.2f} | {value("Native_CE_Head_accuracy"):.2f} | '
                    f'{value("Full_PC_Ridge_accuracy"):.2f} | {value("Teacher_minus_Student_Residual_accuracy"):.2f} / '
                    f'{value("residual_test_auc"):.3f} / {value("residual_test_label_r"):.3f} | '+
                    ' / '.join(f'{value(c+"_pct"):.2f}' for c in ('Both_Right','Teacher_Only','Student_Only','Both_Wrong'))+' |')
    lines += ['', '## Predeclared decisions and limits', '']
    for suffix in ('Raw','Whitened'):
        gs = [g for g in gates if g['score_type']==suffix]
        label_wins = sum(r['ci95_low']>0 for r in pairs if r['method']=='Top16_HighPLS_'+suffix and
                         r['control']=='Top16_LabelR2_'+suffix and r['metric']=='accuracy')
        lines.append(f'{suffix}: High16 beats label-only with positive lower accuracy CI in **{label_wins}/48** contexts. '
            f'Joint classification gate (High16 over Var16, Label16, Within16 and Low16) passes in '
            f'**{sum(g["teacher_over_label_classification"] for g in gs)}/48**; combined classification + '
            f'correlation gate passes in **{sum(g["mechanism_supported"] for g in gs)}/48**.')
    lines += ['', 'A failed gate means teacher-specific selection is not established; a positive offline gate remains insufficient '
        'to claim a causal training benefit. Residual class signal can reflect ridge shrinkage and readout differences as well as missing knowledge. '
        'Raw/whitened score weighting changes effective regularization. Positive standalone PLS accuracy does not establish useful interaction.',
        summary['geometry_caveat']+'. '+summary['native_filter_caveat']+'.',
        'Epoch10 is a snapshot of the native recipe (warmup_epochs=0); inspection restores training tensors, modes and all relevant RNG/sampler states.',
        f'Full-dimensional PLS rotation equivalence max error: {summary["max_full_rotation_error"]:.3g}.',
        f'Wall time {wall_seconds:.1f}s; {resource["device"]}, nice=10, one CPU thread, DataLoader workers=0.',
        f'External provenance, retained predictions and per-PC diagnostics: `{EXTERNAL}`.',
        f'User-facing reports: `{REPORT}`. No fitted weights, model weights or feature/target caches are written.']
    require_report_output(REPORT/'report.md').write_text('\n'.join(lines)+'\n')
    return summary


def write_csv(filename,rows):
    # Consistent keys across analysis types, with blanks for inapplicable fields.
    import csv
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with require_report_output(REPORT/filename).open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def implementation_hashes():
    result = pca.implementation_hashes()
    for path in (Path(__file__),fixed.ROOT/'tests/test_pls_teacher_subspace_audit.py'):
        result[str(path.relative_to(fixed.ROOT))] = fixed.sha(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-size',type=int,default=16,help='frozen teacher extraction only')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('positive batch size required')
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:
        torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    external = require_external_output(EXTERNAL)
    external.mkdir(parents=True,exist_ok=True)
    with (external/'audit.lock').open('a') as lock, threadpool_limits(limits=1):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (external/'plan.json').exists():
            raise FileExistsError('existing audit; inspect rather than overwrite/retrain')
        protocol = fixed.load_protocol()
        refs,ref_evidence = pca.load_ce_references(protocol)
        plan = dict(experiment=EXPERIMENT,created_utc=datetime.now(timezone.utc).isoformat(),
            protocol=protocol,teacher_sources=list(ALL_SOURCES),selection_sources=list(SOURCES),
            ranks=list(RANKS),subjects=list(SUBJECTS),seeds=list(SEEDS),students=list(STUDENTS),stages=list(STAGES),
            n_cal=43,n_test=101,ridge_alpha=1.,whiten_eps=teacher.WHITEN_EPS,
            hypothesis='supervised teacher PLS provides held-out student PC relevance beyond variance and direct calibration labels',
            operations='detached frozen teacher PLS trial-score projector; no student optimization beyond exact native CE replay',
            controls='Var, LabelR2, within-class-shuffled features BEFORE PLS, fully shuffled U, bottom R2, full-PC and native',
            within_seed='seed+871000+31*subject; five permutations shared across blocks',
            full_seed='seed+973000+31*subject+kT; five U-row permutations',
            classification_null='permutation zero only; diagnostics mean five permutation-specific Spearman correlations',
            primary_gate='High16 raw/white accuracy lower paired CI>0 versus Var16,Label16,Within16,Low16, AND rho gains over labels/within/variance lower CI>0',
            retention='diagnostic only; no training method authorized by post-hoc results; failed gate leaves mechanism unestablished',
            test_scope='evaluation only; no selection/tuning/refitting/sign flipping; all 48 contexts reported',
            residual='e_cal=t1_cal-P(S_cal), e_test=t1_test-P(S_test), P fit calibration only; sign/AUC orientation fixed by calibration PLS',
            references=ref_evidence,code_sha256=implementation_hashes(),
            storage='small provenance, predictions, per-PC scores and fit hashes; all features and fitted weights ephemeral')
        teacher.atomic_json(require_external_output(external/'plan.json'),plan)
        device,resource = teacher.select_device()
        resource.update(device=str(device),executable=sys.executable,torch=torch.__version__,numpy=np.__version__,
            cpu_environment={k:os.environ[k] for k in THREAD_KEYS},threadpools=threadpool_info(),
            torch_num_threads=torch.get_num_threads(),torch_num_interop_threads=torch.get_num_interop_threads(),
            dataloader_workers=0,sequential_gpu_processes=1)
        if (resource['selected']['free_mb']<8192 or resource['torch_num_threads']!=1 or
                resource['torch_num_interop_threads']!=1 or any(p['num_threads']!=1 for p in resource['threadpools'])):
            raise RuntimeError('resource policy violated')
        teacher.atomic_json(require_external_output(external/'resource.json'),resource)
        started,records = time.monotonic(),[]
        try:
            targets,teacher_records = teacher_targets(device,protocol,args.batch_size)
            for name in STUDENTS:
                for subject in SUBJECTS:
                    for seed in SEEDS:
                        unit_started = time.monotonic()
                        snapshots,split,provenance = pca.replay_student(name,subject,seed,device,protocol,refs[name,subject,seed])
                        corr,cls,residual,arrays,evidence = [],[],[],dict(y_test=split['y_test']),{}
                        for stage in STAGES:
                            c,a,r,v,e = evaluate_student_stage(name,subject,seed,stage,snapshots[stage],split,targets)
                            corr.extend(c);cls.extend(a);residual.extend(r);arrays.update(v);evidence.update(e)
                        path = require_external_output(external/f'{name}_s{subject}_seed{seed}.npz')
                        save_arrays(path,arrays)
                        record = dict(experiment=EXPERIMENT,status='complete',student=name,subject=subject,seed=seed,
                            provenance=provenance,correlations=corr,classification=cls,residuals=residual,
                            fitted_evidence=evidence,predictions_pc_metrics=str(path),artifact_sha256=fixed.sha(path),
                            affine_errors={s:snapshots[s]['affine_max_abs_error'] for s in STAGES},
                            feature_nonfinite_count=0,errors=0,wall_seconds=time.monotonic()-unit_started)
                        teacher.atomic_json(require_external_output(path.with_suffix('.json')),record)
                        records.append(record)
                        print(f'DONE {name} s{subject} seed{seed} parity=0 {record["wall_seconds"]:.1f}s ({len(records)}/54)',flush=True)
            export_reports(records,teacher_records,resource,plan,time.monotonic()-started)
            print(f'COMPLETE {REPORT/"report.md"}',flush=True)
        except BaseException as exc:
            teacher.atomic_json(require_external_output(external/'failure.json'),
                dict(type=type(exc).__name__,message=str(exc),completed_student_runs=len(records)))
            raise


if __name__ == '__main__':
    main()
