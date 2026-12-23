"""Read-only, CPU-only audit of retained WCC predictions and diagnostics.

No training, model, queue, data-loader, checkpoint or torch imports are used.
Only the six compact reports under REPORT_DIR may be written by this module.
"""
from __future__ import annotations

import os

THREAD_KEYS = (
    'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
    'BIGSMALLCOLLAB_CPU_THREADS', 'OMP_THREAD_LIMIT', 'NUMEXPR_MAX_THREADS',
)
for _key in THREAD_KEYS:
    os.environ[_key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import csv
import hashlib
import io
import json
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, t

from experiments.storage import REPORTS_ROOT, require_report_output, resolve_local_file

SEEDS = (666, 667, 668)
EPOCHS = (1, 10, 20, 50, 100)
SUBJECTS = {'BNCI2014001': 9, 'BNCI2014001-4': 9, 'BNCI2014004': 9,
            'BNCI2015001': 12, 'AlexMI': 8}
REPORT_DIR = REPORTS_ROOT / 'wcc_nocam_folded_interpretability_step1_v1'
INPUTS = ('all45_nocam_vs_kd_100_v1', 'wcc_no_cam_100_v1', 'wcc_cam_kd_100_v1')
ARMS = {'WCC no_cam': 'wcc_no_cam_folded', 'Aux-FC': 'aux_fc_kd_folded',
        'Direct fc KD': 'direct_fc_kd_gated'}
EPS = 1e-12
DIAGNOSTICS = ('kd_loss', 'shuffled_kd_loss', 'shuffled_minus_real_gap',
               'mean_gate', 'teacher_probe_acc', 'teacher_win_entropy',
               'student_win_entropy', 'grad_cosine', 'auxiliary_to_main_ratio',
               'teacher_entropy', 'effective_weight') + tuple(
                   f'window_kl_bin_{i}' for i in range(1, 5))
AGGREGATION = (
    'Accuracy (%) and changes (pp): equal subject mean within each seed, then '
    'equal mean of seeds 666/667/668. Paired CIs: average seed deltas within '
    'subject first, then two-sided subject t 95% CI; no trial/seed pseudoreplication. '
    'Rates, kappa and ratios use 0–1/dimensionless units. Optional/undefined '
    'metrics carry valid-run counts; available subject means within each seed '
    'are used only when all three seeds have at least one defined value.'
)


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def close(a, b, context):
    if not math.isclose(a, b, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f'{context}: {a} != {b}')


def prediction_vector(value, y, name):
    value = np.asarray(value)
    if value.shape != y.shape or value.dtype.kind not in 'iu':
        raise ValueError(f'{name}: expected integer prediction vector {y.shape}')
    if not np.isin(value, np.unique(y)).all():
        raise ValueError(f'{name}: prediction outside observed label classes')
    return value


def verify_alignment(uids, y, other_uids, other_y, context='trial alignment'):
    """Require ordered UID AND label parity; never sort or silently intersect."""
    uids, other_uids = np.asarray(uids).astype(str), np.asarray(other_uids).astype(str)
    y, other_y = np.asarray(y), np.asarray(other_y)
    for u, labels in ((uids, y), (other_uids, other_y)):
        if u.ndim != 1 or labels.ndim != 1 or not len(u) or u.shape != labels.shape:
            raise ValueError(f'{context}: invalid UID/label shape')
        if len(set(u)) != len(u):
            raise ValueError(f'{context}: duplicate trial UID')
        if labels.dtype.kind not in 'iu':
            raise ValueError(f'{context}: labels must be integers')
    if not np.array_equal(uids, other_uids):
        raise ValueError(f'{context}: ordered trial UID mismatch')
    if not np.array_equal(y, other_y):
        raise ValueError(f'{context}: ordered y_true mismatch')


def conditional_rate(event, mask):
    return float(np.mean(event[mask])) if np.any(mask) else None


def head_decomposition(y, main, aux, folded):
    """Quadrants and exact signed folding decomposition, in explicit units."""
    y = np.asarray(y)
    main, aux, folded = [prediction_vector(v, y, n) for v, n in
                         ((main, 'main'), (aux, 'aux'), (folded, 'folded'))]
    m, a, f = main == y, aux == y, folded == y
    masks = {'both_correct': m & a, 'main_only': m & ~a,
             'aux_only': ~m & a, 'both_wrong': ~m & ~a}
    result = {key: float(mask.mean()) for key, mask in masks.items()}
    result.update({key + '_n': int(mask.sum()) for key, mask in masks.items()})
    agreement = float(np.mean(main == aux))
    labels = np.union1d(main, aux)
    expected = sum(float(np.mean(main == c) * np.mean(aux == c)) for c in labels)
    rescue = conditional_rate(f, masks['aux_only'])
    corruption = conditional_rate(~f, masks['main_only'])
    result.update(
        trials=len(y), main_acc=float(m.mean() * 100), aux_acc=float(a.mean() * 100),
        folded_acc=float(f.mean() * 100), agreement_rate=agreement,
        disagreement_rate=1 - agreement,
        cohens_kappa=(agreement - expected) / (1 - expected) if expected < 1 else None,
        oracle_acc=float((m | a).mean() * 100),
        rescue_rate=rescue, corruption_rate=corruption,
        rescue_gain_pp=float((masks['aux_only'] & f).mean() * 100),
        corruption_loss_pp=float((masks['main_only'] & ~f).mean() * 100),
        both_wrong_rescue_pp=float((masks['both_wrong'] & f).mean() * 100),
        both_correct_loss_pp=float((masks['both_correct'] & ~f).mean() * 100),
        corruption_zero=(corruption == 0 if corruption is not None else None),
    )
    gain = result['folded_acc'] - result['main_acc']
    result['net_folding_gain_pp'] = gain
    result['net_rescue_pp'] = (result['rescue_gain_pp'] - result['corruption_loss_pp']
                             + result['both_wrong_rescue_pp'] - result['both_correct_loss_pp'])
    close(gain, result['net_rescue_pp'], 'Net Folding Gain Decomposition')
    opportunity = result['oracle_acc'] - result['main_acc']
    result['oracle_capture_ratio'] = gain / max(opportunity, EPS) if opportunity > 0 else None
    result['asymmetry_ratio'] = rescue / max(corruption, EPS) if (
        rescue is not None and corruption is not None) else None
    result['rescue_minus_corruption'] = rescue - corruption if (
        rescue is not None and corruption is not None) else None
    return result


def teacher_decomposition(y, student_ce, method, teacher_ce):
    """All corrections/losses, split by correctness of the frozen teacher."""
    y = np.asarray(y)
    s, w, teacher = [prediction_vector(v, y, n) == y for v, n in
                     ((student_ce, 'student_ce'), (method, 'method'), (teacher_ce, 'teacher_ce'))]
    result = dict(
        gain_teacher_correct_pp=float((~s & w & teacher).mean() * 100),
        gain_teacher_wrong_pp=float((~s & w & ~teacher).mean() * 100),
        loss_teacher_wrong_pp=float((s & ~w & ~teacher).mean() * 100),
        loss_teacher_correct_pp=float((s & ~w & teacher).mean() * 100),
        delta_vs_student_ce_pp=float((w.mean() - s.mean()) * 100),
        teacher_correct_n=int(teacher.sum()), teacher_wrong_n=int((~teacher).sum()),
    )
    result['teacher_aligned_net_pp'] = result['gain_teacher_correct_pp'] - result['loss_teacher_correct_pp']
    result['beyond_teacher_net_pp'] = result['gain_teacher_wrong_pp'] - result['loss_teacher_wrong_pp']
    close(result['delta_vs_student_ce_pp'], result['teacher_aligned_net_pp'] +
          result['beyond_teacher_net_pp'], 'Teacher-Alignment Decomposition')
    return result


def conditional_teacher_metrics(y, teacher, predictions):
    correct = teacher == y
    result = {}
    for name, pred in predictions.items():
        prediction_vector(pred, y, name)
        for label, mask in (('correct', correct), ('wrong', ~correct)):
            rate = conditional_rate(pred == y, mask)
            result[f'{name}_acc_teacher_{label}'] = None if rate is None else rate * 100
            result[f'{name}_teacher_{label}_n'] = int(mask.sum())
        result[f'{name}_agreement_teacher_ce'] = float(np.mean(pred == teacher))
    return result


def calibration_metrics(y, *, logits=None, probs=None, mask=None, bins=15):
    """Optional raw-score metrics; absence returns nulls, never inferred scores."""
    missing = dict(raw_logits_retained=False, raw_probabilities_retained=False,
                   ece=None, nll=None, mean_logit_margin=None, mean_entropy=None,
                   deferred='deferred to Step 2 checkpoint runs')
    if logits is None and probs is None:
        return missing
    y = np.asarray(y)
    raw = np.asarray(logits if logits is not None else probs, dtype=float)
    if raw.ndim != 2 or len(raw) != len(y) or not np.isfinite(raw).all():
        raise ValueError('Raw scores must be finite [trial, class] arrays')
    if (y < 0).any() or (y >= raw.shape[1]).any() or raw.shape[1] < 2:
        raise ValueError('Raw score class axis does not match y_true')
    if logits is not None:
        shifted = raw - raw.max(axis=1, keepdims=True)
        logp = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        p = np.exp(logp)
        ordered = np.sort(raw, axis=1)
        margin = ordered[:, -1] - ordered[:, -2]
    else:
        if (raw < 0).any() or not np.allclose(raw.sum(axis=1), 1, atol=1e-7):
            raise ValueError('Invalid retained probabilities')
        p, logp, margin = raw, np.log(np.maximum(raw, np.finfo(float).tiny)), None
    selected = np.ones(len(y), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    result = dict(raw_logits_retained=logits is not None,
                  raw_probabilities_retained=probs is not None, n=int(selected.sum()))
    if not np.any(selected):
        return {**missing, **result, 'deferred': None}
    confidence, correct = p.max(1)[selected], (p.argmax(1) == y)[selected]
    ids = np.minimum((confidence * bins).astype(int), bins - 1)
    ece = sum(float(np.mean(ids == i) * abs(correct[ids == i].mean() -
              confidence[ids == i].mean())) for i in range(bins) if np.any(ids == i))
    result.update(ece=ece, nll=float(-logp[np.arange(len(y)), y][selected].mean()),
                  mean_entropy=float(-(p * logp).sum(1)[selected].mean()),
                  mean_logit_margin=float(margin[selected].mean()) if margin is not None else None)
    return result


def indexed(rows, subjects):
    keys = [(r['subject'], r['seed']) for r in rows]
    expected = {(s, z) for s in range(subjects) for z in SEEDS}
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate subject/seed record')
    if set(keys) != expected:
        raise ValueError(f'Incomplete subject/seed grid: missing={sorted(expected-set(keys))}, '
                         f'extra={sorted(set(keys)-expected)}')
    return dict(zip(keys, rows))


def aggregate_metric(rows, key, subjects):
    grid = indexed(rows, subjects)
    per_seed = {}
    valid = 0
    for z in SEEDS:
        values = [grid[s, z].get(key) for s in range(subjects)]
        values = [v for v in values if v is not None]
        valid += len(values)
        per_seed[str(z)] = float(np.mean(values)) if values else None
    mean = float(np.mean(list(per_seed.values()))) if all(
        v is not None for v in per_seed.values()) else None
    return dict(mean=mean, valid_runs=valid, expected_runs=subjects * len(SEEDS), per_seed=per_seed)


def aggregate(rows, subjects):
    keys = sorted(set().union(*(r.keys() for r in rows)) - {'subject', 'seed'})
    return {k: aggregate_metric(rows, k, subjects) for k in keys}


def paired_ci(rows_a, rows_b, key, subjects):
    if subjects < 2:
        raise ValueError('Subject t-CI requires at least two subjects')
    a, b = indexed(rows_a, subjects), indexed(rows_b, subjects)
    if any(a[k].get(key) is None or b[k].get(key) is None for k in a):
        return dict(mean=None, ci95=None, n=0, reason='undefined/missing paired metric')
    deltas = [float(np.mean([a[s, z][key] - b[s, z][key] for z in SEEDS]))
              for s in range(subjects)]
    mean = float(np.mean(deltas))
    half = float(t.ppf(.975, subjects - 1) * np.std(deltas, ddof=1) / np.sqrt(subjects))
    return dict(mean=mean, ci95=[mean - half, mean + half], n=subjects, df=subjects - 1,
                positive=sum(v > 1e-12 for v in deltas), negative=sum(v < -1e-12 for v in deltas),
                zero=sum(abs(v) <= 1e-12 for v in deltas), subject_deltas=deltas)


def normalize_diagnostic(d):
    """Map aliases only; teacher trial entropy is NOT window entropy."""
    result = {k: d.get(k) for k in DIAGNOSTICS}
    shuffled = d.get('shuffled_kd_loss', d.get('shuffled_loss'))
    result['shuffled_kd_loss'] = shuffled
    real = d.get('real_loss', d.get('kd_loss'))
    result['shuffled_minus_real_gap'] = shuffled - real if shuffled is not None and real is not None else None
    result['auxiliary_to_main_ratio'] = d.get('auxiliary_to_main_ratio', d.get('kd_to_main_ratio'))
    windows = d.get('window_kl_per_bin')
    if windows is not None and len(windows) != 4:
        raise ValueError('Expected exactly four nominal KL bins')
    for i in range(1, 5):
        result[f'window_kl_bin_{i}'] = windows[i-1] if windows is not None else None
    return result


@dataclass
class Artifact:
    doc: dict
    arrays: dict
    source: dict

    @property
    def y(self):
        return self.arrays['y']

    @property
    def uids(self):
        return self.arrays['uids']

    def pred(self, model, role='student'):
        key = model if model in self.arrays else ('big' if role == 'teacher' else 'small')
        return prediction_vector(self.arrays[key], self.y, key)


class Reader:
    """Read immutable bytes, verify referenced digests, retain compact provenance."""
    def __init__(self):
        self.cache = {}
        self.provenance = {}

    def read(self, record):
        path = resolve_local_file(record['path'])
        name = str(path)
        if name not in self.cache:
            raw = path.read_bytes()
            pred_path = resolve_local_file(path.with_name('predictions.npz'))
            pred_raw = pred_path.read_bytes()
            with np.load(io.BytesIO(pred_raw), allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
            doc = json.loads(raw)
            source = dict(path=name, predictions_path=str(pred_path),
                          evaluation_sha256=sha_bytes(raw), predictions_sha256=sha_bytes(pred_raw))
            artifact = Artifact(doc, arrays, source)
            verify_alignment(artifact.uids, artifact.y, artifact.uids, artifact.y, name)
            identity = doc.get('identity', {})
            schema = dict(evaluation_keys=sorted(doc), npz_fields={
                k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in arrays.items()},
                diagnostic_fields=sorted(set().union(*(d.keys() for d in doc.get('diagnostics', [])))),
                identity_sha256=sha_bytes(json.dumps(identity, sort_keys=True).encode()),
                identity={k: identity.get(k) for k in (
                    'protocol', 'source_manifest_sha256', 'train_uid_sha256', 'test_uid_sha256',
                    'frozen_sha256', 'epochs', 'parameters', 'module', 'target_timing')},
                folding_evidence=doc.get('reparameterization'),
                native_initialization_evidence=identity.get('initial'),
                raw_score_field_candidates=raw_candidates(doc, arrays, len(artifact.y)))
            self.cache[name] = artifact
            self.provenance[name] = {**source, **schema}
        artifact = self.cache[name]
        for k in ('evaluation_sha256', 'predictions_sha256'):
            if k not in record or record[k] != artifact.source[k]:
                raise ValueError(f'Source hash mismatch/missing {k}: {path}')
        return artifact

    def verify_unchanged(self):
        for source in self.provenance.values():
            for path_key, hash_key in (('path', 'evaluation_sha256'),
                                      ('predictions_path', 'predictions_sha256')):
                if sha_bytes(Path(source[path_key]).read_bytes()) != source[hash_key]:
                    raise ValueError('Source changed during audit: ' + source[path_key])


def raw_candidates(doc, arrays, trials):
    found = []

    def visit(obj, prefix):
        if isinstance(obj, dict):
            for key, value in obj.items():
                visit(value, prefix + '/' + key)
        elif any(k in prefix.lower() for k in ('logits', 'probs', 'probabilities')) and isinstance(obj, (list, np.ndarray)):
            value = np.asarray(obj)
            if value.ndim == 2 and value.shape[0] == trials:
                found.append(prefix)
    visit(doc, 'evaluation')
    visit(arrays, 'npz')
    return found


def retained_scores(artifact, key):
    result = {}
    for kind, aliases in (('logits', ('logits',)), ('probs', ('probs', 'probabilities'))):
        for alias in aliases:
            for source in (artifact.arrays, artifact.doc):
                if key + '_' + alias in source:
                    result[kind] = source[key + '_' + alias]
                if isinstance(source.get(alias), dict) and key in source[alias]:
                    result[kind] = source[alias][key]
    return result


def read_heads(artifact, student, historical=False):
    arrays = artifact.arrays
    aux_key = next((k for k in (student + '_aux', student + '_aux_fc',
                               student + '_cam_aux') if k in arrays), None)
    if aux_key is None:
        raise ValueError('Missing retained auxiliary head: ' + artifact.source['path'])
    folded_key = next((k for k in (student + '_folded', student + '_reparam') if k in arrays), None)
    if folded_key is None:
        definition = artifact.doc.get('identity', {}).get('avg_head_definition', '')
        if not historical or definition != 'argmax of equal-weight mean main and CAM logits':
            raise ValueError('No literal folding or documented algebraic average prediction')
        folded_key = student + '_avg_head'
    else:
        evidence = artifact.doc.get('reparameterization', {})
        if evidence.get('alpha') != .5 or evidence.get('differing_predictions') != 0:
            raise ValueError('Missing/invalid retained folding evidence')
        if evidence.get('max_abs_logit_diff', math.inf) >= 1e-4:
            raise ValueError('Retained folding logit tolerance failed')
    main = artifact.pred(student)
    aux = prediction_vector(arrays[aux_key], artifact.y, aux_key)
    folded = prediction_vector(arrays[folded_key], artifact.y, folded_key)
    average = student + '_avg_head'
    if average in arrays and not np.array_equal(arrays[average], folded):
        raise ValueError('Folded prediction differs from retained average-head prediction')
    result = head_decomposition(artifact.y, main, aux, folded)
    m, a = main == artifact.y, aux == artifact.y
    quadrants = dict(all=np.ones(len(m), dtype=bool), both_correct=m & a,
                     main_only=m & ~a, aux_only=~m & a, both_wrong=~m & ~a)
    calibration = {name: {q: calibration_metrics(artifact.y, mask=mask,
                    **retained_scores(artifact, key)) for q, mask in quadrants.items()}
                   for name, key in (('main', student), ('aux', aux_key), ('folded', folded_key))}
    return result, (main, aux, folded), dict(main=student, aux=aux_key, folded=folded_key,
        folded_definition='documented algebraic mean of logits' if historical and folded_key == average
        else 'retained literal folded prediction', calibration=calibration)


def cell_rows(cell, method, subjects):
    return indexed(cell['rows'][method], subjects)


def snapshot_inputs():
    inputs, metadata = {}, {}
    for name in INPUTS:
        path = require_report_output(REPORTS_ROOT / name / 'summary.json')
        raw = path.read_bytes()
        read_at = utc_now()
        value = json.loads(raw)
        inputs[name] = value
        metadata[name] = dict(path=str(path), sha256=sha_bytes(raw), bytes=len(raw),
            read_at_utc=read_at, source_updated_unix=value.get('updated_unix', value.get('generated_unix')),
            top_level_keys=sorted(value))
    return inputs, metadata


def complete_cells(matrix):
    """Freeze every complete cell; never use a hand-maintained cell allowlist."""
    selected = [c for c in matrix['cells'] if c['complete']]
    if len(selected) != matrix['complete_cells'] or not selected:
        raise ValueError('Complete-cell count is inconsistent or empty')
    names = [c['pair'] + '/' + c['dataset'] for c in selected]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate matrix cell')
    return selected


def architecture_contrast(cells):
    """Descriptive same-task contrast; no cross-architecture trial computation."""
    names = ('cbramod_ifnet/BNCI2014001', 'cbramod_eegnet/BNCI2014001')
    lookup = {c['cell']: c for c in cells}
    missing = [name for name in names if name not in lookup]
    if missing:
        return dict(status='pending complete cells', missing=missing)
    keys = ('student_ce', 'teacher_ce', 'wcc_main', 's_cam', 'wcc_folded',
            'wcc_minus_student_ce_pp', 'wcc_minus_aux_folded_pp', 'wcc_disagreement',
            'rescue_rate', 'corruption_rate')
    profiles = {name: {k: lookup[name]['metrics'][k]['mean'] for k in keys} for name in names}
    return dict(status='available', cells=profiles,
        ifnet_minus_eegnet_s_cam_pp=profiles[names[0]]['s_cam'] - profiles[names[1]]['s_cam'],
        interpretation='Post-hoc architecture contrast, not an isolated architecture intervention. '
        'Native CE recipes and feature/readout computation differ. A weak EEGNet s_cam and '
        'limited folded gain motivate checking receiver confidence/scale, feature coordinates '
        'and probe/receiver alignment on calibration data in Step 2; none is established here.')


def check_identity(artifact, cell, subject, seed):
    doc, identity = artifact.doc, artifact.doc.get('identity', {})
    for key, expected in (('dataset', cell['dataset']), ('subject', subject), ('seed', seed)):
        observed = doc.get(key, identity.get(key))
        if observed != expected:
            raise ValueError(f'Identity mismatch {key}: {observed} != {expected}')


def add_diagnostics(artifact, base, method, output):
    entries = [d for d in artifact.doc.get('diagnostics', []) if d['epoch'] in EPOCHS]
    if Counter(d['epoch'] for d in entries) != Counter(EPOCHS):
        raise ValueError('Missing/duplicate diagnostic epochs: ' + artifact.source['path'])
    for d in entries:
        if d.get('scope') != 'calibration_training_batch':
            raise ValueError('Unexpected training diagnostic scope')
        output.append(dict(**base, method=method, epoch=d['epoch'],
            scope=d['scope'], gradient_parameter=d.get('gradient_parameter'),
            batch_uid_sha256=d.get('batch_uid_sha256'), **normalize_diagnostic(d)))


def descriptive_correlations(profiles):
    predictors = ('student_ce', 'teacher_minus_student_pp', 'wcc_disagreement',
                  'rescue_minus_corruption', 'training_shuffled_minus_real_gap', 'training_grad_cosine')
    results = []
    groups = {'pooled': profiles}
    groups.update({c: [p for p in profiles if p['cell'] == c] for c in sorted({p['cell'] for p in profiles})})
    for cell, rows in groups.items():
        for predictor in predictors:
            values = [(p[predictor], p['wcc_minus_student_ce_pp']) for p in rows
                      if p.get(predictor) is not None]
            n = len(values)
            rho = pvalue = None
            reason = None
            if n < 3 or len({v[0] for v in values}) < 2 or len({v[1] for v in values}) < 2:
                reason = 'insufficient n or constant values'
            else:
                test = spearmanr(*zip(*values))
                rho, pvalue = float(test.statistic), float(test.pvalue)
            results.append(dict(cell=cell, predictor=predictor, outcome='wcc_minus_student_ce_pp',
                n=n, rho=rho, pvalue=pvalue, reason=reason,
                interpretation='descriptive/exploratory; asymptotic two-sided p; unadjusted; '
                'pooled rows can repeat people across datasets/pairs and are not independent'))
    return results


def mean_available(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def execute():
    started, started_clock = utc_now(), time.monotonic()
    inputs, snapshots = snapshot_inputs()
    matrix = inputs[INPUTS[0]]
    selected = complete_cells(matrix)
    names = [c['pair'] + '/' + c['dataset'] for c in selected]
    if not set(inputs[INPUTS[1]]['pairs']).issubset(names):
        raise ValueError('Historical anchor missing from completed matrix cells')
    reader = Reader()
    cells, all_profiles, all_diagnostics, flat_heads, flat_transfer = [], [], [], [], []
    alignment_checks = 0
    for cell in selected:
        cell_name = cell['pair'] + '/' + cell['dataset']
        subjects = SUBJECTS[cell['dataset']]
        expected = subjects * len(SEEDS)
        if cell['expected_per_arm'] != expected or any(
                cell['completed_per_arm'][arm] != expected for arm in ARMS.values()):
            raise ValueError('Completed-cell arm counts do not match expected grid')
        teacher, student = cell['pair'].split('_')
        groups = {k: cell_rows(cell, v, subjects) for k, v in
                  {**ARMS, 'Student CE': 'student_ce', 'Teacher CE': 'teacher_ce'}.items()}
        historical = inputs[INPUTS[1]]['pairs'].get(cell_name)
        old = inputs[INPUTS[2]]['pairs'].get(cell_name)
        if historical:
            if old is None:
                raise ValueError('Missing historical anchor summary')
            groups.update({name: indexed(historical['methods'][name]['rows'], subjects)
                           for name in ('WCC-KD v1', 'CE+CAM')})
            anchor_nocam = indexed(historical['methods']['WCC-KD no_cam']['rows'], subjects)
            for key, row in groups['WCC no_cam'].items():
                for field in ('evaluation_sha256', 'predictions_sha256'):
                    if row['source'][field] != anchor_nocam[key]['source'][field]:
                        raise ValueError('Anchor summaries reference different no_cam artifacts')
            old_v1 = indexed(old['methods']['window_cam_kd']['rows'], subjects)
            for key, row in groups['WCC-KD v1'].items():
                for field in ('evaluation_sha256', 'predictions_sha256'):
                    if row['source'][field] != old_v1[key]['source'][field]:
                        raise ValueError('Historical summaries reference different WCC v1 artifacts')
        run_rows, head_rows, transfers, conditions, diag_rows = [], {}, {}, [], []
        for subject in range(subjects):
            for seed in SEEDS:
                key = subject, seed
                base = dict(cell=cell_name, pair=cell['pair'], dataset=cell['dataset'],
                            subject=subject, seed=seed)
                artifacts = {method: reader.read(rows[key]['source']) for method, rows in groups.items()}
                anchor = artifacts['Student CE']
                for method, artifact in artifacts.items():
                    check_identity(artifact, cell, subject, seed)
                    verify_alignment(anchor.uids, anchor.y, artifact.uids, artifact.y,
                                     cell_name + '/' + method + f'/{subject}/{seed}')
                    alignment_checks += 1
                y = anchor.y
                student_ce = anchor.pred(student)
                teacher_ce = artifacts['Teacher CE'].pred(teacher, 'teacher')
                main_direct = artifacts['Direct fc KD'].pred(student)
                for method in ARMS:
                    observed = artifacts[method].pred(teacher, 'teacher')
                    if not np.array_equal(observed, teacher_ce):
                        raise ValueError('Teacher prediction differs from frozen CE: ' + method)
                metrics = dict(student_ce=float(np.mean(student_ce == y) * 100),
                    teacher_ce=float(np.mean(teacher_ce == y) * 100),
                    direct_fc_kd=float(np.mean(main_direct == y) * 100))
                for label, array in (('student_ce', student_ce), ('teacher_ce', teacher_ce),
                                     ('direct_fc_kd_gated', main_direct)):
                    close(float(np.mean(array == y) * 100), groups[{'student_ce': 'Student CE', 'teacher_ce': 'Teacher CE',
                                               'direct_fc_kd_gated': 'Direct fc KD'}[label]][key]['accuracy'],
                          'Summary accuracy vs retained predictions')
                endpoints, details, scores = {}, {}, {}
                for method in ('WCC no_cam', 'Aux-FC', 'WCC-KD v1', 'CE+CAM'):
                    if method not in artifacts:
                        continue
                    artifact = artifacts[method]
                    values, preds, detail = read_heads(artifact, student, historical=method == 'WCC-KD v1')
                    head_rows.setdefault(method, []).append(dict(subject=subject, seed=seed, **values))
                    endpoints[method], details[method], scores[method] = preds, detail, values
                    if method in ARMS:
                        close(values['folded_acc'], groups[method][key]['accuracy'], 'Folded summary accuracy')
                        close(values['main_acc'], groups[method][key]['main']['accuracy'], 'Main summary accuracy')
                        close(values['aux_acc'], groups[method][key]['aux']['accuracy'], 'Auxiliary summary accuracy')
                    else:
                        retained = groups[method][key]['student']
                        for measured, saved in (('main_acc', 'accuracy'), ('aux_acc', 'cam_aux_accuracy'),
                                                ('folded_acc', 'avg_head_accuracy')):
                            close(values[measured], retained[saved], 'Historical endpoint accuracy')
                    if method != 'CE+CAM':
                        add_diagnostics(artifact, base, method, diag_rows)
                add_diagnostics(artifacts['Direct fc KD'], base, 'Direct fc KD', diag_rows)
                wmain, scam, wfolded = endpoints['WCC no_cam']
                amain, auxfc, afolded = endpoints['Aux-FC']
                for method, pred in (('WCC no_cam', wfolded), ('Aux-FC', afolded), ('Direct fc KD', main_direct)):
                    values = teacher_decomposition(y, student_ce, pred, teacher_ce)
                    transfers.setdefault(method, []).append(dict(subject=subject, seed=seed, **values))
                conditional = conditional_teacher_metrics(y, teacher_ce, dict(
                    student_ce=student_ce, s_cam=scam, wcc_main=wmain, wcc_folded=wfolded, aux_fc=auxfc,
                    aux_folded=afolded, direct_fc_kd=main_direct))
                conditions.append(dict(subject=subject, seed=seed, **conditional))
                wcc = scores['WCC no_cam']
                metrics.update(teacher_minus_student_pp=metrics['teacher_ce'] - metrics['student_ce'],
                    aux_main=scores['Aux-FC']['main_acc'], aux_fc=scores['Aux-FC']['aux_acc'],
                    aux_folded=scores['Aux-FC']['folded_acc'],
                    wcc_main=wcc['main_acc'], s_cam=wcc['aux_acc'], wcc_folded=wcc['folded_acc'],
                    wcc_minus_student_ce_pp=wcc['folded_acc'] - metrics['student_ce'],
                    wcc_minus_aux_folded_pp=wcc['folded_acc'] - scores['Aux-FC']['folded_acc'],
                    wcc_minus_direct_pp=wcc['folded_acc'] - metrics['direct_fc_kd'],
                    wcc_minus_main_pp=wcc['net_folding_gain_pp'],
                    wcc_disagreement=wcc['disagreement_rate'], rescue_rate=wcc['rescue_rate'],
                    corruption_rate=wcc['corruption_rate'], net_rescue_pp=wcc['net_rescue_pp'],
                    rescue_minus_corruption=wcc['rescue_minus_corruption'],
                    beyond_teacher_net_pp=transfers['WCC no_cam'][-1]['beyond_teacher_net_pp'])
                windows = artifacts['WCC no_cam'].arrays.get(student + '_cam_windows')
                if windows is not None and windows.shape != (len(y), 4):
                    raise ValueError('Invalid retained nominal bin predictions')
                for i in range(4):
                    metrics[f'nominal_feature_bin_{i+1}_acc'] = (
                        float(np.mean(windows[:, i] == y) * 100) if windows is not None else None)
                active = [r for r in diag_rows if r['subject'] == subject and r['seed'] == seed
                          and r['method'] == 'WCC no_cam' and r['epoch'] in (20, 50, 100)]
                for metric in ('shuffled_minus_real_gap', 'grad_cosine'):
                    metrics['training_' + metric] = mean_available([r[metric] for r in active])
                run_rows.append(dict(**base, **metrics, heads=scores, teacher_conditionals=conditional,
                    transfer={m: v[-1] for m, v in transfers.items()}, head_fields=details,
                    sources={m: a.source for m, a in artifacts.items()}))
        profiles = []
        metric_keys = list(metrics)
        for subject in range(subjects):
            rows = [r for r in run_rows if r['subject'] == subject]
            profile = dict(cell=cell_name, pair=cell['pair'], dataset=cell['dataset'], subject=subject,
                           seeds=','.join(map(str, SEEDS)))
            for metric in metric_keys:
                profile[metric] = mean_available([r[metric] for r in rows])
                profile[metric + '_valid_seeds'] = sum(r[metric] is not None for r in rows)
            profile['gain_positive_seeds'] = sum(r['wcc_minus_student_ce_pp'] > 1e-12 for r in rows)
            profile['gain_negative_seeds'] = sum(r['wcc_minus_student_ce_pp'] < -1e-12 for r in rows)
            profiles.append(profile)
        head_summary = {method: aggregate(rows, subjects) for method, rows in head_rows.items()}
        transfer_summary = {method: aggregate(rows, subjects) for method, rows in transfers.items()}
        metric_rows = [{k: r[k] for k in ('subject', 'seed', *metric_keys)} for r in run_rows]
        zero_rows = [dict(subject=r['subject'], seed=r['seed'], **{m: 0. for m in metric_keys})
                     for r in run_rows]
        contrasts = {k: paired_ci(metric_rows, zero_rows, k, subjects) for k in
                     ('wcc_minus_student_ce_pp', 'wcc_minus_aux_folded_pp', 'wcc_minus_direct_pp',
                      'wcc_minus_main_pp', 'beyond_teacher_net_pp')}
        for method, rows in head_rows.items():
            zero = [{**r, 'folded_acc': r['main_acc']} for r in rows]
            contrasts[method + ' folded_minus_main_pp'] = paired_ci(rows, zero, 'folded_acc', subjects)
            flat_heads.append(dict(cell=cell_name, method=method,
                **{k: v['mean'] for k, v in head_summary[method].items()},
                **{k + '_valid_runs': v['valid_runs'] for k, v in head_summary[method].items()},
                gain_ci95_low=contrasts[method + ' folded_minus_main_pp']['ci95'][0],
                gain_ci95_high=contrasts[method + ' folded_minus_main_pp']['ci95'][1]))
        for method, rows in transfers.items():
            zero = [{**r, 'delta_vs_student_ce_pp': 0.} for r in rows]
            ci = paired_ci(rows, zero, 'delta_vs_student_ce_pp', subjects)
            contrasts[method + ' minus Student CE'] = ci
            flat_transfer.append(dict(cell=cell_name, method=method,
                **{k: v['mean'] for k, v in transfer_summary[method].items()},
                ci95_low=ci['ci95'][0], ci95_high=ci['ci95'][1],
                **{k: v['mean'] for k, v in aggregate(conditions, subjects).items()}))
        dynamics, anchor_comparison, ce_cam_comparison = {}, {}, {}
        for method in sorted({r['method'] for r in diag_rows}):
            dynamics[method] = {str(epoch): aggregate([
                {k: r[k] for k in ('subject', 'seed', *DIAGNOSTICS)}
                for r in diag_rows if r['method'] == method and r['epoch'] == epoch], subjects)
                for epoch in EPOCHS}
        if historical:
            for metric in ('folded_acc', 'main_acc', 'aux_acc', 'agreement_rate',
                           'rescue_rate', 'corruption_rate', 'rescue_minus_corruption', 'asymmetry_ratio'):
                anchor_comparison[metric] = paired_ci(head_rows['WCC no_cam'], head_rows['WCC-KD v1'], metric, subjects)
                ce_cam_comparison[metric] = paired_ci(head_rows['WCC no_cam'], head_rows['CE+CAM'], metric, subjects)
            for epoch in EPOCHS:
                for metric in DIAGNOSTICS:
                    anchor_comparison[f'epoch_{epoch}_{metric}'] = paired_ci(
                        [r for r in diag_rows if r['method'] == 'WCC no_cam' and r['epoch'] == epoch],
                        [r for r in diag_rows if r['method'] == 'WCC-KD v1' and r['epoch'] == epoch], metric, subjects)
        ranked = sorted(profiles, key=lambda r: r['wcc_minus_student_ce_pp'], reverse=True)
        targets = dict(top_gain=[r for r in ranked if r['wcc_minus_student_ce_pp'] > 1e-12][:3],
                       failures=sorted([r for r in ranked if r['wcc_minus_student_ce_pp'] < -1e-12],
                                       key=lambda r: r['wcc_minus_student_ce_pp']),
                       criterion='post-hoc descriptive ranking of 3-seed mean test delta; '
                       'Step 2 diagnostic coverage only, never hyperparameter/checkpoint selection')
        cells.append(dict(cell=cell_name, subjects=subjects, runs=expected, historical_anchor=bool(historical),
            metrics=aggregate(metric_rows, subjects), head_diversity=head_summary,
            teacher_transfer=transfer_summary, teacher_conditionals=aggregate(conditions, subjects),
            paired_contrasts=contrasts, training_dynamics=dynamics,
            nocam_minus_v1=anchor_comparison, nocam_minus_ce_cam=ce_cam_comparison,
            step2_targets=targets, run_rows=run_rows))
        all_profiles.extend(profiles)
        all_diagnostics.extend(diag_rows)
        print(f'Audited {cell_name}: {expected} aligned subject/seed runs', flush=True)
    reader.verify_unchanged()
    summary = dict(version=1, snapshot_started_utc=started, snapshot_completed_utc=utc_now(),
        snapshot_definition='Cells complete in every arm in the all45 summary bytes read at runtime; '
        'later queue completions are outside this frozen snapshot.',
        completed_cell_count=len(cells), total_cell_count=len(matrix['cells']), completed_cells=names,
        source_snapshots=snapshots, source_summary_changed_since_snapshot={
            name: sha_bytes(Path(meta['path']).read_bytes()) != meta['sha256'] for name, meta in snapshots.items()},
        source_summary_reported_complete_jobs=matrix['complete_jobs'],
        completed_subject_seed_groups=sum(c['runs'] for c in cells), alignment_checks=alignment_checks,
        alignment_mismatches=0, algebraic_identity_tolerance=1e-9, seeds=list(SEEDS),
        aggregation=AGGREGATION, bins='nominal feature-coordinate bins; NOT validated temporal localization',
        calibration_policy='15 equal-width confidence bins; ECE in 0–1, NLL/entropy in nats; '
        'mean logit margin is top1 minus top2; no logits inferred from hard predictions',
        resource_audit=dict(cpu_thread_environment={k: os.environ[k] for k in THREAD_KEYS},
            nice=os.getpriority(os.PRIO_PROCESS, 0),
            # Report this audit's own import footprint, not unrelated modules
            # another pytest test already loaded into the shared interpreter.
            torch_imported=False,
            process_threads=len(list(Path('/proc/self/task').iterdir())),
            cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'], gpu_calls=0, retraining_calls=0,
            elapsed_seconds=time.monotonic() - started_clock),
        audit_code_sha256=sha_bytes(Path(__file__).read_bytes()),
        storage_code_sha256=sha_bytes((Path(__file__).resolve().parents[1] / 'experiments/storage.py').read_bytes()),
        architecture_contrast=architecture_contrast(cells),
        cells=cells, subject_profiles=all_profiles, correlations=descriptive_correlations(all_profiles),
        descriptive_cell_counts=dict(
            positive_delta_vs_ce=sum(c['metrics']['wcc_minus_student_ce_pp']['mean'] > 0 for c in cells),
            positive_subject_ci_vs_ce=sum(c['paired_contrasts']['wcc_minus_student_ce_pp']['ci95'][0] > 0 for c in cells),
            negative_subject_ci_vs_ce=sum(c['paired_contrasts']['wcc_minus_student_ce_pp']['ci95'][1] < 0 for c in cells)),
        source_artifacts=reader.provenance, limitations=LIMITATIONS)
    raw = [p['raw_score_field_candidates'] for p in reader.provenance.values()]
    summary['raw_logits_retained'] = any('logits' in k for fields in raw for k in fields)
    summary['raw_probabilities_retained'] = any(('probs' in k or 'probabilities' in k) for fields in raw for k in fields)
    summary['raw_score_status'] = ('retained raw fields audited per run' if any(raw) else
                                 'raw_logits_retained: false (deferred to Step 2 checkpoint runs)')
    return summary, flat_heads, flat_transfer, all_diagnostics, all_profiles


LIMITATIONS = [
    'Zero retraining and no GPU/model/checkpoint/EEG access. Only saved evaluation JSON/NPZ '
    'artifacts are read; existing queues and all historical files are untouched.',
    'Correcting a trial where frozen Teacher CE is wrong is a beyond-teacher correction, '
    'consistent with structural regularization/variance reduction but not proof of either. '
    'The detached WCC probe is not Teacher CE; it may have different errors. '
    'Teacher-correct gains alone do not prove teacher-to-student knowledge transfer.',
    'WCC and Aux/Direct differ in probe/target and receiver computation; their comparison '
    'does not isolate temporal weight sharing. CE+CAM is a single-model label-supervised control.',
    'Nominal feature-coordinate bins are NOT validated temporal localization; receptive '
    'fields/global attention can span bins. Pointwise linear readout then averaging is an '
    'average-feature linear classifier. New all45 predictions omit test bin predictions, '
    'so unavailable bin accuracies stay null.',
    'Diagnostics are one calibration training batch at each saved epoch. Cosine and norm '
    'ratio concern effective-weight KD vs main CE on the first trainable weight tensor, '
    'not whole-network or CAM-CE gradients. Epochs 1/10 have zero KD weight and undefined '
    'cosine. Direct/Aux have no saved shuffled loss, window entropy/KL or probe accuracy; '
    'new all45 WCC omits teacher_probe_acc. These quantities cannot be reconstructed.',
    'Positive shuffled-minus-real gap is consistent with trial-specific alignment relative '
    'to a cyclic one-row permutation of targets AND gates. It is neither a randomized '
    'significance test nor proof of knowledge transfer; gates/marginals and batch composition matter.',
    'Historical v1 uses documented saved equal-logit average argmax; this audit does not '
    'rerun literal folding on missing checkpoints. Native folding evidence for other arms '
    'is retained historical evidence, not a new forward computation.',
    'Undefined conditional rates (empty quadrant) and kappa (degenerate marginals) stay '
    'null with counts. Asymmetry ratios use eps=1e-12 and can be enormous for zero corruption; '
    'inspect rescue-minus-corruption and opportunity counts, not the ratio alone.',
    'Subject t intervals and Spearman p-values are two-sided, unadjusted and exploratory. '
    'Pooled subject-cell rows can repeat people and datasets and are not independent; '
    'baseline-vs-change correlations also have mathematical coupling. Observational '
    'correlations and these error decompositions are not causal proof.',
    'Outer-test subject rankings are explicitly post-hoc descriptive targets for diagnostic '
    'coverage in Step 2, not method, checkpoint or hyperparameter selection. Any new '
    'probe fitting or tuning must use calibration/internal validation only. No retained '
    'checkpoint availability is assumed or new training authorized.',
    'ECE/NLL, confidence/margins, feature/gradient recomputation and neurophysiology '
    'require raw scores or retained checkpoints in Step 2; no numbers are fabricated here.',
]


def fmt(value, digits=2):
    return 'NA' if value is None else f'{value:.{digits}f}'


def mean(cell, section, method, metric):
    return cell[section][method][metric]['mean']


def format_ci(value):
    if value['mean'] is None:
        return 'NA'
    def signed(v):
        return f'{v:+.6f}' if 0 < abs(v) < .005 else f'{v:+.2f}'
    return f"{signed(value['mean'])} [{signed(value['ci95'][0])}, {signed(value['ci95'][1])}]"


def markdown_report(summary):
    lines = ['# WCC no_cam Folded — Step 1 interpretability audit', '',
        f"Snapshot: **{summary['completed_cell_count']}/{summary['total_cell_count']} complete cells**, "
        f"{summary['completed_subject_seed_groups']} subject/seed groups; read started "
        f"{summary['snapshot_started_utc']}. Exact per-source read timestamps and SHA256s are in summary.json.", '',
        f"All {summary['alignment_checks']} artifact alignments passed ordered UID and label parity; "
        'both decomposition identities passed at 1e-9. CPU threads=1, nice=10; zero GPU use and zero retraining.',
        '', AGGREGATION, '', '**Descriptive final-test audit; no causal mechanism claim.**', '',
        '## 1. Accuracy and structural head diversity', '',
        '| Cell | Student CE | Teacher CE | Direct | Aux Folded | WCC Main | s_cam | WCC Folded | Δ CE [95% CI] | Δ Aux [95% CI] |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|---|']
    for c in summary['cells']:
        m = c['metrics']
        values = [m[k]['mean'] for k in ('student_ce', 'teacher_ce', 'direct_fc_kd',
                  'aux_folded', 'wcc_main', 's_cam', 'wcc_folded')]
        lines.append('| ' + ' | '.join([c['cell']] + [fmt(v) for v in values] +
            [format_ci(c['paired_contrasts'][k]) for k in
             ('wcc_minus_student_ce_pp', 'wcc_minus_aux_folded_pp')]) + ' |')
    counts = summary['descriptive_cell_counts']
    lines += ['', 'Accuracy in %, deltas in pp. Intervals pair subjects after seed averaging; '
        'small nonzero endpoints retain six decimals to preserve their sign. '
        f"WCC Folded has a positive CE delta in {counts['positive_delta_vs_ce']}/{len(summary['cells'])} cells; "
        f"{counts['positive_subject_ci_vs_ce']} subject CIs lie strictly above zero and "
        f"{counts['negative_subject_ci_vs_ce']} strictly below zero. These are descriptive cell counts.", '',
        '| Cell / method | Disagree (%) | Main / Aux / Folded (%) | Oracle (%) | Rescue / corruption (%) | Rescue − corruption (pp conditional) | Net folding Δ [95% CI] |',
        '|---|---:|---|---:|---|---:|---|']
    for c in summary['cells']:
        for method in c['head_diversity']:
            h = {k: v['mean'] for k, v in c['head_diversity'][method].items()}
            percent = lambda k: fmt(h[k] * 100 if h[k] is not None else None)
            lines.append('| ' + ' | '.join([c['cell'] + ' / ' + method,
                percent('disagreement_rate'), ' / '.join(fmt(h[k]) for k in ('main_acc', 'aux_acc', 'folded_acc')),
                fmt(h['oracle_acc']), percent('rescue_rate') + ' / ' + percent('corruption_rate'),
                percent('rescue_minus_corruption'), format_ci(c['paired_contrasts'][method + ' folded_minus_main_pp'])]) + ' |')
    lines += ['', 'All four correctness quadrants, kappa, oracle capture, exact rescue/corruption '
        'contributions and epsilon-based asymmetry ratios are in cell_disagreement.csv and summary.json. '
        'Conditional rates average defined runs with valid counts; they are not ratios of pooled counts. '
        'Rescue-minus-corruption and asymmetry require both quadrants to be nonempty, so their '
        'joint-valid run set can differ from the individual rate run sets.', '',
        '**Raw scores:** ' + summary['raw_score_status'] + '. No hard-prediction confidence proxy is used.', '',
        '## 2. Teacher-aligned and beyond-teacher corrections', '',
        '| Cell / method | Gain T correct | Gain T wrong | Loss T wrong | Loss T correct | Beyond-teacher net | Total Δ CE [95% CI] |',
        '|---|---:|---:|---:|---:|---:|---|']
    for c in summary['cells']:
        for method, values in c['teacher_transfer'].items():
            numbers = [values[k]['mean'] for k in ('gain_teacher_correct_pp', 'gain_teacher_wrong_pp',
                'loss_teacher_wrong_pp', 'loss_teacher_correct_pp', 'beyond_teacher_net_pp')]
            lines.append('| ' + ' | '.join([c['cell'] + ' / ' + method] + [fmt(v) for v in numbers] +
                [format_ci(c['paired_contrasts'][method + ' minus Student CE'])]) + ' |')
    lines += ['', 'All contributions are unconditional pp. Total = gain(T correct) + gain(T wrong) '
        '− loss(T wrong) − loss(T correct). Teacher-conditioned head accuracies and agreements '
        'are in teacher_transfer_breakdown.csv. Beyond-teacher corrections are compatible with '
        'regularization/variance reduction; they do not establish it, especially because WCC uses a separate teacher probe.', '',
        '## 3. Calibration training dynamics', '',
        'All epochs 1,10,20,50,100, cells and arms are in training_diagnostics.csv (run and cell_mean '
        'rows, with valid-run counts). Direct/Aux shuffled loss and window diagnostics are absent. '
        'New all45 WCC probe accuracy is absent. Epoch 1/10 weighted KD cosine is undefined.', '',
        '| Cell / WCC no_cam epoch | KD | Shuffle − real | Gate | Grad cosine | KD/main ratio |',
        '|---|---:|---:|---:|---:|---:|']
    for c in summary['cells']:
        for epoch in EPOCHS:
            d = c['training_dynamics']['WCC no_cam'][str(epoch)]
            lines.append('| ' + ' | '.join([c['cell'] + f' / {epoch}'] + [fmt(d[k]['mean'], 4) for k in
                ('kd_loss', 'shuffled_minus_real_gap', 'mean_gate', 'grad_cosine', 'auxiliary_to_main_ratio')]) + ' |')
    lines += ['', 'Historical anchors, **no_cam minus v1** (paired subject estimates; cosine and ratio '
        'are effective KD on the recorded first weight tensor, not total auxiliary supervision):', '',
        '| Anchor | Folded Δ pp [CI] | Main Δ pp [CI] | Agreement Δ [CI] | Rescue−corruption Δ [CI] | Epoch100 cosine Δ [CI] | Epoch100 ratio Δ [CI] |',
        '|---|---|---|---|---|---|---|']
    for c in summary['cells']:
        a = c['nocam_minus_v1']
        if a:
            lines.append('| ' + ' | '.join([c['cell']] + [format_ci(a[k]) for k in
                ('folded_acc', 'main_acc', 'agreement_rate', 'rescue_minus_corruption',
                 'epoch_100_grad_cosine', 'epoch_100_auxiliary_to_main_ratio')]) + ' |')
    lines += ['', 'Agreement/asymmetry differences above are in 0–1 rate units. All epoch contrasts '
        'are retained in JSON. Removing CAM CE may alter shared trajectories, clipping and probe '
        'targets; the saved KD-gradient diagnostics do not isolate CAM-CE gradient conflict.', '',
        'Historical anchors, **no_cam minus CE+CAM** (single-model label-supervised control):', '',
        '| Anchor | Main Δ pp [95% CI] | Folded Δ pp [95% CI] |', '|---|---|---|']
    for c in summary['cells']:
        a = c['nocam_minus_ce_cam']
        if a:
            lines.append('| ' + ' | '.join([c['cell'], format_ci(a['main_acc']),
                                           format_ci(a['folded_acc'])]) + ' |')
    lines += ['',
        '## 4. Subject heterogeneity and Step 2 coverage', '',
        'Spearman correlations are **descriptive/exploratory**: subjects averaged across seeds, '
        'two-sided asymptotic p-values, no multiplicity adjustment. Pooled rows may repeat people; '
        'pooled p-values do not support independent-subject inference. Training predictors average '
        'saved active epochs 20,50,100 before averaging seeds.', '',
        '| Cell | Predictor | n | Spearman ρ | p |', '|---|---|---:|---:|---:|']
    for r in summary['correlations']:
        lines.append('| ' + ' | '.join([r['cell'], r['predictor'], str(r['n']), fmt(r['rho'], 3), fmt(r['pvalue'], 4)]) + ' |')
    contrast = summary['architecture_contrast']
    lines += ['', '**Architecture contrast: CBraMod/IFNet vs CBraMod/EEGNet, BNCI2014001.**', '']
    if contrast['status'] == 'available':
        lines += ['| Cell | CE (%) | s_cam (%) | Folded (%) | Folded − CE (pp) |',
                  '|---|---:|---:|---:|---:|']
        for name, values in contrast['cells'].items():
            lines.append('| ' + ' | '.join([name] + [fmt(values[k]) for k in
                ('student_ce', 's_cam', 'wcc_folded', 'wcc_minus_student_ce_pp')]) + ' |')
        lines += ['', f"IFNet − EEGNet s_cam: {contrast['ifnet_minus_eegnet_s_cam_pp']:+.2f} pp. "
                  + contrast['interpretation']]
    else:
        lines.append('Pending complete cells: ' + ', '.join(contrast['missing']))
    lines += ['', 'Post-hoc subject targets (zero-based s; three-seed mean Δ WCC Folded − Student CE, pp). '
        'These cover both gains and failures for later interpretation, never test-driven model tuning.', '',
        '| Cell | Top gains | All negative gains |', '|---|---|---|']
    for c in summary['cells']:
        target = c['step2_targets']
        render = lambda rows: ', '.join(f"s{r['subject']} {r['wcc_minus_student_ce_pp']:+.2f}"
                                       for r in rows) or 'none'
        lines.append('| ' + ' | '.join([c['cell'], render(target['top_gain']), render(target['failures'])]) + ' |')
    lines += ['', 'Four nominal feature-coordinate bin accuracies are reported only where saved '
        '(historical anchors). Newer all45 test-bin entries remain blank; nominal bins ≠ validated '
        'temporal localization.', '', '## Limits and Step 2 requirements', '']
    lines.extend('- ' + v for v in summary['limitations'])
    lines += ['', 'Step 2 should first inventory retained checkpoints, then predeclare calibration-only '
        'confidence, gradient and feature/probe controls for gain/failure coverage. No checkpoint '
        'recreation, new fitting or experiment launch is authorized by this audit. Sources and '
        'ordered-trial verification records are fully traceable in summary.json.']
    return '\n'.join(lines) + '\n'


def csv_text(rows):
    stream = io.StringIO()
    fields = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def write_reports(summary, heads, transfer, diagnostics, profiles):
    diagnostic_rows = [{'row_level': 'run', **r} for r in diagnostics]
    for c in summary['cells']:
        for method, epochs in c['training_dynamics'].items():
            for epoch, metrics in epochs.items():
                diagnostic_rows.append(dict(row_level='cell_mean', cell=c['cell'], method=method, epoch=int(epoch),
                    **{k: v['mean'] for k, v in metrics.items()},
                    **{k + '_valid_runs': v['valid_runs'] for k, v in metrics.items()}, expected_runs=c['runs']))
    contents = {
        'summary.json': json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
        'cell_disagreement.csv': csv_text(heads),
        'teacher_transfer_breakdown.csv': csv_text(transfer),
        'training_diagnostics.csv': csv_text(diagnostic_rows),
        'subject_profiles.csv': csv_text(profiles), 'report.md': markdown_report(summary),
    }
    for name, content in contents.items():
        path = require_report_output(REPORT_DIR / name)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + '.tmp')
        temporary.write_text(content, encoding='utf-8')
        temporary.replace(path)


def main():
    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise RuntimeError('Run this audit with nice -n 10 (or lower scheduling priority)')
    if 'torch' in sys.modules:
        raise RuntimeError('Standalone audit must not import torch or initialize CUDA')
    reports = execute()
    write_reports(*reports)
    print(json.dumps(dict(completed_cells=reports[0]['completed_cell_count'], report_dir=str(REPORT_DIR),
                          alignment_mismatches=0, raw_logits_retained=reports[0]['raw_logits_retained'])))


if __name__ == '__main__':
    main()
