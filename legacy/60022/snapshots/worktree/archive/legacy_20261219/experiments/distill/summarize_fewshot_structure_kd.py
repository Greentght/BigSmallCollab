"""Summarize few-shot structure-KD outputs and historical CE/KD references."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any

import numpy as np
import yaml
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.utils import get_column_letter
from scipy.stats import wilcoxon

from experiments.storage import PROJECT_ROOT, REPORTS_ROOT, require_report_output


DATASETS = ('BNCI2014004', 'BNCI2014001', 'BNCI2014001-4',
            'BNCI2015001', 'AlexMI')
TEACHERS = ('mirepnet', 'cbramod')
STUDENTS = ('ifnet', 'eegnet', 'adfcnn')
METHODS = ('kd_proto', 'kd_relation', 'ea_kd')
EXPECTED_FIELDS = {
    'protocol', 'seed', 'subject', 'n_test', 'train_uid_sha256',
    'test_uid_sha256', 'lambda_kd', 'temperature', 'epochs', 'lr',
    'batch_size', 'weight_decay', 'optimizer', 'scheduler',
}


def _atomic_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path = require_report_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f'.{path.name}.', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            for row in rows:
                writer.writerow({
                    key: ('' if isinstance(value, (float, np.floating)) and
                          not np.isfinite(value) else value)
                    for key, value in row.items()
                })
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def _number(value, default=np.nan):
    try:
        result = float(value)
        return result if np.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def _expected_subject_count(resolved, dataset):
    return len(resolved['dataset_configs'][dataset]['keys'])


def _expected_subject_ids(resolved, dataset):
    return [int(key) + 1 for key in resolved['dataset_configs'][dataset]['keys']]


def _aggregate_records(records: list[dict[str, Any]], subject_count: int,
                       expected_seeds: list[int], value_key: str,
                       subject_ids: list[int] | None = None) -> dict[str, Any]:
    expected_subject_ids = list(subject_ids or range(1, subject_count + 1))
    by_seed_subject: dict[tuple[int, int], list[float]] = {}
    duplicate_count = 0
    for row in records:
        try:
            seed, subject = int(row['seed']), int(row['subject'])
            value = _number(row.get(value_key))
        except (KeyError, TypeError, ValueError):
            continue
        if not np.isfinite(value):
            continue
        key = (seed, subject)
        if key in by_seed_subject:
            duplicate_count += 1
        else:
            by_seed_subject[key] = [value]
    per_seed = {}
    missing = []
    for seed in expected_seeds:
        values = [by_seed_subject[(seed, subject)][0]
                  for subject in expected_subject_ids
                  if (seed, subject) in by_seed_subject]
        if len(values) != subject_count:
            missing.append({'seed': seed, 'subjects_missing': [
                subject for subject in expected_subject_ids
                if (seed, subject) not in by_seed_subject]})
        if values:
            per_seed[str(seed)] = float(np.mean(values))
    complete = (not missing and not duplicate_count and
                len(per_seed) == len(expected_seeds))
    subject_means = {}
    if complete:
        for subject in expected_subject_ids:
            subject_means[str(subject)] = float(np.mean([
                by_seed_subject[(seed, subject)][0] for seed in expected_seeds]))
        aggregate = float(np.mean([per_seed[str(seed)] for seed in expected_seeds]))
    else:
        aggregate = np.nan
    return {
        'aggregate': aggregate,
        'per_seed': per_seed,
        'subject_means': subject_means,
        'complete': bool(complete),
        'expected_cells': int(subject_count * len(expected_seeds)),
        'observed_cells': int(len(by_seed_subject)),
        'duplicates': int(duplicate_count),
        'missing': missing,
    }


def _historical_file(results_root: Path, dataset: str, teacher: str,
                     student: str) -> Path:
    return results_root / f'{dataset}_fewshot_distill_{teacher}_to_{student}.csv'


def _historical_candidates(results_root: Path) -> list[Path]:
    # These two result archives contain per-subject config/UID fields. Prefer
    # the lam05 archive as the canonical copy; compact pair CSVs remain useful
    # as score-only references for other teacher/student pairs.
    return [
        results_root / 'distill/distill_mi_lam05/results_per_run.csv',
        results_root / 'distill/distill_mi/results_per_run.csv',
    ]


def _normalise_historical_row(row: dict[str, str]) -> dict[str, Any]:
    value = dict(row)
    aliases = {
        'lambda_kd': ('lambda_kd', 'lam_kd'),
        'epochs': ('epochs', 'student_epochs'),
        'lr': ('lr', 'student_lr'),
        'batch_size': ('batch_size', 'student_batch_size'),
        'weight_decay': ('weight_decay', 'student_weight_decay'),
        'train_uid_sha256': ('train_uid_sha256', 'train_uid_hash'),
        'test_uid_sha256': ('test_uid_sha256', 'test_uid_hash'),
        'initial_state_sha256': ('initial_state_sha256', 'initial_state_hash'),
    }
    for target, names in aliases.items():
        value[target] = next((row[name] for name in names
                              if row.get(name, '') not in ('', None)), '')
    if value.get('acc', '') == '':
        value['acc'] = row.get('test_accuracy', '')
    if value.get('balanced_accuracy_pct', '') == '':
        value['balanced_accuracy_pct'] = row.get(
            'test_balanced_accuracy_pct', row.get('test_balanced_accuracy', ''))
    if value.get('kappa', '') == '':
        value['kappa'] = row.get('test_kappa', row.get('kappa', ''))
    for name in ('seed', 'subject', 'n_test', 'epochs', 'batch_size'):
        try:
            value[name] = int(float(value[name]))
        except (TypeError, ValueError, KeyError):
            pass
    for name in ('acc', 'balanced_accuracy_pct', 'kappa', 'lambda_kd',
                 'temperature', 'lr', 'weight_decay'):
        try:
            value[name] = float(value[name])
        except (TypeError, ValueError, KeyError):
            pass
    value['optimizer'] = str(value.get('optimizer', '')).strip().lower()
    value['scheduler'] = str(value.get('scheduler', '')).strip().lower()
    return value


def _load_full_historical(resolved, dataset, teacher, student, method_key,
                          results_root: Path):
    aliases = ({'Base', 'base', 'CE', 'ce', 'CE_only', 'none'}
               if method_key == 'CE' else {'KD_all', 'kd_all', 'KD', 'kd'})
    expected_subjects = _expected_subject_count(resolved, dataset)
    seeds = list(resolved['scope']['seeds'])
    subject_ids = set(_expected_subject_ids(resolved, dataset))
    for path in _historical_candidates(results_root):
        if not path.is_file():
            continue
        fields, all_rows = _read_csv(path)
        selected_raw = [row for row in all_rows
                        if row.get('dataset') == dataset
                        and str(row.get('protocol', '')).lower() == 'fewshot'
                        and str(row.get('teacher', '')).lower() == teacher.lower()
                        and str(row.get('student', '')).lower() == student.lower()
                        and row.get('method') in aliases
                        and str(row.get('subject', '')).strip().isdigit()
                        and int(row['subject']) in subject_ids
                        and str(row.get('seed', '')).strip().lstrip('-').isdigit()
                        and int(row['seed']) in set(seeds)]
        if not selected_raw:
            continue
        selected = [_normalise_historical_row(row) for row in selected_raw]
        aggregate = _aggregate_records(selected, expected_subjects, seeds, 'acc',
                                        sorted(subject_ids))
        fields_present = set(fields)
        field_aliases = {
            'train_uid_sha256': {'train_uid_sha256', 'train_uid_hash'},
            'test_uid_sha256': {'test_uid_sha256', 'test_uid_hash'},
            'lambda_kd': {'lambda_kd', 'lam_kd'},
            'epochs': {'epochs', 'student_epochs'},
            'lr': {'lr', 'student_lr'},
            'batch_size': {'batch_size', 'student_batch_size'},
            'weight_decay': {'weight_decay', 'student_weight_decay'},
        }
        missing = [name for name in EXPECTED_FIELDS
                   if not (field_aliases.get(name, {name}) & fields_present)]
        reason = ('per-run UID and training fields are present; exact task, split, '
                  'seed and parameter matching checked against the new run'
                  if not missing else
                  'historical CSV lacks ' + ', '.join(sorted(missing)))
        return {
            'path': str(path), 'available': True,
            'matchable': bool(not missing and aggregate['complete']),
            'aggregate': aggregate['aggregate'], 'per_seed': aggregate['per_seed'],
            'subject_means': aggregate['subject_means'],
            'complete': aggregate['complete'], 'coverage': aggregate,
            'fields': fields, 'reason': reason,
            'method_rows': selected, 'record_kind': 'full_per_run',
        }
    return None


def _load_historical(resolved, dataset, teacher, student, method_key,
                     results_root: Path):
    full = _load_full_historical(
        resolved, dataset, teacher, student, method_key, results_root)
    if full is not None:
        return full
    path = _historical_file(results_root, dataset, teacher, student)
    expected_subjects = _expected_subject_count(resolved, dataset)
    seeds = list(resolved['scope']['seeds'])
    if not path.is_file():
        return {'path': str(path), 'available': False, 'matchable': False,
                'aggregate': np.nan, 'complete': False, 'reason': 'file missing'}
    fields, rows = _read_csv(path)
    method_aliases = ({'Base', 'base', 'CE', 'ce', 'CE_only', 'none'}
                      if method_key == 'CE' else
                      {'KD_all', 'kd_all', 'KD', 'kd'})
    subject_ids = set(_expected_subject_ids(resolved, dataset))
    selected = [row for row in rows if row.get('method') in method_aliases
                and row.get('subject', '').strip().isdigit()
                and int(row['subject']) in subject_ids
                and row.get('seed', '').strip().lstrip('-').isdigit()
                and int(row['seed']) in set(seeds)]
    aggregate = _aggregate_records(selected, expected_subjects, seeds, 'acc',
                                   sorted(subject_ids))
    fields_present = set(fields)
    matchable = EXPECTED_FIELDS.issubset(fields_present)
    reason = ('all protocol/split/config identity fields are present'
              if matchable else
              'historical CSV lacks ' + ', '.join(sorted(EXPECTED_FIELDS - fields_present)))
    return {
        'path': str(path), 'available': bool(selected),
        'matchable': bool(matchable and aggregate['complete']),
        'aggregate': aggregate['aggregate'], 'per_seed': aggregate['per_seed'],
        'subject_means': aggregate['subject_means'],
        'complete': aggregate['complete'], 'coverage': aggregate,
        'fields': fields, 'reason': reason,
        'method_rows': [_normalise_historical_row(row) for row in selected],
        'record_kind': 'compact_pair_csv',
    }


def _same_number(left, right, atol=1e-12):
    a, b = _number(left), _number(right)
    return bool(np.isfinite(a) and np.isfinite(b) and np.isclose(a, b, atol=atol, rtol=0))


def _strict_history_match(resolved, dataset, teacher, student, method_key,
                          historical, new_records, new_method=None):
    if not historical.get('matchable') or not historical.get('method_rows'):
        return False, historical.get('reason', 'historical reference unavailable')
    current = [row for row in new_records
               if row.get('dataset') == dataset and row.get('teacher') == teacher
               and row.get('student') == student
               and (new_method is None or row.get('method') == new_method)]
    n_subjects = _expected_subject_count(resolved, dataset)
    seeds = list(resolved['scope']['seeds'])
    expected = {(subject, seed) for subject in _expected_subject_ids(resolved, dataset)
                for seed in seeds}
    hist_rows = [row for row in historical['method_rows']
                 if str(row.get('protocol', '')).lower() == 'fewshot']
    hist_map = {}
    for row in hist_rows:
        try:
            cell = (int(row['subject']), int(row['seed']))
        except (KeyError, TypeError, ValueError):
            continue
        if cell in hist_map:
            return False, f'duplicate historical subject/seed row {cell}'
        hist_map[cell] = row
    new_map = {}
    for row in current:
        try:
            cell = (int(row['subject']), int(row['seed']))
        except (KeyError, TypeError, ValueError):
            continue
        if cell in new_map:
            return False, f'duplicate new subject/seed row {cell}'
        new_map[cell] = row
    if set(hist_map) != expected or set(new_map) != expected:
        return False, 'historical/new subject-seed coverage is incomplete or differs'
    pair = resolved['kd_parameters'][teacher][student]
    for cell in sorted(expected):
        old, new = hist_map[cell], new_map[cell]
        if str(old.get('protocol', '')).lower() != 'fewshot':
            return False, f'{cell}: protocol mismatch'
        if int(old.get('n_test', -1)) != int(new.get('n_test', -2)):
            return False, f'{cell}: test count mismatch'
        for old_key, new_key in (('train_uid_sha256', 'train_uid_sha256'),
                                 ('test_uid_sha256', 'test_uid_sha256')):
            if not old.get(old_key) or old[old_key] != new.get(new_key):
                return False, f'{cell}: {old_key} mismatch'
        for old_key, new_key in (('epochs', 'epochs'), ('lr', 'lr'),
                                 ('batch_size', 'batch_size'),
                                 ('weight_decay', 'weight_decay')):
            if not _same_number(old.get(old_key), new.get(new_key)):
                return False, f'{cell}: {old_key} mismatch'
        old_opt = str(old.get('optimizer', '')).lower()
        new_opt = str(new.get('optimizer', '')).lower()
        if old_opt != new_opt:
            return False, f'{cell}: optimizer mismatch'
        def scheduler_key(value):
            normal = re.sub(r'[^a-z0-9]', '', str(value).lower())
            return 'cosineannealinglr' if 'cosineannealinglr' in normal else normal
        old_scheduler = scheduler_key(old.get('scheduler', ''))
        new_scheduler = scheduler_key(new.get('scheduler', ''))
        if old_scheduler != new_scheduler:
            return False, f'{cell}: scheduler mismatch'
        expected_lam = float(pair['lam_kd']) if method_key == 'KD' else 0.0
        if not _same_number(old.get('lambda_kd'), expected_lam):
            return False, f'{cell}: lambda_kd mismatch'
        if not _same_number(old.get('temperature'), pair['temperature']):
            return False, f'{cell}: temperature mismatch'
        old_init = old.get('initial_state_sha256', '')
        if old_init and new.get('initial_state_sha256') and old_init != new['initial_state_sha256']:
            return False, f'{cell}: student initialization hash mismatch'
    return True, 'all subjects/seeds match task, split UID, counts and saved training parameters'


def _bootstrap_ci(differences: np.ndarray, seed: int = 666,
                  samples: int = 20000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(differences), size=(samples, len(differences)))
    means = differences[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _holm(p_values: list[float]) -> list[float]:
    valid = [(index, value) for index, value in enumerate(p_values)
             if np.isfinite(value)]
    adjusted = [np.nan] * len(p_values)
    ranked = sorted(valid, key=lambda item: item[1])
    previous = 0.0
    count = len(ranked)
    for rank, (index, value) in enumerate(ranked):
        corrected = min(1.0, (count - rank) * value)
        previous = max(previous, corrected)
        adjusted[index] = previous
    return adjusted


def _pairwise_rows(resolved, new_records, hist_kd, out_dir):
    rows = []
    keys = resolved['scope']['methods']
    for dataset in resolved['scope']['datasets']:
        n_subjects = _expected_subject_count(resolved, dataset)
        for teacher in resolved['scope']['teachers']:
            for student in resolved['scope']['students']:
                kd_ref = hist_kd[(dataset, teacher, student)]
                group = []
                for method in keys:
                    current = [r for r in new_records if
                               r.get('dataset') == dataset and r.get('teacher') == teacher
                               and r.get('student') == student and r.get('method') == method]
                    new_agg = _aggregate_records(current, n_subjects,
                                                 list(resolved['scope']['seeds']),
                                                 'accuracy_pct',
                                                 _expected_subject_ids(resolved, dataset))
                    row = {
                        'dataset': dataset, 'teacher': teacher, 'student': student,
                        'comparison': f'{method} - historical KD',
                        'new_method': method,
                        'new_accuracy_pct': new_agg['aggregate'],
                        'historical_kd_accuracy_pct': kd_ref['aggregate'],
                        'descriptive_difference_pp': (
                            new_agg['aggregate'] - kd_ref['aggregate']
                            if np.isfinite(new_agg['aggregate']) and
                            np.isfinite(kd_ref['aggregate']) else np.nan),
                        'strictly_matchable': False,
                        'status': 'historical reference / matching information insufficient',
                        'paired_subjects': 0, 'wins': '', 'ties': '', 'losses': '',
                        'mean_paired_difference_pp': '', 'bootstrap_95ci_low_pp': '',
                        'bootstrap_95ci_high_pp': '', 'wilcoxon_p': '',
                        'holm_p_within_pair': '', 'historical_source': kd_ref['path'],
                        'historical_reason': kd_ref['reason'],
                    }
                    strictly_matchable, match_reason = _strict_history_match(
                        resolved, dataset, teacher, student, 'KD', kd_ref,
                        new_records, new_method=method)
                    row['historical_reason'] = match_reason
                    if (strictly_matchable and new_agg['complete'] and
                            kd_ref.get('subject_means')):
                        common = sorted(set(new_agg['subject_means']) &
                                        set(kd_ref['subject_means']))
                        if len(common) == n_subjects:
                            diffs = np.asarray([
                                new_agg['subject_means'][subject] -
                                float(kd_ref['subject_means'][subject])
                                for subject in common], dtype=float)
                            row.update(
                                strictly_matchable=True,
                                status='strictly paired',
                                paired_subjects=len(diffs),
                                wins=int((diffs > 0).sum()),
                                ties=int((diffs == 0).sum()),
                                losses=int((diffs < 0).sum()),
                                mean_paired_difference_pp=float(diffs.mean()),
                            )
                            low, high = _bootstrap_ci(
                                diffs, seed=666 + DATASETS.index(dataset) * 100 +
                                STUDENTS.index(student) * 10 + METHODS.index(method))
                            row['bootstrap_95ci_low_pp'] = low
                            row['bootstrap_95ci_high_pp'] = high
                            try:
                                row['wilcoxon_p'] = float(wilcoxon(
                                    diffs, alternative='two-sided', zero_method='wilcox').pvalue)
                            except ValueError:
                                row['wilcoxon_p'] = 1.0
                    group.append(row)
                adjusted = _holm([_number(row.get('wilcoxon_p')) for row in group])
                for row, p_adj in zip(group, adjusted):
                    if np.isfinite(p_adj):
                        row['holm_p_within_pair'] = float(p_adj)
                    rows.append(row)
    fields = list(rows[0]) if rows else []
    _atomic_csv(out_dir / 'paired_comparisons.csv', rows, fields)
    return rows


def _collect_new(resolved, run_dir):
    records = []
    for path in sorted(run_dir.rglob('*per_subject_seed.csv')):
        _, rows = _read_csv(path)
        for row in rows:
            if (row.get('dataset') not in resolved['scope']['datasets'] or
                    row.get('teacher') not in resolved['scope']['teachers'] or
                    row.get('student') not in resolved['scope']['students']):
                continue
            for key in ('subject', 'subject_index', 'seed', 'n_calibration',
                        'n_test', 'num_classes', 'epochs', 'batch_size',
                        'gradient_batches_checked', 'prediction_count'):
                if row.get(key, '') != '':
                    row[key] = int(float(row[key]))
            for key in ('accuracy_pct', 'balanced_accuracy_pct', 'kappa',
                        'lr', 'weight_decay', 'lambda_kd', 'temperature',
                        'runtime_seconds', 'teacher_accuracy_pct',
                        'teacher_balanced_accuracy_pct', 'teacher_kappa',
                        'final_total_loss', 'final_ce_loss',
                        'final_train_accuracy_pct'):
                if row.get(key, '') != '':
                    row[key] = float(row[key])
            if row.get('gradient_checks_passed') in ('True', 'true', '1'):
                row['gradient_checks_passed'] = True
            elif row.get('gradient_checks_passed') in ('False', 'false', '0'):
                row['gradient_checks_passed'] = False
            records.append(row)
    return records


def _make_summary_rows(resolved, records, historical):
    output = []
    seeds = list(resolved['scope']['seeds'])
    for dataset in resolved['scope']['datasets']:
        n_subjects = _expected_subject_count(resolved, dataset)
        for teacher in resolved['scope']['teachers']:
            teacher_records = []
            seen_teacher = set()
            for row in records:
                if row.get('dataset') != dataset or row.get('teacher') != teacher:
                    continue
                key = (int(row['subject']), int(row['seed']))
                if key not in seen_teacher:
                    seen_teacher.add(key)
                    teacher_records.append({
                        'subject': key[0], 'seed': key[1],
                        'accuracy_pct': row['teacher_accuracy_pct'],
                        'balanced_accuracy_pct': row['teacher_balanced_accuracy_pct'],
                        'kappa': row['teacher_kappa'],
                    })
            for metric in ('accuracy_pct', 'balanced_accuracy_pct', 'kappa'):
                agg = _aggregate_records(teacher_records, n_subjects, seeds, metric,
                                         _expected_subject_ids(resolved, dataset))
                if metric == 'accuracy_pct':
                    teacher_acc = agg
                elif metric == 'balanced_accuracy_pct':
                    teacher_ba = agg
                else:
                    teacher_kappa = agg
            output.append({
                'dataset': dataset, 'model': teacher, 'teacher': teacher,
                'student': '', 'method': 'fine-tuned teacher',
                'accuracy_pct': teacher_acc['aggregate'],
                'balanced_accuracy_pct': teacher_ba['aggregate'],
                'kappa': teacher_kappa['aggregate'],
                'complete_subject_seed_cells': teacher_acc['observed_cells'],
                'expected_subject_seed_cells': teacher_acc['expected_cells'],
                'coverage_status': 'complete' if teacher_acc['complete'] else 'partial/blank',
                'strict_pairing_status': 'new matched split; teacher score only',
                'source': 'calibration-finetuned teacher; test predictions only',
            })
            for student in resolved['scope']['students']:
                for hist_method in ('CE', 'KD'):
                    ref = historical[(dataset, teacher, student, hist_method)]
                    strict, strict_reason = _strict_history_match(
                        resolved, dataset, teacher, student, hist_method,
                        ref, records,
                        new_method=resolved['scope']['methods'][0])
                    output.append({
                        'dataset': dataset, 'model': student,
                        'teacher': teacher,
                        'student': student,
                        'method': f'{hist_method} (historical)',
                        'accuracy_pct': ref['aggregate'],
                        'balanced_accuracy_pct': _aggregate_records(
                            ref.get('method_rows', []), n_subjects, seeds,
                            'balanced_accuracy_pct',
                            _expected_subject_ids(resolved, dataset))['aggregate'],
                        'kappa': _aggregate_records(
                            ref.get('method_rows', []), n_subjects, seeds,
                            'kappa', _expected_subject_ids(resolved, dataset))['aggregate'],
                        'complete_subject_seed_cells': (
                            ref['coverage']['observed_cells'] if ref.get('coverage') else 0),
                        'expected_subject_seed_cells': n_subjects * len(seeds),
                        'coverage_status': 'complete' if ref.get('complete') else 'partial/blank',
                        'strict_pairing_status': ('strictly matchable' if strict
                                                  else 'historical reference / matching information insufficient'),
                        'source': f"{ref['path']} ({strict_reason})",
                    })
                for method in resolved['scope']['methods']:
                    selected = [row for row in records if
                                row.get('dataset') == dataset and
                                row.get('teacher') == teacher and
                                row.get('student') == student and
                                row.get('method') == method]
                    acc = _aggregate_records(selected, n_subjects, seeds, 'accuracy_pct',
                                             _expected_subject_ids(resolved, dataset))
                    ba = _aggregate_records(selected, n_subjects, seeds,
                                            'balanced_accuracy_pct',
                                            _expected_subject_ids(resolved, dataset))
                    kap = _aggregate_records(selected, n_subjects, seeds, 'kappa',
                                             _expected_subject_ids(resolved, dataset))
                    ce_strict, ce_reason = _strict_history_match(
                        resolved, dataset, teacher, student, 'CE',
                        historical[(dataset, teacher, student, 'CE')],
                        records, new_method=method)
                    kd_strict, kd_reason = _strict_history_match(
                        resolved, dataset, teacher, student, 'KD',
                        historical[(dataset, teacher, student, 'KD')],
                        records, new_method=method)
                    pair_status = ('strictly paired' if ce_strict and kd_strict else
                                   'new method; historical reference / matching information insufficient')
                    output.append({
                        'dataset': dataset, 'model': student, 'teacher': teacher,
                        'student': student, 'method': method,
                        'accuracy_pct': acc['aggregate'],
                        'balanced_accuracy_pct': ba['aggregate'],
                        'kappa': kap['aggregate'],
                        'complete_subject_seed_cells': acc['observed_cells'],
                        'expected_subject_seed_cells': acc['expected_cells'],
                        'coverage_status': 'complete' if acc['complete'] else 'partial/blank',
                        'strict_pairing_status': pair_status,
                        'source': ('new few-shot structure-KD run; ' +
                                   f'CE: {ce_reason}; KD: {kd_reason}'),
                    })
    return output


def _write_workbook(path, resolved, summary_rows, pair_rows):
    wb = Workbook()
    info = wb.active
    info.title = '说明'
    info.sheet_view.showGridLines = False
    info.append(['Few-shot structure-aware KD | 结果与复现信息'])
    info['A1'].font = Font(bold=True, size=14, color='FFFFFF')
    info['A1'].fill = PatternFill('solid', fgColor='1F4E78')
    notes = [
        f"Run ID: {resolved['run_id']}",
        '主指标 Accuracy (%)。新方法先对每个 seed 的被试等权平均，再对 seeds 666/667/668 等权平均。',
        '历史参考优先使用带 per-run UID 与训练配置字段的结果；只有完整 subject/seed、UID、训练参数及 KD λ/T 与本轮一致时才作严格配对。其他旧 CSV 仅作历史参考。',
        '教师在 30% calibration 上微调并冻结；最终 teacher/student 测试仅用于评测。teacher target 文件只保存 calibration logits/features；测试侧只保存最终类别预测。',
        'kd_proto = CE + λKD·KD + 0.5·class-prototype cosine alignment；prototype 使用完整 calibration teacher 原始特征逐类均值。',
        'kd_relation = CE + λKD·KD + 0.5·(L_intra+L_inter)/2；intra/inter 接口系数各 0.25；batch schedule 与普通 KD 相同。',
        'ea_kd 使用当前 teacher/student entropy 权重，T_H=3；每个 batch 在线计算并 detach。',
        '测试集不用于训练、选 epoch、调参或改方法。新训练固定最后一个 epoch，预测只使用原学生分类器。',
        f"Resolved config: {Path(resolved['storage']['output_dir']) / 'config_resolved.json'}",
        '逐 subject/seed 成绩与预测保存在各 teacher_to_student/per_subject_seed.csv 和 predictions.csv。',
    ]
    for row, note in enumerate(notes, start=3):
        info.cell(row, 1, note)
        info.cell(row, 1).alignment = Alignment(wrap_text=True, vertical='top')
    info.column_dimensions['A'].width = 120
    info.freeze_panes = 'A3'

    headers = ['model', 'method', 'teacher', 'Accuracy (%)',
               'Balanced Accuracy (%)', 'Kappa', 'Completed subject-seed cells',
               'Expected subject-seed cells', 'Coverage', 'Reference status', 'Source']
    navy = PatternFill('solid', fgColor='1F4E78')
    teacher_fill = PatternFill('solid', fgColor='FAC090')
    baseline_fill = PatternFill('solid', fgColor='93CDDD')
    legend_red = PatternFill('solid', fgColor='FFC7CE')
    legend_green = PatternFill('solid', fgColor='C6EFCE')
    legend_yellow = PatternFill('solid', fgColor='FFF2CC')
    thin_gray = Side(style='thin', color='D9E1F2')
    for dataset in resolved['scope']['datasets']:
        ws = wb.create_sheet(dataset[:31])
        ws.sheet_view.showGridLines = False
        ws.append(headers)
        for cell in ws[1]:
            cell.fill = navy
            cell.font = Font(bold=True, color='FFFFFF')
            cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        rows = [row for row in summary_rows if row['dataset'] == dataset]
        for row in rows:
            values = [row['model'], row['method'], row['teacher'],
                      row['accuracy_pct'] if np.isfinite(_number(row['accuracy_pct'])) else '',
                      row['balanced_accuracy_pct'] if np.isfinite(_number(row['balanced_accuracy_pct'])) else '',
                      row['kappa'] if np.isfinite(_number(row['kappa'])) else '',
                      row['complete_subject_seed_cells'], row['expected_subject_seed_cells'],
                      row['coverage_status'], row['strict_pairing_status'], row['source']]
            ws.append(values)
            current = ws.max_row
            for cell in ws[current]:
                cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
                cell.border = Border(bottom=thin_gray)
            if row['method'] == 'fine-tuned teacher':
                for cell in ws[current]:
                    cell.fill = teacher_fill
            elif row['method'] in {'CE (historical)', 'KD (historical)'}:
                for cell in ws[current]:
                    cell.fill = baseline_fill
            elif row['method'] in METHODS:
                # Only apply comparison colors when strict matched references exist.
                strict = row['strict_pairing_status'] == 'strictly paired'
                if strict:
                    paired = next((entry for entry in pair_rows if
                                   entry['dataset'] == dataset and
                                   entry['teacher'] == row['teacher'] and
                                   entry['student'] == row['student'] and
                                   entry['new_method'] == row['method'] and
                                   entry['strictly_matchable']), None)
                    if paired:
                        score = _number(row['accuracy_pct'])
                        kdref = _number(paired['historical_kd_accuracy_pct'])
                        teacher_ref = _number(next((r['accuracy_pct'] for r in rows
                                                    if r['model'] == row['teacher'] and
                                                    r['method'] == 'fine-tuned teacher'), np.nan))
                        ce_ref = _number(next((r['accuracy_pct'] for r in rows
                                               if r['student'] == row['student'] and
                                               r['teacher'] == row['teacher'] and
                                               r['method'] == 'CE (historical)'), np.nan))
                        if score > teacher_ref and score > ce_ref:
                            ws.cell(current, 4).fill = legend_red
                        elif score > teacher_ref:
                            ws.cell(current, 4).fill = legend_green
                        elif score > ce_ref:
                            ws.cell(current, 4).fill = legend_yellow
        spacer = ws.max_row + 2
        ws.cell(spacer, 1, '比较颜色图例')
        ws.cell(spacer + 1, 1, '大于小模型')
        ws.cell(spacer + 1, 1).fill = legend_yellow
        ws.cell(spacer + 1, 2, '大于大模型')
        ws.cell(spacer + 1, 2).fill = legend_green
        ws.cell(spacer + 1, 3, '大于二者')
        ws.cell(spacer + 1, 3).fill = legend_red
        note_row = spacer + 3
        ws.cell(note_row, 1,
                '比较填色只用于与历史 CE/KD 的任务、UID 划分、seed 和学生训练参数均严格匹配的结果。')
        ws.merge_cells(start_row=note_row, start_column=1,
                       end_row=note_row, end_column=len(headers))
        ws.cell(note_row, 1).alignment = Alignment(wrap_text=True, vertical='top')
        ws.freeze_panes = 'D2'
        ws.row_dimensions[1].height = 34
        widths = [16, 31, 14, 16, 24, 12, 22, 22, 20, 48, 58]
        for index, width in enumerate(widths, start=1):
            ws.column_dimensions[get_column_letter(index)].width = width
    path = require_report_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def summarize(run_dir: str | Path, results_root: str | Path | None = None) -> dict[str, Any]:
    run_dir = require_report_output(Path(run_dir) / 'config_resolved.json').parent
    resolved_path = run_dir / 'config_resolved.json'
    if not resolved_path.is_file():
        raise FileNotFoundError(f'resolved config not found: {resolved_path}')
    resolved = yaml.safe_load(resolved_path.read_text(encoding='utf-8'))
    records = _collect_new(resolved, run_dir)
    results_root = Path(results_root or REPORTS_ROOT)
    historical = {}
    for dataset in resolved['scope']['datasets']:
        for teacher in resolved['scope']['teachers']:
            for student in resolved['scope']['students']:
                for method in ('CE', 'KD'):
                    historical[(dataset, teacher, student, method)] = _load_historical(
                        resolved, dataset, teacher, student, method, results_root)
    hist_kd = {(d, t, s): historical[(d, t, s, 'KD')]
               for d in resolved['scope']['datasets']
               for t in resolved['scope']['teachers']
               for s in resolved['scope']['students']}
    summary_rows = _make_summary_rows(resolved, records, historical)
    pair_rows = _pairwise_rows(resolved, records, hist_kd, run_dir)
    _write_workbook(run_dir / 'structure_kd_summary.xlsx', resolved,
                    summary_rows, pair_rows)
    _atomic_csv(run_dir / 'group_summary.csv', summary_rows,
                list(summary_rows[0]) if summary_rows else [])

    source_rows = []
    for key, reference in historical.items():
        strict, strict_reason = _strict_history_match(
            resolved, key[0], key[1], key[2], key[3], reference,
            records, new_method=resolved['scope']['methods'][0])
        source_rows.append({
            'dataset': key[0], 'teacher': key[1], 'student': key[2],
            'reference': key[3], 'path': reference['path'],
            'available': reference['available'], 'complete': reference['complete'],
            'saved_fields_complete': reference['matchable'],
            'strictly_matchable': strict,
            'mean_accuracy_pct': (reference['aggregate']
                                  if np.isfinite(_number(reference['aggregate'])) else ''),
            'reason': strict_reason,
        })
    _atomic_csv(run_dir / 'reference_sources.csv', source_rows,
                list(source_rows[0]) if source_rows else [])
    expected = int(resolved['scope']['new_student_fits'])
    unique_cells = {(r.get('dataset'), r.get('teacher'), r.get('student'),
                     int(r.get('subject_index', -1)), int(r.get('seed', -1)),
                     r.get('method')) for r in records}
    complete_cells = sum(1 for r in records if r.get('status') == 'complete')
    failed_cells = sum(1 for path in run_dir.rglob('progress.json')
                       for record in json.loads(path.read_text(encoding='utf-8')).get(
                           'records', {}).values() if record.get('row', {}).get('status') == 'failed')
    teacher_cache_units = {}
    for row in records:
        action = str(row.get('teacher_cache_action', 'unknown'))
        key = (row.get('dataset'), row.get('teacher'), row.get('subject_index'),
               row.get('seed'))
        previous = teacher_cache_units.get(key)
        teacher_cache_units[key] = ('fit' if action == 'fit' or previous == 'fit'
                                    else action)
    teacher_cache_actions = {}
    for action in teacher_cache_units.values():
        teacher_cache_actions[action] = teacher_cache_actions.get(action, 0) + 1
    report = {
        'run_id': resolved['run_id'], 'expected_student_fits': expected,
        'completed_student_fits': len(unique_cells),
        'failed_student_fits': failed_cells,
        'waiting_or_not_yet_completed': max(0, expected - len(unique_cells) - failed_cells),
        'teacher_finetune_upper_bound': resolved['scope']['teacher_finetune_upper_bound'],
        'teacher_cache_actions_observed_in_completed_student_rows': teacher_cache_actions,
        'observed_teacher_subject_seed_units': len({
            (r['dataset'], r['teacher'], r['subject_index'], r['seed'])
            for r in records}),
        'historical_references': 'read-only; strict matching checked cellwise from saved task, UID, seed and training fields',
        'updated_at_utc': datetime.now(timezone.utc).isoformat(),
        'outputs': {
            'per_subject_seed': '*/<teacher>_to_<student>/per_subject_seed.csv',
            'predictions': '*/<teacher>_to_<student>/predictions.csv',
            'group_summary': 'group_summary.csv',
            'paired_comparisons': 'paired_comparisons.csv',
            'workbook': 'structure_kd_summary.xlsx',
            'resolved_config': 'config_resolved.json',
        },
    }
    summary_path = require_report_output(run_dir / 'run_summary.json')
    temporary = summary_path.with_name('.run_summary.json.tmp')
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n',
                         encoding='utf-8')
    os.replace(temporary, summary_path)
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--results-root', default=str(REPORTS_ROOT))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    lock_path = run_dir / '.summary.lock'
    run_dir.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a+') as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        report = summarize(run_dir, args.results_root)
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
