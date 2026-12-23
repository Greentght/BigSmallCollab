"""Validate retained LOSO predictions and export complete-cohort comparisons."""
from __future__ import annotations

import argparse
import csv
import io
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from eval.stats import holm, paired_stats
from experiments.bidir import run_dml_ds_at_loso as runner
from experiments.storage import require_report_output


def collect(cfg, spec):
    rows, missing, records = [], [], {}
    common_data = None
    for condition, fold, seed in product(cfg['conditions'], cfg['folds'], cfg['seeds']):
        result = runner.read_completed(cfg, spec, condition, fold, seed)
        if result is None:
            missing.append({'condition': condition, 'fold': fold, 'seed': seed})
            continue
        identity = result['identity']
        if identity['zero_at'] or identity['smoke']:
            raise ValueError('Diagnostics cannot enter formal reports')
        data = {key: identity[key] for key in ('source_manifest_sha256', 'input_manifest_sha256', 'input_identity')}
        if common_data is not None and data != common_data:
            raise ValueError('Results have different input/source provenance')
        common_data = data
        records[(condition, fold, seed)] = result
        for role, model in zip(('big', 'small'), runner.NAMES):
            rows.append({'dataset': cfg['dataset'], 'model': model, 'method': condition,
                         'fold': fold, 'seed': seed, 'acc': result[role]['accuracy_pct'],
                         'balanced_accuracy_pct': result[role]['balanced_accuracy_pct'],
                         'kappa': result[role]['kappa'],
                         'source': str(runner.cell_paths(cfg, condition, fold, seed)[1] / 'evaluation.json')})
    # Every contrast must have the same initialization, training trial order and
    # complete held-out trial identities. No averaging over mismatched controls.
    for fold, seed in product(cfg['folds'], cfg['seeds']):
        available = [records[(c, fold, seed)] for c in cfg['conditions'] if (c, fold, seed) in records]
        if not available: continue
        reference = available[0]
        ref_history = None
        for result in available:
            for key in ('train_uid_sha256', 'test_uid_sha256', 'train_label_sha256',
                        'test_label_sha256', 'n_train', 'n_test', 'train_subjects', 'test_subject'):
                if result['identity'][key] != reference['identity'][key]:
                    raise ValueError('Unpaired train/test split provenance')
            if result['initial'] != reference['initial']:
                raise ValueError('Unpaired model/head initialization')
            identity = result['identity']
            report = runner.cell_paths(cfg, identity['condition'], fold, seed)[1]
            training = json.loads((report / 'training.json').read_text())
            if training['identity'] != identity or training['initial'] != result['initial']:
                raise ValueError('Training record differs from completed identity')
            history = training['history']
            if len(history) != cfg['epochs'] or [h['epoch'] for h in history] != list(range(1, cfg['epochs'] + 1)):
                raise ValueError('Incomplete training history')
            orders = [h['batch_order_sha256'] for h in history]
            if ref_history is not None and orders != ref_history:
                raise ValueError('Unpaired minibatch order')
            ref_history = orders
    return rows, missing


def aggregate(rows, cfg):
    keys = [(r['model'], r['method'], r['fold'], r['seed']) for r in rows]
    expected = set(product(runner.NAMES, cfg['conditions'], cfg['folds'], cfg['seeds']))
    if len(keys) != len(set(keys)) or not set(keys) <= expected:
        raise ValueError('Duplicate or out-of-scope fold records')
    summary, per_seed, complete = [], [], set()
    for model, method in product(runner.NAMES, cfg['conditions']):
        selected = [r for r in rows if r['model'] == model and r['method'] == method]
        seed_rows = []
        for seed in cfg['seeds']:
            cohort = [r for r in selected if r['seed'] == seed]
            ready = {r['fold'] for r in cohort} == set(cfg['folds'])
            entry = {'model': model, 'method': method, 'seed': seed,
                     'completed_folds': len(cohort), 'expected_folds': len(cfg['folds']),
                     'accuracy_pct': float(np.mean([r['acc'] for r in cohort])) if ready else None}
            per_seed.append(entry); seed_rows.append(entry)
        ready = all(r['accuracy_pct'] is not None for r in seed_rows)
        values = [r['accuracy_pct'] for r in seed_rows] if ready else []
        if ready: complete.add((model, method))
        summary.append({'student': model, 'method': method, 'status': 'complete' if ready else 'pending',
                        'completed_folds_seeds': len(selected),
                        'accuracy_pct': float(np.mean(values)) if ready else None,
                        'seed_std_pct': float(np.std(values, ddof=1)) if ready else None,
                        'balanced_accuracy_pct': float(np.mean([r['balanced_accuracy_pct'] for r in selected])) if ready else None,
                        'kappa': float(np.mean([r['kappa'] for r in selected])) if ready else None})
    contrasts = []
    frame = pd.DataFrame(rows)
    for baseline in ('dml_ds', 'none'):
        if not {('eegnet', c) for c in ('none', 'dml_ds', 'dml_ds_at')} <= complete: continue
        stats = paired_stats(frame[frame.model == 'eegnet'], 'dml_ds_at', baseline,
                             n_boot=cfg['report']['bootstrap_draws'], ci_seed=cfg['report']['bootstrap_seed'])
        if stats['n'] != len(cfg['folds']): raise ValueError('Incomplete subject pairing')
        stats['pairing_unit'] = 'subject_after_equal_mean_of_three_seeds'
        contrasts.append(stats)
    if contrasts:
        adjusted = holm([(r['baseline'], r['pvalue']) for r in contrasts])
        for row in contrasts: row['holm_p'] = adjusted[row['baseline']]
    return summary, per_seed, contrasts


def csv_report(path, rows, fields):
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=fields)
    writer.writeheader(); writer.writerows(rows)
    runner.atomic_bytes(require_report_output(path), text.getvalue().encode())


def comparison_fill(value, teacher, baseline):
    if value is None or teacher is None or baseline is None: return None
    above_teacher, above_baseline = value > teacher, value > baseline
    if above_teacher and above_baseline: return 'FFC7CE'
    if above_teacher: return 'C6EFCE'
    if above_baseline: return 'FFF2CC'
    return None


def workbook(path, summary, per_seed, contrasts, cfg):
    book = Workbook()
    main = book.active; main.title = 'Accuracy'
    lookup = {(r['student'], r['method']): r['accuracy_pct'] for r in summary}
    teacher = lookup.get(('mirepnet', 'none'))
    baseline = lookup.get(('eegnet', 'none'))
    main.append(['student', 'method', '001-4 Accuracy (%)'])
    entries = [('mirepnet', 'none'), ('eegnet', 'none')]
    entries += [('eegnet', c) for c in cfg['conditions'] if c != 'none']
    for model, method in entries:
        value = lookup.get((model, method))
        main.append([model, method, value])
        if method == 'none':
            color = 'FAC090' if model == 'mirepnet' else '93CDDD'
            for cell in main[main.max_row]: cell.fill = PatternFill('solid', fgColor=color)
        else:
            color = comparison_fill(value, teacher, baseline)
            if color: main.cell(main.max_row, 3).fill = PatternFill('solid', fgColor=color)
    main.append([])
    for label, color in [('大于小模型 CE：未超过大模型', 'FFF2CC'),
                         ('大于大模型 CE：未超过小模型 CE', 'C6EFCE'),
                         ('大于二者', 'FFC7CE')]:
        main.append([label]); row = main.max_row
        main.merge_cells(start_row=row, start_column=1, end_row=row, end_column=3)
        main.cell(row, 1).fill = PatternFill('solid', fgColor=color)
    notes = [
        'Metric: Accuracy (%), 0–100. Blank scores are incomplete cohorts, not zero.',
        'Equal-weight mean over 9 LOSO subjects within each seed, then equal mean over seeds 666,667,668.',
        '0train, four classes, broadband source; MIRepNet uses per-subject EA including the unlabeled held-out pool (transductive LOSO).',
        f"All matched controls use {cfg['epochs']} epochs, batch {cfg['batch_size']}, fixed-final-epoch evaluation and independent original classifiers.",
        'Teacher reference is the matched standalone large-model CE run. All comparisons use strict >; equality is not an improvement.',
        f"AT: bidirectional detached activation-energy targets, three fixed levels, weight {cfg['at_weight']}, warmup {cfg['warmup_epochs']} epochs and ramp {cfg['ramp_epochs']} epochs.",
        'Paired statistics average seeds per subject first; intervals resample subjects. Fold intervals are descriptive because LOSO training sets overlap.',
    ]
    for note in notes:
        main.append([note]); row = main.max_row
        main.merge_cells(start_row=row, start_column=1, end_row=row, end_column=3)
        main.cell(row, 1).alignment = Alignment(horizontal='left', vertical='center', wrap_text=True)
        main.row_dimensions[row].height = 44
    tables = [('All models', summary), ('Seed means', per_seed), ('Paired contrasts', contrasts)]
    for title, rows in tables:
        sheet = book.create_sheet(title)
        if rows:
            fields = list(rows[0]); sheet.append(fields)
            for row in rows: sheet.append([row.get(k) for k in fields])
    for sheet in book:
        sheet.sheet_view.showGridLines = False; sheet.freeze_panes = 'C2'
        for cell in sheet[1]:
            cell.fill = PatternFill('solid', fgColor='1F4E78')
            cell.font = Font(bold=True, color='FFFFFF')
        for row in sheet:
            for cell in row:
                if cell.alignment.horizontal != 'left':
                    cell.alignment = Alignment(horizontal='center', vertical='center')
                if isinstance(cell.value, float): cell.number_format = '0.00'
        for column in sheet.columns:
            sheet.column_dimensions[column[0].column_letter].width = 25
    main.column_dimensions['A'].width = 24; main.column_dimensions['B'].width = 27
    main.column_dimensions['C'].width = 31
    path = require_report_output(path)
    temporary = path.with_name(path.stem + '.tmp.xlsx')
    try:
        book.save(temporary); temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def export(cfg, spec):
    rows, missing = collect(cfg, spec)
    summary, per_seed, contrasts = aggregate(rows, cfg)
    root = Path(cfg['report_root']); root.mkdir(parents=True, exist_ok=True)
    csv_report(root / 'fold_results.csv', rows,
               ['dataset', 'model', 'method', 'fold', 'seed', 'acc', 'balanced_accuracy_pct', 'kappa', 'source'])
    csv_report(root / 'summary.csv', summary, list(summary[0]))
    csv_report(root / 'seed_means.csv', per_seed, list(per_seed[0]))
    runner.write_json(root / 'summary.json', {'spec_sha256': spec['sha256'], 'summary': summary,
                                            'paired_contrasts': contrasts, 'missing': missing,
                                            'completed_units': len(rows) // 2,
                                            'expected_units': len(cfg['conditions']) * 27})
    workbook(root / 'dml_ds_at_loso.xlsx', summary, per_seed, contrasts, cfg)
    return {'completed_units': len(rows) // 2, 'expected_units': len(cfg['conditions']) * 27,
            'missing_units': len(missing)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=runner.DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    cfg = runner.read_config(args.config)
    print(json.dumps(export(cfg, runner.resolved_spec(cfg)), indent=2))


if __name__ == '__main__':
    main()
