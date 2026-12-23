"""WCC-Final reports with original provenance and strict incomplete-cell blanks."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'

import csv
from copy import deepcopy
from statistics import mean
from pathlib import Path

from experiments.bidir import wcc_final_protocol as p
from experiments.storage import require_report_output


def parity_summary(frozen):
    jobs = p.parity_jobs()
    rows = []
    for spec in jobs:
        # Only WCC-Final/parity is consulted. No cross-version fallback/count.
        valid = p.validate_job(frozen, spec)
        rows.append(dict(job=spec, passed=valid, source=str(p.folder(spec) / 'evaluation.json'),
                         verification=p.read(p.folder(spec) / 'evaluation.json')['verification'] if valid else None))
    return dict(passed=sum(r['passed'] for r in rows), total=len(jobs), rows=rows)


def spotcheck_summary(frozen):
    rows = []
    for spec in p.spotcheck_jobs():
        valid = p.validate_spotcheck(frozen, spec)
        rows.append(dict(job=spec, passed=valid,
                         evidence=p.read(p.folder(spec) / 'equivalence.json') if valid else None))
    return dict(passed=sum(r['passed'] for r in rows), total=len(rows), rows=rows)


def aggregate(rows, getter):
    return mean(mean(getter(r) for r in rows if r['seed'] == seed) for seed in p.SEEDS)


def paired_ci(deltas):
    from scipy.stats import t
    import numpy as np
    mu = float(np.mean(deltas))
    se = float(np.std(deltas, ddof=1) / np.sqrt(len(deltas)))
    half = float(t.ppf(.975, len(deltas) - 1)) * se
    return dict(mean=mu, ci95=[mu - half, mu + half], subject_deltas=deltas,
                positive=sum(d > 0 for d in deltas), negative=sum(d < 0 for d in deltas),
                zero=sum(d == 0 for d in deltas), multiplicity_adjusted=False)


def build_summary():
    frozen = p.read(p.ROOT / 'frozen.json')
    p.verify_frozen(frozen, allow_historical=True)
    plan = p.reuse_plan(frozen)
    lookup = {p.ref_key(**{k: r['job'][k] for k in ('pair', 'dataset', 'subject', 'seed')}): r for r in plan['entries']}
    cells, provenance, folding = [], [], []
    historical_frozen = {v: p.read(p.historical_protocol(v).ROOT / "frozen.json") for v in ("v1", "v2", "v4")}
    # These comparisons retain their own identities and optimization schedules.
    base_path = p.base45.REPORT / 'summary.json'
    base = p.read(base_path)
    baselines = {(c['pair'], c['dataset']): c for c in base['cells']}
    for pair, ds in p.CASES:
        teacher, student = pair.split('_')
        docs, historical, teacher_rows, student_rows = [], [], [], []
        for subject in range(p.DATASETS[ds]):
            for seed in p.SEEDS:
                spec = p.job(pair, ds, subject=subject, seed=seed)
                key = p.ref_key(pair, ds, subject, seed)
                row = lookup[key]
                if row['status'] == 'reused':
                    version, original, path = p.candidate_for(spec)
                    origin = p.verify_reuse_candidate(frozen, spec, version, original, path, historical_frozen[version])
                    doc = p.read(path)
                elif p.validate_job(frozen, spec):
                    path = p.folder(spec) / 'evaluation.json'
                    doc = p.read(path)
                    rates = p.learning_rates(frozen, spec)
                    origin = dict(origin_version='WCC-Final', origin_path=str(path), actual_module=deepcopy(doc['module']),
                                  actual_effective_probe_lr=rates['effective_probe_lr'], actual_effective_head_lr=rates['effective_head_lr'],
                                  actual_lr_scale=rates['lr_scale'], **rates, **p.source_record(path))
                else:
                    doc, origin = None, dict(origin_version=None, origin_path=None, actual_module=None,
                                             actual_effective_probe_lr=None, actual_effective_head_lr=None,
                                             **p.learning_rates(frozen, spec))
                provenance.append(dict(job=spec, planned_status=row['status'], available=doc is not None, **origin))
                if doc is not None:
                    docs.append(doc)  # Keep its ORIGINAL module and identity.
                    folding.append(doc['reparameterization'])
                _, _, old_path = p.candidate_for(spec)
                old = p.read(old_path)
                historical.append(old)
                refs = frozen['references'][key]['ce']
                for name, target in ((teacher, teacher_rows), (student, student_rows)):
                    ref = refs[name]
                    p.verify_record(ref)
                    _, y, pred = p.prediction(ref['path'], name)
                    target.append(dict(seed=seed, subject=subject, accuracy=p.metrics(y, pred)['accuracy']))
        complete = len(docs) == p.DATASETS[ds] * 3
        cell = dict(pair=pair, teacher=teacher, student=student, dataset=ds, complete=complete,
                    expected_runs=p.DATASETS[ds] * 3, completed_runs=len(docs),
                    teacher_ce=aggregate(teacher_rows, lambda d: d['accuracy']),
                    student_ce=aggregate(student_rows, lambda d: d['accuracy']),
                    wcc_main=None, wcc_aux=None, wcc_final=None,
                    historical_folded=aggregate(historical, lambda d: d['models'][student]['folded']['accuracy']),
                    adfcnn_alignment_changed=student == 'adfcnn',
                    bnci004_lr_affected=ds == 'BNCI2014004' and student in ('eegnet', 'adfcnn'))
        baseline = baselines[(pair, ds)]
        for label, arm in (('direct_kd', 'direct_fc_kd_gated'), ('aux_fc', 'aux_fc_kd_folded')):
            rows = baseline['rows'][arm]
            if len(rows) != cell['expected_runs'] or {(r['subject'], r['seed']) for r in rows} != {(s, z) for s in range(p.DATASETS[ds]) for z in p.SEEDS}:
                raise ValueError('Baseline fold/seed coverage differs')
            for record in rows:
                p.verify_record(record['source'])
            cell[label] = aggregate(rows, lambda d: d['accuracy'])
        if complete:
            for label, head in (('wcc_main', None), ('wcc_aux', 'aux'), ('wcc_final', 'folded')):
                cell[label] = aggregate(docs, lambda d: d['models'][student]['accuracy'] if head is None else d['models'][student][head]['accuracy'])
            deltas = [mean(d['models'][student]['folded']['accuracy'] for d in docs if d['subject'] == subject) -
                      mean(d['accuracy'] for d in student_rows if d['subject'] == subject) for subject in range(p.DATASETS[ds])]
            cell['paired_vs_ce'] = paired_ci(deltas)
            cell['after_minus_before'] = cell['wcc_final'] - cell['historical_folded']
        else:
            cell['paired_vs_ce'], cell['after_minus_before'] = None, None
        cell['wall_seconds'] = sum(d['wall_seconds'] for d in docs)
        cells.append(cell)
    rollup = []
    for label, group in [('All', cells)] + [(p.f.NAMES[s], [c for c in cells if c['student'] == s]) for s in p.STUDENTS]:
        rollup.append(dict(student=label, complete_cells=sum(c['complete'] for c in group), total_cells=len(group),
                           **{key: mean(c[key] for c in group) if all(c[key] is not None for c in group) else None
                              for key in ('student_ce', 'direct_kd', 'aux_fc', 'historical_folded', 'wcc_main', 'wcc_aux', 'wcc_final')}))
    fold_valid = lambda r: (0 <= r['max_abs_logit_diff'] < 1e-4 and r['differing_predictions'] == 0
                            and r['extra_parameters'] == r['extra_inference_flops'] == r['hooks'] == 0
                            and r['native_parameters'] == r['folded_parameters']
                            and r['native_module_types_preserved'] and 0 <= r['max_abs_native_output_diff'] < 1e-4)
    return dict(release='WCC-Final', frozen_sha256=p.frozen_hash(frozen), decision=p.DECISION,
                aggregation='Accuracy (%): equal-weight subjects within each seed, then equal mean over 666,667,668; incomplete cells blank.',
                reuse_counts=plan['counts'], reused_by_version=plan['reused_by_version'], retrain_by_student=plan['retrain_by_student'],
                completed_runs=sum(c['completed_runs'] for c in cells), total_runs=1269,
                complete_cells=sum(c['complete'] for c in cells), total_cells=45,
                blank_cells=sum(c['wcc_final'] is None for c in cells),
                newly_trained_runs=sum(r['origin_version'] == 'WCC-Final' for r in provenance),
                verified_reused_runs=sum(r['available'] and r['planned_status'] == 'reused' for r in provenance),
                folding=dict(verified_runs=sum(fold_valid(r) for r in folding), total_runs=1269,
                             max_abs_logit_diff=max((r['max_abs_logit_diff'] for r in folding), default=None),
                             differing_predictions=sum(r['differing_predictions'] for r in folding),
                             extra_parameters=sum(r['extra_parameters'] for r in folding),
                             extra_inference_flops=sum(r['extra_inference_flops'] for r in folding)),
                rollup=rollup, rollup_aggregation='Equal-weight mean of dataset/teacher/student cells; each cell averages subjects within seed, then seeds.',
                parity=parity_summary(frozen), spotcheck=spotcheck_summary(frozen),
                cells=cells, provenance=provenance,
                before_after=dict(adfcnn=[c for c in cells if c['adfcnn_alignment_changed']],
                                  bnci004_affected=[c for c in cells if c['bnci004_lr_affected']]),
                attention_locality=p.read(p.ROOT / 'adfcnn_attention_locality_audit.json'),
                baseline_summary=dict(path=str(base_path), sha256=p.f.sha(base_path)),
                head_lr_table=p.STUDENT_HEAD_LR_MULT, numeric_backend=frozen['numeric_backend'])


def comparison_fill(value, teacher, baseline):
    if value is None or teacher is None or baseline is None:
        return None
    return 'FFC7CE' if value > teacher and value > baseline else 'C6EFCE' if value > teacher else 'FFF2CC' if value > baseline else None


def export_workbook(doc, path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    wb = Workbook()
    wb.remove(wb.active)
    datasets = list(p.DATASETS)
    for teacher in p.TEACHERS:
        ws = wb.create_sheet(p.f.NAMES[teacher])
        ws.sheet_view.showGridLines = False
        ws.append(['student', 'method'] + datasets)
        first = {c['dataset']: c for c in doc['cells'] if c['pair'] == teacher + '_ifnet'}
        ws.append([p.f.NAMES[teacher], 'teacher CE'] + [first[ds]['teacher_ce'] for ds in datasets])
        for student in p.STUDENTS:
            cells = {c['dataset']: c for c in doc['cells'] if c['pair'] == teacher + '_' + student}
            for method, key in (('none', 'student_ce'), ('Direct fc KD', 'direct_kd'), ('Aux-FC Folded', 'aux_fc'),
                                ('WCC-Final main', 'wcc_main'), ('WCC-Final auxiliary', 'wcc_aux'), ('WCC-Final folded', 'wcc_final')):
                ws.append([p.f.NAMES[student], method] + [cells[ds][key] for ds in datasets])
                if method == 'none':
                    for cell in ws[ws.max_row][:2]:
                        cell.fill = PatternFill('solid', fgColor='93CDDD')
                for column, ds in enumerate(datasets, 3):
                    cell = ws.cell(ws.max_row, column)
                    color = '93CDDD' if method == 'none' else comparison_fill(cells[ds][key], cells[ds]['teacher_ce'], cells[ds]['student_ce'])
                    if color:
                        cell.fill = PatternFill('solid', fgColor=color)
        for cell in ws[2]:
            cell.fill = PatternFill('solid', fgColor='FAC090')
        for row in ws.iter_rows():
            for cell in row:
                cell.alignment = Alignment(horizontal='center', vertical='center')
                if cell.row > 1 and cell.column > 2:
                    cell.number_format = '0.00'
        for cell in ws[1]:
            cell.fill = PatternFill('solid', fgColor='1F4E78')
            cell.font = Font(bold=True, color='FFFFFF')
        ws.freeze_panes = 'C3'
        ws.column_dimensions['A'].width = 18
        ws.column_dimensions['B'].width = 25
        for col in range(3, len(datasets) + 3):
            ws.column_dimensions[get_column_letter(col)].width = 20
        ws.append([])
        for color, text in (('FFC7CE', 'Greater than both teacher and matched student none'),
                            ('C6EFCE', 'Greater than teacher, not greater than matched student none'),
                            ('FFF2CC', 'Greater than matched student none, not greater than teacher')):
            ws.append([text]); row = ws.max_row
            ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=len(datasets) + 2)
            ws.cell(row, 1).fill = PatternFill('solid', fgColor=color)
            ws.cell(row, 1).alignment = Alignment(horizontal='left', wrap_text=True)
        notes = [doc['aggregation'], 'Strict > comparison; equality has no gain fill. Missing complete seed/subject sets stay blank.',
                 f"{doc['verified_reused_runs']} verified reused runs; {doc['newly_trained_runs']}/432 new runs (423 ADFCNN + 9 BNCI2014004 subject=1 EEGNet).",
                 f"Literal folding: {doc['folding']['verified_runs']}/1269 verified; zero extra parameters/FLOPs and zero differing predictions required.",
                 'IFNet 0.4x; EEGNet 20.0x; ADFCNN 20.0x native student LR, all scaled by max(1,40/N_cal).',
                 'MIRepNet inputs use the retained CPU numerical environment and a content-validated external cache; training remains in labram.',
                 f"WCC-Final zero-KD parity: {doc['parity']['passed']}/{doc['parity']['total']}; equivalence spot-check: {doc['spotcheck']['passed']}/{doc['spotcheck']['total']}.",
                 'All 45 MI pairings were previously inspected. Direct KD/Aux-FC retain original method recipes; these are performance comparisons.',
                 '15 ADFCNN cells change alignment; 6 BNCI2014004 cells have LR-affected subject=1 (3 overlap). Native attention unchanged.']
        for text in notes:
            ws.append([text]); row = ws.max_row
            ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=len(datasets) + 2)
            ws.cell(row, 1).alignment = Alignment(horizontal='left', wrap_text=True)
            ws.row_dimensions[row].height = 30
    ws = wb.create_sheet('Rollup')
    keys = ['student_ce', 'direct_kd', 'aux_fc', 'historical_folded', 'wcc_main', 'wcc_aux', 'wcc_final']
    ws.append(['student'] + keys)
    for row in doc['rollup']:
        ws.append([row['student']] + [row[key] for key in keys])
    ws.sheet_view.showGridLines = False
    for row in ws.iter_rows():
        for cell in row:
            cell.alignment = Alignment(horizontal='center')
            if cell.row == 1:
                cell.fill = PatternFill('solid', fgColor='1F4E78'); cell.font = Font(bold=True, color='FFFFFF')
            elif cell.column > 1:
                cell.number_format = '0.00'
    for col in range(1, len(keys) + 2):
        ws.column_dimensions[get_column_letter(col)].width = 22
    ws.append([doc['rollup_aggregation']])
    ws.merge_cells(start_row=ws.max_row, start_column=1, end_row=ws.max_row, end_column=len(keys) + 1)
    ws.cell(ws.max_row, 1).alignment = Alignment(horizontal='left', wrap_text=True)
    ws.row_dimensions[ws.max_row].height = 30
    ws = wb.create_sheet('Before_after')
    ws.append(['pair', 'dataset', 'ADFCNN alignment', '004 LR affected', 'historical Accuracy (%)', 'WCC-Final Accuracy (%)', 'delta', 'completed', 'expected'])
    for c in doc['cells']:
        if c['adfcnn_alignment_changed'] or c['bnci004_lr_affected']:
            ws.append([c['pair'], c['dataset'], c['adfcnn_alignment_changed'], c['bnci004_lr_affected'],
                       c['historical_folded'], c['wcc_final'], c['after_minus_before'], c['completed_runs'], c['expected_runs']])
    ws.sheet_view.showGridLines = False
    for row in ws.iter_rows():
        for cell in row:
            cell.alignment = Alignment(horizontal='center')
            if cell.column in (5, 6, 7) and cell.row > 1:
                cell.number_format = '0.00'
            if cell.row == 1:
                cell.fill = PatternFill('solid', fgColor='1F4E78'); cell.font = Font(bold=True, color='FFFFFF')
    for col in range(1, 10):
        ws.column_dimensions[get_column_letter(col)].width = 26
    wb.save(require_report_output(path))


def write_csv(path, rows, fields):
    import json
    with require_report_output(path).open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(row.get(k), sort_keys=True) if isinstance(row.get(k), (dict, list)) else row.get(k) for k in fields})


def export_all():
    doc = build_summary()
    p.REPORT.mkdir(parents=True, exist_ok=True)
    p.f.write_json(require_report_output(p.REPORT / 'summary.json'), doc)
    write_csv(p.REPORT / 'summary.csv', doc['cells'], ['pair', 'dataset', 'complete', 'completed_runs', 'expected_runs', 'teacher_ce', 'student_ce', 'direct_kd', 'aux_fc', 'wcc_main', 'wcc_aux', 'wcc_final', 'historical_folded', 'after_minus_before'])
    write_csv(p.REPORT / 'reuse_audit.csv', doc['provenance'], ['job', 'planned_status', 'available', 'origin_version', 'origin_path', 'actual_module', 'actual_effective_probe_lr', 'actual_effective_head_lr', 'n_cal', 'lr_scale', 'receiver_version'])
    export_workbook(doc, p.REPORT / 'wcc_final_all45_accuracy_3seed_colored.xlsx')
    lines = ['# WCC-Final P0 experimental results', '', doc['aggregation'], '',
             f"Verified available: {doc['completed_runs']}/1269 runs; {doc['complete_cells']}/45 complete cells. Missing formal cells stay blank.", '',
             f"Reuse: {doc['verified_reused_runs']}/837 verified (423 v4 IFNet, 72 v2 AlexMI EEGNet, 342 v1 non-AlexMI EEGNet). New training: {doc['newly_trained_runs']}/432 runs (423 ADFCNN + 9 BNCI2014004 subject=1 EEGNet). Blank WCC-Final cells: {doc['blank_cells']}.", '',
             f"Literal zero-overhead folding: {doc['folding']['verified_runs']}/1269 verified below 1e-4; maximum absolute logit difference {doc['folding']['max_abs_logit_diff']}; {doc['folding']['differing_predictions']} differing predictions, {doc['folding']['extra_parameters']} extra parameters, {doc['folding']['extra_inference_flops']} extra FLOPs.", '',
             f"Zero-KD parity from WCC-Final/parity only: {doc['parity']['passed']}/{doc['parity']['total']}. Current-code cross-version equivalence: {doc['spotcheck']['passed']}/{doc['spotcheck']['total']}.", '',
             '|Student|Auxiliary head LR multiplier|', '|---|---:|', '|IFNet|0.4x|', '|EEGNet|20.0x|', '|ADFCNN|20.0x|', '',
             'Multiply native student LR by the table and max(1,40/N_cal). Probe LR is 0.0003 × max(1,40/N_cal). Every new evaluation/identity records exact counts and LRs.', '',
             'All 45 MI pairings have prior development exposure. Historical test inspection prevents a blind generalization claim. This release preserves original run modules, paths, effective LRs and version provenance. Direct KD/Aux-FC baselines retain their original schedules; they do not isolate a causal temporal mechanism.', '',
             'CBraMod uses retained filter initial conditions to reproduce historical preprocessing exactly in labram. The original failed Phase A build and package/input comparisons are preserved under external phase_a/attempt1_original_labram_filters/.', '',
             'MIRepNet uses the original CPU NumPy/SciPy environment for calibration-only EA and input preparation, with source/content-validated caches under the external cache tree. Its EA hash must equal the retained CE record before training. GPU training remains in labram. The earlier labram-input formal attempt, including all valid and failed records, is preserved under phase_a/attempt2_labram_mirepnet_inputs/.', '',
             '## Attention locality', '', doc['attention_locality']['limitation'], '',
             '|Feature/pooling|Diagonal energy share|Off-diagonal leakage|', '|---|---:|---:|']
    for key, values in doc['attention_locality']['measurements'].items():
        lines.append(f"|{key}|{values['diagonal_energy_share']:.8f}|{values['off_diagonal_leakage_ratio']:.8f}|")
    lines += ['', '## Accuracy rollup (%)', '', doc['rollup_aggregation'], '',
              '|Student|CE|Direct KD|Aux-FC|Historical WCC|WCC-Final|', '|---|---:|---:|---:|---:|---:|']
    for row in doc['rollup']:
        values = ['' if row[key] is None else f"{row[key]:.2f}" for key in ('student_ce', 'direct_kd', 'aux_fc', 'historical_folded', 'wcc_final')]
        lines.append('|' + '|'.join([row['student']] + values) + '|')
    lines += ['', '## Before versus after', '', '15 ADFCNN cells change auxiliary geometry; 6 BNCI2014004 cells have an LR-affected subject=1. Three ADFCNN cells belong to both sets. Historical results remain labeled with their actual protocols.', '',
              '|Pair|Dataset|Historical folded (%)|WCC-Final (%)|Change (pp)|Runs|', '|---|---|---:|---:|---:|---:|']
    for c in doc['cells']:
        if c['adfcnn_alignment_changed'] or c['bnci004_lr_affected']:
            new = '' if c['wcc_final'] is None else f"{c['wcc_final']:.2f}"
            delta = '' if c['after_minus_before'] is None else f"{c['after_minus_before']:+.2f}"
            lines.append(f"|{c['pair']}|{c['dataset']}|{c['historical_folded']:.2f}|{new}|{delta}|{c['completed_runs']}/{c['expected_runs']}|")
    lines += ['', 'Subject differences average seeds first; two-sided paired t 95% intervals are unadjusted. Main, auxiliary and folded accuracies are separate in summary.json/CSV/workbook. Wall times reflect shared teacher accounting and host load, not a controlled speed comparison. Local Jacobian/impulse evidence describes one deterministic input, not physiological localization.', '']
    require_report_output(p.REPORT / 'report.md').write_text('\n'.join(lines))
    print(f"[REPORT] {doc['completed_runs']}/1269; parity={doc['parity']['passed']}/{doc['parity']['total']}; spotcheck={doc['spotcheck']['passed']}/{doc['spotcheck']['total']}; {p.REPORT}")
    return doc


if __name__ == '__main__':
    export_all()
