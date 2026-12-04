"""Five-column single-module results and measured CE error complementarity."""
from __future__ import annotations

import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import csv
from functools import lru_cache
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import t
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from experiments.bidir import standalone_modules_protocol as p
from experiments.bidir import fixed_fewshot as f
from experiments.storage import require_report_output

DISPLAY = {'CE': 'none', 'dml_only': 'CE+DML', 'ds_only': 'CE+DS', 'at_only': 'CE+AT', 'cam_only': 'CE+CAM'}


@lru_cache(maxsize=None)
def predictions(path, evaluation_sha, predictions_sha):
    path = Path(path)
    if f.sha(path) != evaluation_sha or f.sha(path.with_name('predictions.npz')) != predictions_sha:
        raise ValueError('Source evaluation/predictions changed')
    with np.load(path.with_name('predictions.npz'), allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def prediction(ref, model, role):
    z = predictions(ref['path'], ref['evaluation_sha256'], ref['predictions_sha256'])
    k = model if model in z else 'big' if role == 'teacher' else 'small'
    return z['uids'].astype(str), z['y'], z[k]


def metric(y, z):
    return dict(accuracy=float(np.mean(y == z) * 100),
                balanced_accuracy=mean(float(np.mean(z[y == c] == c)) for c in np.unique(y)) * 100)


def csv_write(path, rows):
    if not rows: return
    path = require_report_output(path)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def baseline_complementarity(manifest):
    frozen = manifest['frozen']; rows = []
    for pair, dataset, subjects in p.CASES:
        big, small = pair.split('_')
        for subject in range(subjects):
            for seed in (666, 667, 668):
                refs = [frozen['references'][p.key(dataset, m, subject, seed)] for m in (big, small)]
                buid, y, b = prediction(refs[0], big, 'teacher')
                suid, sy, s = prediction(refs[1], small, 'student')
                if not np.array_equal(buid, suid) or not np.array_equal(y, sy): raise ValueError('CE trial pairing differs')
                bc, sc = b == y, s == y
                rows.append(dict(pair=pair, dataset=dataset, subject=subject, seed=seed,
                    teacher_accuracy=float(bc.mean() * 100), student_accuracy=float(sc.mean() * 100),
                    teacher_correct_student_wrong=float((bc & ~sc).mean() * 100),
                    student_correct_teacher_wrong=float((sc & ~bc).mean() * 100),
                    both_wrong=float((~bc & ~sc).mean() * 100),
                    oracle_union_accuracy=float((bc | sc).mean() * 100),
                    evidence_scope='descriptive_held_out_CE_predictions; oracle_is_not_achievable_DML_gain'))
    return rows


def collect(manifest):
    rows = []
    for job in manifest['jobs']:
        if not p.complete(job): continue
        out = p.folder(job); path = out / 'evaluation.json'; doc = json.loads(path.read_text())
        if doc['identity']['parameter_sha256'] != job['parameter_sha256']: raise ValueError('Wrong module recipe')
        ref = dict(path=str(path), evaluation_sha256=f.sha(path), predictions_sha256=f.sha(out / 'predictions.npz'))
        for role, model in zip(('teacher', 'student'), job['pair'].split('_')):
            ce = manifest['frozen']['references'][p.key(job['dataset'], model, job['subject'], job['seed'])]
            uid, y, z = prediction(ref, model, role); cu, cy, cz = prediction(ce, model, role)
            if not np.array_equal(uid, cu) or not np.array_equal(y, cy): raise ValueError('Ablation versus CE trials differ')
            value, baseline = metric(y, z), metric(y, cz)
            for k in value:
                if abs(doc['models'][model][k] - value[k]) > 1e-8: raise ValueError('Saved metric differs from predictions')
            row = dict(pair=job['pair'], dataset=job['dataset'], role=role, model=model, method=job['method'],
                       subject=job['subject'], seed=job['seed'], epochs=100,
                       parameter_sha256=job['parameter_sha256'], source=str(path), CE_source=ce['path'])
            for k in value: row.update({k: value[k], 'CE_' + k: baseline[k], 'delta_' + k: value[k] - baseline[k]})
            rows.append(row)
    return rows


def summarize(manifest, rows, complementary):
    summary, baseline = [], {}
    for pair, dataset, subjects in p.CASES:
        ce_rows = [r for r in complementary if r['pair'] == pair and r['dataset'] == dataset]
        baseline[pair + ':' + dataset] = {k: mean(r[k] for r in ce_rows) for k in (
            'teacher_accuracy', 'student_accuracy', 'teacher_correct_student_wrong',
            'student_correct_teacher_wrong', 'both_wrong', 'oracle_union_accuracy')}
        for role, model in zip(('teacher', 'student'), pair.split('_')):
            for method in p.METHODS:
                group = [r for r in rows if (r['pair'], r['dataset'], r['role'], r['method']) == (pair, dataset, role, method)]
                required = {(s, z) for s in range(subjects) for z in (666, 667, 668)}
                observed = {(r['subject'], r['seed']) for r in group}
                if len(observed) != len(group): raise ValueError('Duplicate subject/seed records')
                item = dict(pair=pair, dataset=dataset, role=role, model=model, method=method,
                            completed=len(group), expected=len(required), complete=observed == required)
                for metric_name in ('accuracy', 'balanced_accuracy'):
                    item[metric_name] = mean(r[metric_name] for r in group) if item['complete'] else None
                    diffs = ([mean(r['delta_' + metric_name] for r in group if r['subject'] == s)
                              for s in range(subjects)] if item['complete'] else [])
                    delta = mean(diffs) if diffs else None
                    half = float(t.ppf(.975, subjects - 1)) * stdev(diffs) / sqrt(subjects) if diffs else None
                    item['delta_' + metric_name] = delta
                    item['CI95_' + metric_name] = [delta - half, delta + half] if diffs else None
                    item['positive_subjects_' + metric_name] = sum(d > 1e-10 for d in diffs) if diffs else None
                summary.append(item)
    return summary, baseline


def workbook(report, manifest, summary):
    wb = Workbook(); wb.remove(wb.active)
    frozen = manifest['frozen']
    progress = wb.create_sheet('进度')
    progress.append(['pair', 'dataset', 'method', 'completed', 'expected', 'status'])
    for row in summary:
        if row['role'] == 'student':
            progress.append([p.label(row['pair']), row['dataset'], DISPLAY[row['method']], row['completed'], row['expected'], '完整' if row['complete'] else '待完成'])
    for cell in progress[1]:
        cell.fill = PatternFill('solid', fgColor='1F4E78'); cell.font = Font(bold=True, color='FFFFFF')
    for row in progress.iter_rows():
        for cell in row: cell.alignment = Alignment(horizontal='center', vertical='center')
    for col in ('A', 'B', 'C'): progress.column_dimensions[col].width = 25
    for col in ('D', 'E', 'F'): progress.column_dimensions[col].width = 16
    progress.sheet_view.showGridLines = False; progress.freeze_panes = 'A2'
    for role in ('student', 'teacher'):
        for measure, suffix in (('accuracy', 'Accuracy'), ('balanced_accuracy', 'BA')):
            ws = wb.create_sheet(('学生' if role == 'student' else '教师') + suffix)
            tasks = [(pair, dataset, subjects) for pair, dataset, subjects in p.CASES]
            ws.append(['student', 'method'] + [p.label(pair) + '\n' + dataset for pair, dataset, _ in tasks])
            for cell in ws[1]:
                cell.fill = PatternFill('solid', fgColor='1F4E78'); cell.font = Font(bold=True, color='FFFFFF')
                cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
            ws.row_dimensions[1].height = 42
            ce_scores = {}
            for pair, dataset, subjects in tasks:
                for r, model in zip(('teacher', 'student'), pair.split('_')):
                    scores = []
                    for subject in range(subjects):
                        for seed in (666, 667, 668):
                            ref = frozen['references'][p.key(dataset, model, subject, seed)]
                            _, y, z = prediction(ref, model, r); scores.append(metric(y, z)[measure])
                    ce_scores[pair, dataset, r] = mean(scores)
            if role == 'student':
                ws.append(['teacher reference', 'none'] + [ce_scores[pair, dataset, 'teacher'] for pair, dataset, _ in tasks])
                for cell in ws[2]: cell.fill = PatternFill('solid', fgColor='FAC090')
            models = list(dict.fromkeys(pair.split('_')[0 if role == 'teacher' else 1] for pair, _, _ in tasks))
            for model in models:
                for method in ('CE', *p.METHODS):
                    values = []
                    for pair, dataset, _ in tasks:
                        if pair.split('_')[0 if role == 'teacher' else 1] != model:
                            values.append(None); continue
                        if method == 'CE': values.append(ce_scores[pair, dataset, role]); continue
                        found = next(r for r in summary if (r['pair'], r['dataset'], r['role'], r['method']) == (pair, dataset, role, method))
                        values.append(found[measure])
                    ws.append([f.NAMES[model], DISPLAY[method]] + values)
                    row = ws.max_row
                    if method == 'CE':
                        for cell in ws[row]: cell.fill = PatternFill('solid', fgColor='FAC090' if role == 'teacher' else '93CDDD')
                    elif role == 'student':
                        for col, ((pair, dataset, _), value) in enumerate(zip(tasks, values), 3):
                            if value is None: continue
                            greater_big = value > ce_scores[pair, dataset, 'teacher']
                            greater_small = value > ce_scores[pair, dataset, 'student']
                            color = 'FFC7CE' if greater_big and greater_small else 'C6EFCE' if greater_big else 'FFF2CC' if greater_small else None
                            if color: ws.cell(row, col).fill = PatternFill('solid', fgColor=color)
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(horizontal='center', vertical='center')
                    if cell.column >= 3: cell.number_format = '0.00'
            ws.append([])
            for text, color in [('大于二者：高于匹配教师CE与学生CE', 'FFC7CE'), ('大于大模型：仅高于教师CE', 'C6EFCE'), ('大于小模型：仅高于学生CE', 'FFF2CC')]:
                ws.append([text]); ws.cell(ws.max_row, 1).fill = PatternFill('solid', fgColor=color)
                ws.merge_cells(start_row=ws.max_row, start_column=1, end_row=ws.max_row, end_column=7)
            for note in [f'{suffix} (%)；各被试在种子666/667/668内等权，再对种子等权。',
                         'none=监督CE；100 epoch；30%校准/70%测试；只加一个模块；空白表示队列未齐或不在范围。',
                         'CE是用户选定的当前正式来源；辅助头与新同伴不能改变原模型的CE随机位置及原生batch更新次数。',
                         '诊断梯度来自校准训练batch；CE互补错误来自留出预测的描述性分析，不用于调参。']:
                ws.append([note]); ws.merge_cells(start_row=ws.max_row, start_column=1, end_row=ws.max_row, end_column=7)
                ws.cell(ws.max_row, 1).alignment = Alignment(horizontal='left', wrap_text=True)
                ws.row_dimensions[ws.max_row].height = 30
            ws.column_dimensions['A'].width = 23; ws.column_dimensions['B'].width = 19
            for c in ('C', 'D', 'E', 'F', 'G'): ws.column_dimensions[c].width = 28
            ws.sheet_view.showGridLines = False; ws.freeze_panes = 'C2'
    for role in ('student', 'teacher'):
        ws = wb.create_sheet(('学生' if role == 'student' else '教师') + '相对CE')
        ws.append(['student', 'method', '配对', '数据集', '完成/应有',
                   'ΔAccuracy (pp)', '95% CI', 'ΔBA (pp)', '95% CI', 'Accuracy正增益被试/总数'])
        for item in summary:
            if item['role'] != role: continue
            subjects = next(n for pair, ds, n in p.CASES if (pair, ds) == (item['pair'], item['dataset']))
            intervals = []
            for measure in ('accuracy', 'balanced_accuracy'):
                ci = item['CI95_' + measure]
                intervals.append(f'[{ci[0]:+.2f}, {ci[1]:+.2f}]' if ci is not None else None)
            ws.append([f.NAMES[item['model']], DISPLAY[item['method']], p.label(item['pair']), item['dataset'],
                       f"{item['completed']}/{item['expected']}", item['delta_accuracy'], intervals[0],
                       item['delta_balanced_accuracy'], intervals[1],
                       f"{item['positive_subjects_accuracy']}/{subjects}" if item['complete'] else None])
            for col in (6, 8):
                cell = ws.cell(ws.max_row, col); cell.number_format = '+0.00;-0.00;0.00'
                if cell.value is not None and cell.value != 0:
                    cell.fill = PatternFill('solid', fgColor='C6EFCE' if cell.value > 0 else 'FFC7CE')
        for cell in ws[1]:
            cell.fill = PatternFill('solid', fgColor='1F4E78'); cell.font = Font(bold=True, color='FFFFFF')
        for row in ws.iter_rows():
            for cell in row: cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        for col in ('A', 'B', 'D', 'E', 'F', 'H', 'J'): ws.column_dimensions[col].width = 21
        for col in ('C', 'G', 'I'): ws.column_dimensions[col].width = 29
        ws.append(['仅完整被试×三种子后填汇总；先在被试内平均种子，再以被试配对差计算 t 区间。pp=百分点。'])
        ws.merge_cells(start_row=ws.max_row, start_column=1, end_row=ws.max_row, end_column=10)
        ws.append(['差值表绿色=高于匹配CE，红色=低于匹配CE；颜色不代表统计显著。绝对成绩表另用三色比较教师和学生CE。'])
        ws.merge_cells(start_row=ws.max_row, start_column=1, end_row=ws.max_row, end_column=10)
        for row in (ws.max_row - 1, ws.max_row):
            ws.cell(row, 1).alignment = Alignment(horizontal='left', wrap_text=True); ws.row_dimensions[row].height = 30
        ws.freeze_panes = 'C2'; ws.sheet_view.showGridLines = False
    ws = wb.create_sheet('CE互补错误')
    ws.append(['配对', '数据集', '教师Accuracy (%)', '学生Accuracy (%)',
               '教师对/学生错 (%)', '学生对/教师错 (%)', '都错 (%)', '完美选择上界 (%)'])
    _, baseline = summarize(manifest, [], baseline_complementarity(manifest))
    for pair, dataset, _ in p.CASES:
        row = baseline[pair + ':' + dataset]
        ws.append([p.label(pair), dataset] + [row[k] for k in (
            'teacher_accuracy', 'student_accuracy', 'teacher_correct_student_wrong',
            'student_correct_teacher_wrong', 'both_wrong', 'oracle_union_accuracy')])
    for cell in ws[1]:
        cell.fill = PatternFill('solid', fgColor='1F4E78'); cell.font = Font(bold=True, color='FFFFFF')
    for row in ws.iter_rows():
        for cell in row:
            cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
            if cell.row > 1 and cell.column > 2: cell.number_format = '0.00'
    for col in ('A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'): ws.column_dimensions[col].width = 26
    ws.append(['全部来自已有CE留出预测的描述性分析，不用于选择方法或调参。上界假设每条试次都能完美选择正确模型，不是DML预期增益。'])
    ws.merge_cells(start_row=ws.max_row, start_column=1, end_row=ws.max_row, end_column=8)
    ws.cell(ws.max_row, 1).alignment = Alignment(horizontal='left', wrap_text=True); ws.row_dimensions[ws.max_row].height = 40
    ws.freeze_panes = 'C2'; ws.sheet_view.showGridLines = False
    ws = wb.create_sheet('机制假设与证据')
    ws.append(['模块', '需要同伴', '可检验的假设', '本轮实际记录', '尚不能据此宣称'])
    for row in [
        ['DML', '是', '同伴的类别信息能纠正自身错误', '同配方单模块增益；双向互补错误；KL与主CE梯度关系', '模型趋同即学到正确知识；大模型总更可靠'],
        ['DS', '否', '中间层额外标签信号改善训练', '同配方单模块增益；辅助头训练准确率；CE梯度关系', '已证明梯度消失或表征泛化；已证明跨模型协同'],
        ['AT', '是', '同伴激活能量的分布具有可迁移含义', '同配方单模块增益；真实/试次打乱/时间平移目标的损失；轴尺寸；梯度关系', '能量图就是QK注意力；打乱损失诊断等于打乱训练因果对照'],
        ['CAM', '否', '时间共享的平均分类约束改善少样本训练', '同配方单模块增益；辅助头训练准确率；梯度关系；平均算子的时间反转不变性', '已定位关键EEG时间段；已排除额外头/损失尺度/dropout解释'],
    ]: ws.append(row)
    for cell in ws[1]:
        cell.fill = PatternFill('solid', fgColor='1F4E78'); cell.font = Font(bold=True, color='FFFFFF')
    for row in ws.iter_rows():
        for cell in row: cell.alignment = Alignment(vertical='center', wrap_text=True)
    ws.column_dimensions['A'].width = 12; ws.column_dimensions['B'].width = 14
    for col in ('C', 'D', 'E'): ws.column_dimensions[col].width = 56
    for row in range(2, 6): ws.row_dimensions[row].height = 74
    ws.append(['梯度和辅助头诊断来自校准训练批次，不是内验证或因果证明；四项都为候选，不预设最终全部保留。'])
    ws.merge_cells(start_row=ws.max_row, start_column=1, end_row=ws.max_row, end_column=5)
    ws.cell(ws.max_row, 1).alignment = Alignment(wrap_text=True); ws.row_dimensions[ws.max_row].height = 40
    ws.freeze_panes = 'C2'; ws.sheet_view.showGridLines = False
    wb.save(require_report_output(report / '四模块单独对CE.xlsx'))


def diagnostics(manifest, report):
    rows = []
    for job in manifest['jobs']:
        if not p.complete(job): continue
        path = p.folder(job) / 'diagnostics.json'
        doc = json.loads(path.read_text())
        for probe in doc['probes']:
            fields = ('epoch', 'parameter', 'main_ce', 'module_loss', 'effective_weight', 'main_gradient_norm',
                      'auxiliary_gradient_norm', 'cosine', 'auxiliary_to_main_ratio')
            row = {k: job[k] for k in ('pair', 'dataset', 'method', 'subject', 'seed')}
            row.update(model=probe['model'], scope=doc['scope'])
            row.update({k: probe.get(k) for k in fields})
            row['extras_json'] = json.dumps({k: v for k, v in probe.items() if k not in (*fields, 'model', 'scope')}, ensure_ascii=False)
            rows.append(row)
    csv_write(report / '机制诊断_校准训练批次.csv', rows)
    return len(rows)


def main():
    artifact, report = p.roots(); manifest = json.loads((artifact / 'manifest.json').read_text())
    complementary = baseline_complementarity(manifest); rows = collect(manifest)
    summary, baseline = summarize(manifest, rows, complementary)
    csv_write(report / 'CE互补错误_逐被试种子.csv', complementary)
    csv_write(report / '单模块_逐被试种子.csv', rows)
    csv_write(report / '单模块_汇总.csv', summary)
    diagnostic_rows = diagnostics(manifest, report)
    f.write_json(require_report_output(report / 'summary.json'), dict(
        CE_reference='current_user_selected_CE', completed_pair_jobs=sum(p.complete(j) for j in manifest['jobs']),
        total_pair_jobs=len(manifest['jobs']), standalone_conditions=p.METHODS, calibration_diagnostic_rows=diagnostic_rows,
        results=summary, baseline_complementarity=baseline,
        interpretation='Complementarity is descriptive; oracle_union is a ceiling under perfect routing, not an expected DML gain.'))
    workbook(report, manifest, summary)
    print(json.dumps(dict(completed_model_records=len(rows), expected_model_records=1056,
                          report=str(report)), ensure_ascii=False))


if __name__ == '__main__': main()
