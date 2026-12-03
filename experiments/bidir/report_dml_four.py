"""Report the independent four-setting DML-DS search; keep AT unchanged."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import csv
import json
from pathlib import Path
from statistics import mean

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from experiments.bidir import dml_four_protocol as p
from experiments.bidir import repair_cv_protocol as cv
from experiments.bidir.report_dml_at_inventory import source, metric
from experiments.storage import require_report_output


def main():
    c = p.settings(); root, report = p.roots(); frozen = json.loads((root / 'frozen.json').read_text())
    search = json.loads((report / 'manifest_D.json').read_text())['jobs']
    final_path = root / 'final_manifest.json'
    final = json.loads(final_path.read_text())['jobs'] if final_path.exists() else []
    book = Workbook(); overview = book.active; overview.title = '进度与说明'
    search_done = sum(p.complete(root, s) for s in search)
    final_done = sum(p.complete(root, s) for s in final)
    for row in [('项目', '四组 DML-DS；固定 CE，AT 保留原配方和结果'),
        ('验证完成/总数', f'{search_done}/{len(search)}'), ('最终重训完成/总数', f'{final_done}/{len(final)}'),
        ('协议', '宽带源；每被试30%训练/70%测试；训练池内三折；100轮；666/667/668。'),
        ('选参', '学生OOF验证Accuracy；同分比较OOF交叉熵，再按D0优先的候选顺序。'),
        ('固定项', '原配方初始化、随机数流程、预处理、划分、batch、教师优化器及训练轮数。'),
        ('结果', '每种子内被试等权，再三种子等权；缺任一记录留空；不以外部测试分数选参。'),
        ('历史', '这些组合根据已有测试表现圈定，属于开发性调参。原参数与报告继续保留。')]: overview.append(row)
    candidates = book.create_sheet('验证候选')
    header = ['pair', 'dataset', 'profile', 'completed', 'expected', 'Accuracy (%)', 'Balanced Accuracy (%)', 'cross_entropy', 'parameters']
    candidates.append(header); summaries = []
    for case in c['cases']:
        for profile in c['profiles']:
            cohort = [s for s in search if (s['pair'], s['dataset'], s['profile']) == (case['pair'], case['dataset'], profile)]
            done = sum(p.complete(root, s) for s in cohort); values = None
            if done == len(cohort):
                values = cv.oof_metrics(c, frozen, root, case, cohort)[case['pair'].split('_')[1]]
            record = dict(pair=case['pair'], dataset=case['dataset'], profile=profile,
                completed=done, expected=len(cohort), accuracy=float(values['accuracy']) if values else None,
                balanced_accuracy=float(values['balanced_accuracy']) if values else None,
                cross_entropy=float(values['cross_entropy']) if values else None,
                parameters=json.dumps(cohort[0]['parameters'], ensure_ascii=False, sort_keys=True))
            summaries.append(record); candidates.append(list(record.values()))
    final_summary = []
    for index, case in enumerate(c['cases'], 1):
        pair, ds = case['pair'], case['dataset']; big, small = pair.split('_')
        refs = [frozen['references'][f'{pair}:{ds}:{u}:{z}'] for u in range(case['subjects']) for z in c['seeds']]
        students = [source(r['ce_reference']['path']) for r in refs]
        teachers = [source(r['teacher_ce_reference']['path']) for r in refs]
        prior = [source(r['baseline']['evaluation']) for r in refs]
        cohort = [s for s in final if (s['pair'], s['dataset']) == (pair, ds)]
        valid = len(cohort) == case['subjects'] * 3 and all(p.complete(root, s) for s in cohort)
        fresh = [source(str(p.folder(root, s) / 'evaluation.json')) for s in cohort] if valid else []
        for field, title in [('accuracy', 'Acc'), ('balanced_accuracy', 'BA')]:
            ws = book.create_sheet(f'{index}_{p.label(pair)}_{title}')
            ws.append(['student', 'method', ds])
            teacher_score = float(mean(metric(r, big, 'big')[field] for r in teachers))
            ce_score = float(mean(metric(r, small, 'small')[field] for r in students))
            old_score = float(mean(metric(r, small, 'small')[field] for r in prior))
            new_score = float(mean(metric(r, small, 'small')[field] for r in fresh)) if valid else None
            ws.append([big, 'none（固定历史参考）', teacher_score]); ws.append([small, 'none', ce_score])
            ws.append([small, 'DML-DS（本轮前）', old_score]); ws.append([small, 'DML-DS（本轮选定）', new_score])
            for row, color in ((2, 'FAC090'), (3, '93CDDD')):
                for cell in ws[row]: cell.fill = PatternFill('solid', fgColor=color)
            for row in (4, 5):
                value = ws.cell(row, 3).value
                color = ('FFC7CE' if value > ce_score else 'C6EFCE') if value is not None and value > teacher_score else ('FFF2CC' if value is not None and value > ce_score else None)
                if color: ws.cell(row, 3).fill = PatternFill('solid', fgColor=color)
            for row, label, color in ((7, '大于小模型CE', 'FFF2CC'), (8, '大于教师CE', 'C6EFCE'), (9, '大于二者CE', 'FFC7CE')):
                ws.cell(row, 1, label).fill = PatternFill('solid', fgColor=color)
            ws.cell(11, 1, 'Accuracy (%)' if field == 'accuracy' else 'Balanced Accuracy (%)')
            if field == 'accuracy':
                final_summary.append(dict(pair=pair, dataset=ds, ce=ce_score, prior_dml_ds=old_score,
                    selected_dml_ds=new_score, completed=sum(p.complete(root, s) for s in cohort), expected=case['subjects'] * 3))
    for ws in book:
        ws.sheet_view.showGridLines = False; ws.freeze_panes = 'C2'
        for cell in ws[1]: cell.fill = PatternFill('solid', fgColor='1F4E78'); cell.font = Font(bold=True, color='FFFFFF')
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
                if isinstance(cell.value, float): cell.number_format = '0.00'
        for col in ws.columns: ws.column_dimensions[col[0].column_letter].width = 24
    overview.column_dimensions['B'].width = 100; candidates.column_dimensions['I'].width = 90
    path = require_report_output(report / '四组DMLDS_固定CE_调参进度.xlsx')
    temp = path.with_name('.four_report.tmp.xlsx'); book.save(temp); temp.replace(path)
    with require_report_output(report / 'validation_candidates.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0])); writer.writeheader(); writer.writerows(summaries)
    p.write_json(require_report_output(report / 'summary.json'), dict(methods=['dml_ds'],
        search_completed=search_done, search_total=len(search), final_completed=final_done,
        final_total=len(final), selected_results=final_summary, workbook=str(path), candidates=summaries))


if __name__ == '__main__': main()
