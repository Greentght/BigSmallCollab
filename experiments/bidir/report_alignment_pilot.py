"""Pilot OOF validation results; never label them as held-out test accuracy."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import csv
import json
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from experiments.bidir import alignment_pilot_protocol as p, repair_cv_protocol as cv
from experiments.storage import require_report_output


def main():
    c = p.settings(); root, report = p.roots(c)
    f = json.loads((root / 'frozen.json').read_text())
    jobs = json.loads((report / 'manifest.json').read_text())['jobs']
    complete = [s for s in jobs if p.complete(root, s)]
    wb = Workbook(); notes = wb.active; notes.title = '说明与进度'
    notes.append(['项目', '内容'])
    for row in [('范围', '三组配对各两名受试者（索引0、1）；不能作为全数据集结果。'),
        ('协议', '100 epoch；666/667/668；30%校准集内分层三折OOF验证；70%测试集未评估。'),
        ('参考', '复用同配方、初始化及UID的54个已完成DML-DS验证折；不新增CE或DS-only。'),
        ('新方案', 'D=32，时间位置上限8（CBraMod当前层4）；中间层，两个方向各0.1，预热5轮、渐增5轮。'),
        ('投影', '每方向接收侧可学习投影，目标侧固定随机投影；避免双方投影器共同坍缩。'),
        ('关系', '每条trial内部时间位置P×P关系；中心化余弦MSE或去对角线softmax/KL，温度0.5。'),
        ('语义', 'D是潜在特征，P×P是位置关系，均不声称是原始电极C×时间归因。'),
        ('指标', '每受试者/种子合并三折预测后计算Acc、BA和交叉熵；先被试等权，再三个种子等权。'),
        ('完整性', '缺任一受试者、种子、折时汇总留空；本轮没有可匹配的CE验证参考，不按CE着色。'),
        ('进度', f'{len(complete)}/{len(jobs)}个新增正式训练单元完成')]:
        notes.append(row)
    rows = []
    oldroot, _ = cv.roots(cv.settings())
    for case in c['cases']:
        pair, dataset = case['pair'], case['dataset']
        case = dict(case, subjects=len(c['subjects']))
        cohorts = {'dml_ds_reference': [v['job'] for v in f['baselines'].values()
                    if (v['job']['pair'], v['job']['dataset']) == (pair, dataset)]}
        cohorts.update({method: [s for s in complete if (s['pair'], s['dataset'], s['method']) ==
                                 (pair, dataset, method)] for method in c['methods']})
        scores = {}
        for method, group in cohorts.items():
            scores[method] = cv.oof_metrics(c, f, oldroot if method == 'dml_ds_reference' else root, case, group) if len(group) == 18 else None
            for role, model in zip(('teacher', 'student'), pair.split('_')):
                result = scores[method][model] if scores[method] else None
                rows.append(dict(pair=pair, dataset=dataset, model=model, role=role, method=method,
                    evaluation_scope='calibration_oof_validation', completed_folds=len(group), expected_folds=18,
                    subjects='0,1', seeds='666,667,668', epochs=100,
                    accuracy_percent=float(result['accuracy']) if result else None,
                    balanced_accuracy_percent=float(result['balanced_accuracy']) if result else None,
                    cross_entropy=result['cross_entropy'] if result else None))
        for metric, suffix in [('accuracy', 'Acc'), ('balanced_accuracy', 'BA')]:
            ws = wb.create_sheet(f'{p.label(pair)}_{suffix}')
            ws.append(['student', 'method', dataset])
            for model in pair.split('_'):
                for method in cohorts:
                    result = scores[method]
                    ws.append([model, method, float(result[model][metric]) if result else None])
            ws.append([]); ws.append(['OOF验证Accuracy (%)' if metric == 'accuracy' else 'OOF验证Balanced Accuracy (%)'])
            ws.append(['仅受试者索引0、1；不是最终70%测试结果；缺任一折留空。'])
    for ws in wb:
        ws.sheet_view.showGridLines = False; ws.freeze_panes = 'C2'
        for cell in ws[1]:
            cell.fill = PatternFill('solid', fgColor='1F4E78'); cell.font = Font(bold=True, color='FFFFFF')
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
                if isinstance(cell.value, float):
                    cell.number_format = '0.00'
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = 30
    notes.column_dimensions['B'].width = 110
    out = require_report_output(report / '投影与关系矩阵_三折验证试验.xlsx')
    tmp = out.with_name('.alignment.tmp.xlsx'); wb.save(tmp); tmp.replace(out)
    with require_report_output(report / 'validation_summary.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    p.write_json(report / 'summary.json', dict(completed=len(complete), total=len(jobs),
        reused_dml_ds_folds=54, metrics=rows, workbook=str(out), final_test_evaluated=False))


if __name__ == '__main__':
    main()
