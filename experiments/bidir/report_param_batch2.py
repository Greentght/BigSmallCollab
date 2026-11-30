"""Complete-cohort reports for the five-setting local search."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'

from collections import defaultdict
import csv
import json
from math import sqrt
from statistics import mean, stdev

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from scipy.stats import t
import yaml

from experiments.bidir.param_batch2_protocol import (
    ROOT, BATCH1, complete, result_path, roots, settings, sha, write_json)
from experiments.storage import require_report_output

NAMES = {'cbramod': 'CBraMod', 'mirepnet': 'MIRepNet', 'neurogpt': 'NeuroGPT', 'ifnet': 'IFNet', 'adfcnn': 'ADFCNN'}
LABELS = {'BNCI2014001': '001', 'BNCI2014001-4': '001-4', 'BNCI2014004': '004', 'BNCI2015001': '15001', 'AlexMI': 'AlexMI'}


def main():
    cfg = settings(); root, report = roots(cfg)
    manifest = json.loads((report / 'manifest.json').read_text())
    final_path = root / 'final_manifest.json'
    final = json.loads(final_path.read_text()) if final_path.exists() else None
    source = ROOT / 'results/dml_ds_fewshot_100epoch_ce_compare_v1/DMLDS_100epoch_逐被试种子.csv'
    if sha(source) != json.loads((root / 'frozen.json').read_text())['historical_report_sha256']:
        raise ValueError('Historical reference changed')
    with source.open(encoding='utf-8-sig') as stream:
        historical = {(r['pair'], r['dataset'], r['role'], int(r['subject']), int(r['seed'])): r for r in csv.DictReader(stream)}
    with (BATCH1 / 'subject_seed_results.csv').open(encoding='utf-8-sig') as stream:
        previous = {(r['pair'], r['dataset'], r['student'].lower(), int(r['subject']), int(r['seed'])): r
                    for r in csv.DictReader(stream) if r['phase'] == 'final'}
    groups = defaultdict(list); raw = []
    search_done = reused = final_done = 0
    for spec in manifest['jobs'] + (final['jobs'] if final else []):
        if not complete(root, spec):
            continue
        if spec['phase'] == 'search':
            search_done += 1; reused += int('reuse' in spec)
        else:
            final_done += 1
        doc = json.loads(result_path(root, spec).read_text())
        groups[spec['phase'], spec['pair'], spec['dataset'], spec['profile']].append((spec, doc))
        for model, scores in doc['models'].items():
            raw.append(dict(student=NAMES[model], method='dml_ds', pair=spec['pair'], dataset=spec['dataset'],
                profile=spec['profile'], phase=spec['phase'], subject=spec['subject'], seed=spec['seed'], epochs=100,
                accuracy_percent=scores['accuracy'], balanced_accuracy_percent=scores['balanced_accuracy'],
                reused='reuse' in spec, source=str(result_path(root, spec))))

    def cohort(phase, case, profile):
        rr = groups[phase, case['pair'], case['dataset'], profile]
        expected = {(s, z) for s in range(case['subjects']) for z in cfg['seeds']}
        if len(rr) != len(expected):
            return None
        if {(s['subject'], s['seed']) for s, _ in rr} != expected:
            raise ValueError('Duplicate subject/seed records')
        return rr

    def aggregate(phase, case, profile, model, metric):
        rr = cohort(phase, case, profile)
        return mean(d['models'][model][metric] for _, d in rr) if rr else None

    wb = Workbook(); notes = wb.active; notes.title = '说明'
    notes.append(['项目', '内容'])
    for row in [
        ('范围', '只重调首批学生未超过none的五组；原四组成功配置保存在configs/experiments/fewshot_dml_ds_preserved_recipes_v1.yaml。'),
        ('预算', '100 epoch；种子666/667/668；被试内30%校准/70%测试。六候选共846项，其中L0复用141项，新增搜索705项，最终最多新增141项。'),
        ('选参', '校准集内部80%/20%划分；按学生验证Balanced Accuracy选参，同分优先L0；不按测试成绩保留旧配方或挑新配方。'),
        ('变体', 'L0=首批选定配方；L1学生DS减半；L2学生接收KL减半；L3学生学习率降低；L4学生WD除10；L5学生接收KL加倍。'),
        ('固定', '教师DS/KL/优化器/lr/wd、共同batch、温度均保持每组L0设置；全部候选保留两侧DS与双向KL。'),
        ('对照', 'CE和原DML-DS是历史100轮参考；首批配方是同内核独立RNG参考。没有新增CE-only/DS-only任务。'),
        ('聚合', 'Accuracy与Balanced Accuracy均0–100；每种子内被试等权，再三种子等权。缺任何被试或种子时聚合为空。'),
        ('统计', '先被试内平均三种子差，再跨被试计算双侧95%配对t区间；未经多重比较校正。'),
        ('解释', '这五组依据已观察测试表现圈定，为探索性开发；历史参考存在RNG配方差异，不能把整体配方收益单独归因于损失。'),
        ('颜色', '橙=教师none；蓝=学生none；黄>学生none；绿>教师none；红>二者；严格大于，等于不计。')]:
        notes.append(row)
    val = wb.create_sheet('内部验证'); val.append(['student', 'method', 'teacher', 'dataset', 'profile', '完成', '应有', '验证BA', '选中'])
    params = wb.create_sheet('每组实际候选'); params.append(['student', 'method', 'teacher', 'dataset', 'profile', 'student_DS', 'KL_S_from_B', 'KL_B_from_S', 'T', 'student_lr', 'student_wd', 'batch'])
    gains = wb.create_sheet('最终增益与区间'); gains.append(['student', 'method', 'teacher', 'dataset', 'metric', 'reference', 'delta_pp', 'ci95_low', 'ci95_high'])
    resolved = []
    for case in cfg['cases']:
        pair, dataset = case['pair'], case['dataset']; big, small = pair.split('_')
        chosen = final['selection']['selected'][pair + ':' + dataset] if final else None
        for name, profile in case['profiles'].items():
            rr = groups['search', pair, dataset, name]
            val.append([NAMES[small], 'dml_ds', NAMES[big], LABELS[dataset], name, len(rr), case['subjects'] * 3,
                        aggregate('search', case, name, small, 'balanced_accuracy'), '是' if name == chosen else ''])
            params.append([NAMES[small], 'dml_ds', NAMES[big], LABELS[dataset], name, profile['alpha'],
                profile['weight'], profile['weight_big'], profile['temperature'], profile['student_lr'],
                cfg['student_training'][small]['weight_decay'] * profile['student_wd_scale'], profile['batch_size']])
        for metric, suffix in [('accuracy', 'Acc'), ('balanced_accuracy', 'BA')]:
            ws = wb.create_sheet(f'{NAMES[big]}_{NAMES[small]}_{LABELS[dataset]}_{suffix}')
            ws.append(['student', 'method', LABELS[dataset]])
            expected = [(s, z) for s in range(case['subjects']) for z in cfg['seeds']]
            def historical_score(role, ref):
                field = ref + ('_accuracy' if metric == 'accuracy' else '_BA')
                return mean(float(historical[pair, dataset, role, s, z][field]) for s, z in expected)
            ce_big, ce_small = historical_score('big', 'CE'), historical_score('small', 'CE')
            ws.append([NAMES[big], 'none', ce_big]); ws.append([NAMES[small], 'none', ce_small])
            for row, color in [(2, 'FAC090'), (3, '93CDDD')]:
                for cell in ws[row]: cell.fill = PatternFill('solid', fgColor=color)
            current = cohort('final', case, chosen) if chosen else None
            for role, model in [('small', small), ('big', big)]:
                prev_field = 'accuracy_percent' if metric == 'accuracy' else 'balanced_accuracy_percent'
                prior = mean(float(previous[pair, dataset, model, s, z][prev_field]) for s, z in expected)
                tuned = aggregate('final', case, chosen, model, metric) if chosen else None
                for label, value in [('dml_ds_original', historical_score(role, 'DMLDS')),
                                     ('dml_ds_batch1', prior), ('dml_ds_batch2', tuned)]:
                    ws.append([NAMES[model], label, value])
                    if value is not None:
                        a, b = value > ce_big, value > ce_small
                        color = 'FFC7CE' if a and b else 'C6EFCE' if a else 'FFF2CC' if b else None
                        if color: ws.cell(ws.max_row, 3).fill = PatternFill('solid', fgColor=color)
                if current:
                    for ref in ['CE', 'DMLDS', 'batch1']:
                        differences = defaultdict(list)
                        for spec, doc in current:
                            s, z = spec['subject'], spec['seed']
                            base_score = (float(previous[pair, dataset, model, s, z][prev_field]) if ref == 'batch1' else
                                float(historical[pair, dataset, role, s, z][ref + ('_accuracy' if metric == 'accuracy' else '_BA')]))
                            differences[s].append(doc['models'][model][metric] - base_score)
                        values = [mean(v) for v in differences.values()]; delta = mean(values)
                        half = float(t.ppf(.975, len(values)-1)) * stdev(values) / sqrt(len(values))
                        gains.append([NAMES[model], 'dml_ds_batch2', NAMES[big], LABELS[dataset], metric, ref,
                                      delta, delta-half, delta+half])
            ws.append([]); ws.append(['Accuracy (%)' if metric == 'accuracy' else 'Balanced Accuracy (%)'])
            ws.append(['100 epoch；666/667/668；完整被试与种子等权平均；空白=最终结果未完整。'])
            ws.append(['橙教师none；蓝学生none；黄>学生；绿>教师；红>二者。'])
        if chosen and cohort('final', case, chosen):
            resolved.append(dict(pair=pair, dataset=dataset, selected_profile=chosen,
                                 alpha_big=cfg['alpha_big'], **case['profiles'][chosen]))
    if len(resolved) == len(cfg['cases']):
        require_report_output(report / 'selected_recipes.yaml').write_text(yaml.safe_dump(
            dict(method='dml_ds', epochs=100, seeds=cfg['seeds'], selected=resolved,
                 selection=final['selection']), allow_unicode=True, sort_keys=False))
    for ws in wb:
        ws.sheet_view.showGridLines = False; ws.freeze_panes = 'C2'
        for cell in ws[1]:
            cell.fill = PatternFill('solid', fgColor='1F4E78'); cell.font = Font(bold=True, color='FFFFFF')
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
                if isinstance(cell.value, float): cell.number_format = '0.00'
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = 25
    for row in params.iter_rows(min_row=2):
        row[9].number_format = '0.0E+00'; row[10].number_format = '0.0E+00'
    notes.column_dimensions['B'].width = 120
    for row in notes.iter_rows(min_row=2):
        notes.row_dimensions[row[0].row].height = 42
        row[1].alignment = Alignment(horizontal='left', wrap_text=True)
    path = require_report_output(report / 'DMLDS_五组局部调参与结果.xlsx')
    tmp = path.with_name('.batch2.tmp.xlsx'); wb.save(tmp); tmp.replace(path)
    if raw:
        with require_report_output(report / 'subject_seed_results.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(raw[0])); writer.writeheader(); writer.writerows(raw)
    write_json(require_report_output(report / 'summary.json'), dict(search_total=846, search_completed=search_done,
        reused_search_completed=reused, new_search_total=705, new_search_completed=search_done-reused,
        final_total=141 if final else None, final_completed=final_done, selection_locked=bool(final),
        epochs=100, seeds=cfg['seeds'], workbook=str(path)))


if __name__ == '__main__':
    main()
