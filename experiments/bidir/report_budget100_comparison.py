"""Readable, matched comparisons of the completed 100-epoch few-shot replay."""
from __future__ import annotations

import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from experiments.bidir.budget100 import REPORT, epoch_count, sha, write_json
from experiments.storage import require_report_output

DATASETS = ('BNCI2014004', 'BNCI2014001', 'BNCI2014001-4', 'BNCI2015001', 'AlexMI')
LABELS = ('004', '001', '001-4', '15001', 'AlexMI')
SUBJECTS = dict(zip(DATASETS, (9, 9, 9, 12, 8)))
SEEDS = (666, 667, 668)
TEACHERS = ('cbramod', 'mirepnet', 'neurogpt')
STUDENTS = ('ifnet', 'eegnet', 'adfcnn')
NAMES = dict(zip(TEACHERS + STUDENTS, ('CBraMod', 'MIRepNet', 'NeuroGPT', 'IFNet', 'EEGNet', 'ADFCNN')))
BASE = 'dml_ds_fewshot_pairs_v1'
HFD = 'dml_ds_cross_hfd_fewshot_all_v1'
PILOT = 'dml_ds_cross_hfd_fewshot_004_v1'
POSITION = 'hfd_position_fewshot_v1'
CORRECTED = 'dml_ds_mirepnet_fewshot_8_30_v1'
CORRECTED_DS = 'ds_only_mirepnet_fewshot_8_30_v1'
FEATURES = 'dml_ds_cross_domain_features_fewshot_v1'
TERMINAL = 'dml_ds_terminal_hfd_fewshot_v1'
EXTRAS = (
    ('DS-only', POSITION, 'ds'),
    ('DML-DS+SemCKD (0.1)', FEATURES, 'semckd'),
    ('DML-DS+uniform (0.1)', FEATURES, 'semckd_uniform'),
    ('DML-DS+SemCKD (50)', 'dml_ds_semckd_weight50_fewshot_v1', 'semckd'),
    ('DML-DS+uniform (50)', 'dml_ds_semckd_weight50_fewshot_v1', 'semckd_uniform'),
    ('DML-DS+SemCKD (400)', 'dml_ds_semckd_weight400_fewshot_v1', 'semckd'),
    ('DML-DS+uniform (400)', 'dml_ds_semckd_weight400_fewshot_v1', 'semckd_uniform'),
    ('DML-DS+AT (1)', FEATURES, 'at'),
    ('DML-DS+terminal HFD (0.1)', TERMINAL, 'terminal_hfd_w01'),
    ('DML-DS+terminal HFD (1)', TERMINAL, 'terminal_hfd_w1'),
)


def reference(family, pair, model, method, dataset):
    return family, pair, model, method, dataset


def baseline(pair, model, dataset, method='dml_ds'):
    family = ('dcm_fewshot_0014_v1' if dataset == 'BNCI2014001-4' else 'dcm_fewshot_all_v1') if pair == 'neurogpt_eegnet' else BASE
    return reference(family, pair, model, method, dataset)


def shallow(pair, model, dataset):
    family = PILOT if pair == 'cbramod_eegnet' and dataset == 'BNCI2014004' else HFD
    return reference(family, pair, model, 'dml_ds_cross_hfd', dataset)


def validate_preprocessing(first, second, model):
    if ('normalization' in first and 'normalization' in second and
            first['normalization'] != second['normalization']):
        raise ValueError('Unmatched preprocessing at normalization')
    if ('mirepnet_ea_sha256' in first and 'mirepnet_ea_sha256' in second and
            first['mirepnet_ea_sha256'] != second['mirepnet_ea_sha256']):
        # A standalone small-model CE run has no MIRepNet or teacher EA.
        # Its own raw-input preprocessing still matches the paired small model.
        standalone_small = model != 'mirepnet' and any(
            d.get('kind') == 'student' and d.get('student') == model and
            d.get('mirepnet_ea_sha256') is None for d in (first, second))
        if not standalone_small:
            raise ValueError('Unmatched preprocessing at mirepnet_ea_sha256')


class Results:
    def __init__(self):
        summary = json.loads((REPORT / 'summary.json').read_text())
        if summary['completed_new_units'] != summary['expected_new_units'] or not summary['all_records_100epoch']:
            raise ValueError('This report requires the complete verified 100-epoch replay')
        with (REPORT / '100epoch_subject_seed_results.csv').open(encoding='utf-8-sig') as stream:
            self.raw = list(csv.DictReader(stream))
        self.groups = defaultdict(dict)
        self.identities = {}
        self.effects = []
        for row in self.raw:
            if int(row['epochs']) != 100: raise ValueError('Mixed training budget')
            key = tuple(row[k] for k in ('family', 'pair', 'model', 'method', 'dataset'))
            fold = int(row['subject']), int(row['seed'])
            if fold in self.groups[key]: raise ValueError('Duplicate subject/seed result')
            self.groups[key][fold] = row

    def cohort(self, ref):
        rows = self.groups[ref]
        required = {(s, z) for s in range(SUBJECTS[ref[-1]]) for z in SEEDS}
        if set(rows) != required: raise ValueError(f'Incomplete cohort: {ref}')
        return [rows[s, z] for s in range(SUBJECTS[ref[-1]]) for z in SEEDS]

    def identity(self, row):
        path = row['source']
        if path not in self.identities:
            if sha(path) != row['source_sha256']: raise ValueError('Source result changed')
            doc = json.loads(Path(path).read_text())
            if epoch_count(doc) != 100: raise ValueError('Source result is not 100 epochs')
            self.identities[path] = doc['identity']
        return self.identities[path]

    def values(self, ref, metric='balanced_accuracy'):
        return np.asarray([float(row[metric]) for row in self.cohort(ref)]).reshape(-1, 3)

    def mean(self, ref, metric='balanced_accuracy'):
        return float(self.values(ref, metric).mean(axis=0).mean())

    def effect(self, method, control, label, metric='balanced_accuracy'):
        a, b = self.cohort(method), self.cohort(control)
        if len(a) != len(b): raise ValueError('Unmatched paired subjects')
        for x, y in zip(a, b):
            ix, iy = self.identity(x), self.identity(y)
            for key in ('source_manifest_sha256', 'train_uid_sha256', 'test_uid_sha256'):
                if ix.get(key) != iy.get(key) or key not in ix:
                    raise ValueError(f'Unmatched comparison at {key}: {method} / {control}')
            validate_preprocessing(ix, iy, method[2])
        delta = (self.values(method, metric) - self.values(control, metric)).mean(axis=1)
        mean = float(delta.mean())
        half = float(t.ppf(.975, len(delta) - 1) * delta.std(ddof=1) / np.sqrt(len(delta)))
        result = {'teacher': NAMES[method[1].split('_')[0]], 'pair': method[1], 'model': NAMES[method[2]],
                  'method': label, 'dataset': method[-1], 'metric': metric, 'epochs': 100,
                  'method_score': self.mean(method, metric), 'control_score': self.mean(control, metric),
                  'delta_pp': mean, 'ci95_low': mean - half, 'ci95_high': mean + half,
                  'subjects': len(delta), 'seeds': '666,667,668',
                  'method_family': method[0], 'control_family': control[0],
                  'control_method': control[3]}
        self.effects.append(result)
        return result


def extra_refs(pair, model, dataset):
    if pair != 'cbramod_eegnet' or dataset not in DATASETS[:2]: return {}
    return {label: reference(family, pair, model, method, dataset) for label, family, method in EXTRAS}


def delta_fill(cell):
    if cell.value is None: return
    value = float(cell.value)
    if abs(value) <= 1e-10: cell.value = 0.
    if value > 1e-10: cell.fill = PatternFill('solid', fgColor='C6EFCE')
    elif value < -1e-10: cell.fill = PatternFill('solid', fgColor='FFC7CE')
    cell.number_format = '+0.00;-0.00;0.00'


def note(ws, value):
    ws.append([value]); ws.merge_cells(start_row=ws.max_row, start_column=1,
                                     end_row=ws.max_row, end_column=ws.max_column)
    ws.cell(ws.max_row, 1).alignment = Alignment(horizontal='left', wrap_text=True)
    ws.row_dimensions[ws.max_row].height = 32


def score_sheet(wb, results, pair, metric):
    big, small = pair.split('_')
    suffix = 'BA' if metric == 'balanced_accuracy' else 'Acc'
    title = f'{NAMES[big]}_{NAMES[small]}_{suffix}'
    if big == 'mirepnet': title = f'MI宽带_{NAMES[small]}_{suffix}'
    ws = wb.create_sheet(title)
    ws.append(['student', 'method', *LABELS])
    teacher = [results.mean(baseline(pair, big, ds, 'none'), metric) for ds in DATASETS]
    student = [results.mean(baseline(pair, small, ds, 'none'), metric) for ds in DATASETS]
    ws.append([NAMES[big], 'none', *teacher]); ws.append([NAMES[small], 'none', *student])
    labels = ['DML-DS', 'DML-DS+HFD']
    if pair == 'cbramod_eegnet': labels = ['DS-only', *labels, *[x[0] for x in EXTRAS if x[0] != 'DS-only']]
    for label in labels:
        values = []
        for ds in DATASETS:
            ref = baseline(pair, small, ds) if label == 'DML-DS' else shallow(pair, small, ds) if label == 'DML-DS+HFD' else extra_refs(pair, small, ds).get(label)
            values.append(results.mean(ref, metric) if ref else None)
        ws.append([NAMES[small], label, *values])
    for row, color in ((2, 'FAC090'), (3, '93CDDD')):
        for cell in ws[row]: cell.fill = PatternFill('solid', fgColor=color)
    for row in ws.iter_rows(min_row=4):
        for index, cell in enumerate(row[2:]):
            if cell.value is None: continue
            a, b = cell.value > teacher[index], cell.value > student[index]
            color = 'FFC7CE' if a and b else 'C6EFCE' if a else 'FFF2CC' if b else None
            if color: cell.fill = PatternFill('solid', fgColor=color)
    ws.append([])
    for color, text in (('FFF2CC', '黄：大于匹配小模型none；未大于教师none'),
                        ('C6EFCE', '绿：大于教师none；未大于匹配小模型none'),
                        ('FFC7CE', '红：大于二者')):
        note(ws, text); ws.cell(ws.max_row, 1).fill = PatternFill('solid', fgColor=color)
    note(ws, ('Balanced Accuracy (%)' if suffix == 'BA' else 'Accuracy (%)') + '；100 epoch；被试内30%校准/70%测试；先按每个种子等权平均被试，再等权平均种子666、667、668。')
    note(ws, '所有结果为各模型独立推理。空白表示此方法未在该数据集运行；不填零。teacher与none均匹配同一配对及协议。')
    if big == 'mirepnet': note(ws, '此页是历史MIRepNet宽带教师输入对照；8–30 Hz修正版见独立工作表，不混用基线。')


def main():
    r = Results(); wb = Workbook(); intro = wb.active; intro.title = '先看这里'
    intro.append(['项目', '结果/说明'])
    paired, all_hfd, all_dml, focus = [], [], [], []
    matrix = []
    for teacher in TEACHERS:
        for student in STUDENTS:
            pair = teacher + '_' + student; line = []
            for ds in DATASETS:
                a = r.effect(shallow(pair, student, ds), baseline(pair, student, ds), 'DML-DS+HFD − DML-DS')
                all_hfd.append(a); line.append(a['delta_pp'])
                all_dml.append(r.effect(baseline(pair, student, ds), baseline(pair, student, ds, 'none'), 'DML-DS − none'))
                for model in (teacher, student):
                    r.effect(shallow(pair, model, ds), baseline(pair, model, ds), 'DML-DS+HFD − DML-DS')
            matrix.append(line)
            for metric in ('balanced_accuracy', 'accuracy'): score_sheet(wb, r, pair, metric)
    ws = wb.create_sheet('HFD全配对_增益BA'); ws.append(['student', 'method', 'teacher', *LABELS])
    index = 0
    for teacher in TEACHERS:
        for student in STUDENTS:
            ws.append([NAMES[student], 'DML-DS+HFD − DML-DS', NAMES[teacher], *matrix[index]])
            for cell in ws[ws.max_row][3:]: delta_fill(cell)
            index += 1
    note(ws, '差值单位：百分点；绿=正增益，红=负增益。此表的颜色表示增减；各绝对成绩页颜色表示与教师/独立学生比较。')
    note(ws, 'MIRepNet为历史宽带输入分支；NeuroGPT使用原主实验协议；每个差值仅在自己的匹配配对内计算。')

    ws = wb.create_sheet('最新方案_大小模型增益BA'); ws.append(['student', 'method', '004', '001'])
    for model in ('eegnet', 'cbramod'):
        entries = [('none', None), ('DML-DS', None), ('DML-DS+HFD', None), *[(x[0], None) for x in EXTRAS]]
        for label, _ in entries:
            values = []
            for ds in DATASETS[:2]:
                ref = baseline('cbramod_eegnet', model, ds, 'none') if label == 'none' else baseline('cbramod_eegnet', model, ds) if label == 'DML-DS' else shallow('cbramod_eegnet', model, ds) if label == 'DML-DS+HFD' else extra_refs('cbramod_eegnet', model, ds)[label]
                value = r.effect(ref, baseline('cbramod_eegnet', model, ds), label)
                focus.append(value); values.append(value['delta_pp'])
            ws.append([NAMES[model], label, *values])
            for cell in ws[ws.max_row][2:]: delta_fill(cell)
    note(ws, '每项相对该模型自己的DML-DS，单位百分点；全部9被试×3种子；CI见配对差与95CI。颜色：绿正、红负。')

    for absolute in (True, False):
        ws = wb.create_sheet('位置_绝对BA' if absolute else '位置_增益BA')
        ws.append(['student', 'method', 'teacher', 'dataset', 'C0', 'C2', 'C3', 'C4', 'C5', 'C6'])
        for ds in DATASETS[:2]:
            for pair in ('cbramod_eegnet', 'mirepnet_adfcnn', 'neurogpt_ifnet'):
                teacher, student = pair.split('_')
                for model in (student, teacher):
                    control = reference(POSITION, pair, model, 'C0', ds) if teacher == 'neurogpt' else baseline(pair, model, ds)
                    values = [r.mean(control) if absolute else 0.]
                    for condition in ('C2', 'C3', 'C4', 'C5', 'C6'):
                        ref = shallow(pair, model, ds) if condition == 'C2' and teacher != 'neurogpt' else reference(POSITION, pair, model, condition, ds)
                        effect = r.effect(ref, control, condition)
                        if model == student and not absolute: paired.append(effect)
                        values.append(effect['method_score'] if absolute else effect['delta_pp'])
                    ws.append([NAMES[model], 'DML-DS / HFD位置消融', NAMES[teacher], LABELS[DATASETS.index(ds)], *values])
                    if not absolute:
                        for cell in ws[ws.max_row][4:]: delta_fill(cell)
        note(ws, 'C2浅/浅；C3浅/DS；C4 DS/浅；C5 DS/DS；C6四路径等权。C0是该位置实验自身匹配的DML-DS。')
        note(ws, 'IFNet的浅层与首个DS位置相同，因此C2=C3、C4=C5。NeuroGPT–IFNet位置实验采用校准集channel zscore；不与主实验的其他归一化口径拼接。')

    corrected, extra_kl = [], []
    for metric in ('balanced_accuracy', 'accuracy'):
        ws = wb.create_sheet('MIRepNet_8-30_' + ('BA' if metric == 'balanced_accuracy' else 'Acc'))
        ws.append(['student', 'method', *LABELS])
        teacher_ref = [reference(CORRECTED, 'mirepnet', 'mirepnet', 'teacher', ds) for ds in DATASETS]
        big_values = [r.mean(ref, metric) for ref in teacher_ref]
        ws.append(['MIRepNet', 'none', *big_values])
        for cell in ws[2]: cell.fill = PatternFill('solid', fgColor='FAC090')
        for student in STUDENTS:
            pair = 'mirepnet_' + student
            refs = [('none', CORRECTED, 'student'), ('DS-only', CORRECTED_DS, 'ds_only'), ('DML-DS', CORRECTED, 'dml_ds')]
            small_values = [r.mean(reference(CORRECTED, pair, student, 'student', ds), metric) for ds in DATASETS]
            for label, family, method in refs:
                values = [r.mean(reference(family, pair, student, method, ds), metric) for ds in DATASETS]
                ws.append([NAMES[student], label, *values])
                if label == 'none':
                    for cell in ws[ws.max_row]: cell.fill = PatternFill('solid', fgColor='93CDDD')
                else:
                    for i, cell in enumerate(ws[ws.max_row][2:]):
                        a, b = cell.value > big_values[i], cell.value > small_values[i]
                        color = 'FFC7CE' if a and b else 'C6EFCE' if a else 'FFF2CC' if b else None
                        if color: cell.fill = PatternFill('solid', fgColor=color)
            if metric == 'balanced_accuracy':
                for ds in DATASETS:
                    method = reference(CORRECTED, pair, student, 'dml_ds', ds)
                    corrected.append(r.effect(method, reference(CORRECTED, pair, student, 'student', ds), '8–30 Hz: DML-DS − none'))
                    extra_kl.append(r.effect(method, reference(CORRECTED_DS, pair, student, 'ds_only', ds), '8–30 Hz: DML-DS − DS-only'))
                    r.effect(reference(CORRECTED_DS, pair, student, 'ds_only', ds), reference(CORRECTED, pair, student, 'student', ds), '8–30 Hz: DS-only − none')
        note(ws, '独立的MIRepNet 8–30 Hz输入、校准集EA协议；小模型从相同初始化开始。该分支没有匹配的HFD实验。不得用历史宽带HFD数值作此页的增益。')
        note(ws, '橙=教师none；蓝=学生none；黄=超过学生；绿=超过教师；红=超过二者；严格大于才着色。')

    def describe(effects):
        delta = [x['delta_pp'] for x in effects]
        return {'settings': len(delta), 'positive': sum(x > 1e-10 for x in delta),
                'negative': sum(x < -1e-10 for x in delta), 'ties': sum(abs(x) <= 1e-10 for x in delta),
                'equal_setting_mean_delta_pp': float(np.mean(delta))}
    facts = {'all_hfd': describe(all_hfd), 'all_dml': describe(all_dml),
             'corrected_mirepnet_vs_ce': describe(corrected), 'corrected_mirepnet_vs_ds': describe(extra_kl),
             'focus': focus, 'position_small': paired}
    def description(value):
        return (f"{value['settings']}种设置：{value['positive']}升、{value['negative']}降、{value['ties']}持平；"
                f"设置等权平均差值 {value['equal_setting_mean_delta_pp']:+.2f} 个百分点。")
    intro_rows = [
        ('完成情况', '主实验5,451/5,451，全部100 epoch。额外调参搜索已停止，不混入本报告。'),
        ('评估', '被试内few-shot：30%校准/70%测试；种子666、667、668。各模型独立推理。'),
        ('指标', 'BA = Balanced Accuracy (%)；Acc = Accuracy (%)；差值是百分点。两种指标分别列页。none = 独立标签交叉熵CE。'),
        ('如何阅读', '先看CBraMod_EEGNet_BA及最新方案_大小模型增益BA，再看HFD全配对、位置和MIRepNet_8-30各页。'),
        ('浅层HFD全配对', description(facts['all_hfd'])),
        ('主实验DML-DS vs CE', description(facts['all_dml'])),
        ('8–30Hz DML-DS vs CE', description(facts['corrected_mirepnet_vs_ce'])),
        ('8–30Hz DML-DS vs DS-only', description(facts['corrected_mirepnet_vs_ds'])),
        ('配对区间', '每个被试先平均3种子差值，再按被试计算双侧95% t区间；未作多重比较校正，用于探索性描述。'),
        ('跨设置均值', '配对×数据集等权的描述性均值；001和001-4共享源数据，不将45种设置当45个独立统计样本。'),
        ('输入/归一化', 'MIRepNet历史宽带、修正8–30Hz、NeuroGPT位置实验的归一化分别报告；不混用对照。'),
        ('EA复核', '001-4/MIRepNet–EEGNet/被试8/667的两条旧20轮EA记录存在差异；新100轮按匹配校准EA验收，不作与这两条旧记录严格仅轮数变化比较。001/MIRepNet–ADFCNN/被试7/668的DS100及CE100已重跑。异常原记录和审核凭证保留。'),
        ('颜色', '绝对成绩页：橙教师、蓝学生CE、黄超过学生、绿超过教师、红超过二者。增益页：绿正、红负。'),
        ('四舍五入', '均值和差值按未舍入数据计算，显示2位小数；极小非零差值可能显示±0.00。'),
        ('来源', str(REPORT / '100epoch_subject_seed_results.csv') + '; SHA256=' + sha(REPORT / '100epoch_subject_seed_results.csv')),
    ]
    for row in intro_rows: intro.append(row)
    r.effects = list({tuple(effect.items()): effect for effect in r.effects}.values())
    ws = wb.create_sheet('配对差与95CI')
    fields = list(r.effects[0])
    headings = dict(zip(fields, ('大模型', '模型配对', '被评估模型', '比较方法', '数据集', '指标', '轮数',
                                '本组成绩(%)', '对照成绩(%)', '差值(百分点)', '95%CI下限', '95%CI上限',
                                '被试数', '种子', '方法记录家族', '对照记录家族', '对照条件')))
    ws.append([headings[k] for k in fields])
    for effect in r.effects: ws.append([effect[k] for k in fields])
    raw = wb.create_sheet('原始被试种子记录'); fields = list(r.raw[0]); raw.append(fields)
    for row in r.raw: raw.append([float(row[k]) if k in ('accuracy', 'balanced_accuracy') else int(row[k]) if k in ('subject', 'seed', 'epochs') else row[k] for k in fields])
    for ws in wb:
        ws.sheet_view.showGridLines = False; ws.freeze_panes = 'C2'
        for cell in ws[1]:
            cell.fill = PatternFill('solid', fgColor='1F4E78'); cell.font = Font(bold=True, color='FFFFFF')
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                if cell.alignment.horizontal != 'left': cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
                if isinstance(cell.value, float) and cell.number_format == 'General': cell.number_format = '0.00'
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = 23 if col[0].column == 1 else 36 if col[0].column == 2 else 17
        if ws is intro:
            ws.column_dimensions['B'].width = 115
            for row in ws.iter_rows(min_row=2):
                ws.row_dimensions[row[0].row].height = 46 if row[0].value != 'EA复核' else 80
                row[1].alignment = Alignment(horizontal='left', vertical='center', wrap_text=True)
        if ws.title in ('配对差与95CI', '原始被试种子记录'):
            ws.auto_filter.ref = ws.dimensions
        if ws.title == '原始被试种子记录':
            ws.column_dimensions['M'].width = 80
            ws.column_dimensions['N'].width = 68
    output = require_report_output(REPORT / '100epoch_核心结果_含配对增益与区间.xlsx')
    wb.save(output)
    write_json(REPORT / '100epoch_核心结论.json', facts)
    with require_report_output(REPORT / '100epoch_配对差与区间.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(r.effects[0])); writer.writeheader(); writer.writerows(r.effects)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    figure, axis = plt.subplots(figsize=(10, 6))
    array = np.asarray(matrix); limit = max(abs(array.min()), abs(array.max()), 1.)
    plot = axis.imshow(array, cmap='RdYlGn', norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), aspect='auto')
    axis.set_xticks(range(5), LABELS)
    axis.set_yticks(range(9), [NAMES[a] + ' - ' + NAMES[b] for a in TEACHERS for b in STUDENTS])
    axis.set_title('Shallow HFD added to DML-DS: student gain (100 epochs)')
    for (i, j), value in np.ndenumerate(array):
        label = '0.00' if abs(value) <= 1e-10 else f'{value:+.2f}'
        axis.text(j, i, label, ha='center', va='center', fontsize=11)
    figure.colorbar(plot, ax=axis, label='Delta Balanced Accuracy (percentage points)')
    figure.text(.01, .01, '3 seeds; complete subjects; matched within each pair/task. MIRepNet: historical broadband input.', fontsize=9)
    figure.tight_layout(rect=(0, .04, 1, 1))
    png = require_report_output(REPORT / '100epoch_HFD全配对_学生增益.png')
    figure.savefig(png, dpi=180); plt.close(figure)
    print(json.dumps({'workbook': str(output), 'figure': str(png), 'hfd': facts['all_hfd'],
                      'dml': facts['all_dml'], 'corrected_mirepnet': facts['corrected_mirepnet_vs_ce'],
                      'extra_kl': facts['corrected_mirepnet_vs_ds']}, ensure_ascii=False), flush=True)


if __name__ == '__main__': main()
