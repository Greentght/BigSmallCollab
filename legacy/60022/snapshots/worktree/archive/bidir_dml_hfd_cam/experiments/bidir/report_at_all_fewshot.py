"""Matched AT vs DML-DS reports; partial subject/seed cohorts remain blank."""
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
from sklearn.metrics import balanced_accuracy_score
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from experiments.bidir.at_all_protocol import complete, result_path, roots, settings, sha, write_json

NAMES = {'cbramod':'CBraMod', 'mirepnet':'MIRepNet', 'neurogpt':'NeuroGPT',
         'ifnet':'IFNet', 'eegnet':'EEGNet', 'adfcnn':'ADFCNN'}


def scores(path, architecture, role):
    with np.load(Path(path).parent / 'predictions.npz', allow_pickle=False) as p:
        prediction = p[architecture] if architecture in p.files else p[role]
        return {'accuracy': float(np.mean(prediction == p['y']) * 100),
                'balanced_accuracy': float(balanced_accuracy_score(p['y'], prediction) * 100),
                'uids': p['uids'].tolist(), 'truth': p['y'].tolist()}


def main():
    cfg = settings(); _, report = roots(cfg); manifest = json.loads((report / 'manifest.json').read_text())
    groups = defaultdict(list); rows = []; completed = 0
    for job in manifest['jobs']:
        if sha(job['baseline']) != job['baseline_sha256']: raise ValueError('Baseline changed')
        if sha(job['ce_small']) != job['ce_small_sha256'] or sha(job['ce_big']) != job['ce_big_sha256']:
            raise ValueError('CE reference changed')
        done = complete(job); completed += int(done)
        big, small = job['pair'].split('_')
        for role, model in (('big', big), ('small', small)):
            base = scores(job['baseline'], model, role)
            ce = scores(job['ce_big' if role == 'big' else 'ce_small'], model, role)
            at = scores(result_path(job), model, role) if done else None
            if ce['uids'] != base['uids'] or ce['truth'] != base['truth']:
                raise ValueError('CE comparison trial order differs')
            if at and (at['uids'] != base['uids'] or at['truth'] != base['truth']):
                raise ValueError('AT comparison trial order differs')
            record = {'student': NAMES[model], 'method':'DML-DS+AT', 'pair':job['pair'], 'teacher':NAMES[big],
                      'role':role, 'dataset':job['dataset'], 'subject':job['subject'], 'seed':job['seed'],
                      'epochs':100, 'AT_accuracy':at['accuracy'] if at else None,
                      'DMLDS_accuracy':base['accuracy'], 'CE_accuracy':ce['accuracy'],
                      'AT_BA':at['balanced_accuracy'] if at else None, 'DMLDS_BA':base['balanced_accuracy'],
                      'CE_BA':ce['balanced_accuracy'], 'origin':'reused_observed_AT' if job.get('reuse_result') else 'new_expansion',
                      'input_profile':job['input_profile'], 'source':str(result_path(job)) if done else ''}
            rows.append(record); groups[job['pair'], job['dataset'], role].append(record)
    wb = Workbook(); overview = wb.active; overview.title = '进度与说明'
    overview.append(['项目','说明'])
    for line in [('完成',f"{completed}/{manifest['total_units']}，其中复用{manifest['reuse_units']}项，计划新增{manifest['new_units']}项"),
                 ('协议','30%校准/70%测试，100 epoch，种子666/667/668，AT权重1，5轮预热+5轮升权；仅一个AT条件，没有参数搜索。'),
                 ('范围','CBraMod/MIRepNet/NeuroGPT × IFNet/EEGNet/ADFCNN；004/001/001-4/15001/AlexMI。'),
                 ('输入','全部使用验证宽带源。MIRepNet使用8–30Hz修正版及其校准EA；各配对使用匹配100轮DML-DS和CE。'),
                 ('选择','只报告预先固定的第100轮；测试不选层、不选权重。smoke仅在校准数据检查，不进入此表。'),
                 ('汇总','每个种子等权平均所有被试，然后等权平均3种子；任何缺失被试/种子使AT成绩留空。'),
                 ('区间','被试内先平均3种子差值，再跨被试计算双侧95% t区间；未做多重比较校正。'),
                 ('复用','CBraMod–EEGNet的004/001共54项为已观察AT结果，不能称为新增独立验证。'),
                 ('颜色','绝对值：橙教师CE、蓝学生CE、黄超过学生CE、绿超过教师CE、红超过二者。增益：绿正、红负。')]:
        overview.append(line)
    deltas = wb.create_sheet('AT增益与95CI')
    deltas.append(['student','method','teacher','dataset','role','n完成','n应有','DMLDS BA','AT BA','差值百分点','95%CI下限','95%CI上限'])
    statistics = []
    def aggregate(pair, dataset, role, metric):
        data = groups[pair, dataset, role]
        required = {(s,z) for s in range(cfg['datasets'][dataset]) for z in cfg['seeds']}
        if len(data) != len(required) or {(r['subject'],r['seed']) for r in data} != required: raise ValueError('Missing or duplicate baseline folds')
        at_field, base_field, ce_field = ('AT_BA','DMLDS_BA','CE_BA') if metric == 'BA' else ('AT_accuracy','DMLDS_accuracy','CE_accuracy')
        base = float(np.mean([r[base_field] for r in data])); ce = float(np.mean([r[ce_field] for r in data]))
        if any(r[at_field] is None for r in data): return base, ce, None, None, None, None
        delta = [np.mean([r[at_field]-r[base_field] for r in data if r['subject']==s]) for s in range(cfg['datasets'][dataset])]
        mean = float(np.mean(delta)); half = float(t.ppf(.975,len(delta)-1)*np.std(delta,ddof=1)/np.sqrt(len(delta)))
        return base, ce, float(np.mean([r[at_field] for r in data])), mean, mean-half, mean+half
    datasets = list(cfg['datasets']); labels = ['004','001','001-4','15001','AlexMI']
    for big in cfg['teachers']:
        for small in cfg['students']:
            pair = big+'_'+small
            for metric in ('BA','Acc'):
                ws = wb.create_sheet(f'{NAMES[big]}_{NAMES[small]}_{metric}')
                ws.append(['student','method',*labels])
                teacher_ce = [aggregate(pair,ds,'big',metric)[1] for ds in datasets]
                student_ce = [aggregate(pair,ds,'small',metric)[1] for ds in datasets]
                ws.append([NAMES[big],'none',*teacher_ce]); ws.append([NAMES[small],'none',*student_ce])
                ws.append([NAMES[small],'DML-DS',*[aggregate(pair,ds,'small',metric)[0] for ds in datasets]])
                ws.append([NAMES[small],'DML-DS+AT',*[aggregate(pair,ds,'small',metric)[2] for ds in datasets]])
                for index,color in ((2,'FAC090'),(3,'93CDDD')):
                    for cell in ws[index]:cell.fill=PatternFill('solid',fgColor=color)
                for index,row in enumerate(ws.iter_rows(min_row=4,max_row=5),4):
                    for k,cell in enumerate(row[2:]):
                        if cell.value is None:continue
                        a,b=cell.value>teacher_ce[k],cell.value>student_ce[k]
                        color='FFC7CE' if a and b else 'C6EFCE' if a else 'FFF2CC' if b else None
                        if color:cell.fill=PatternFill('solid',fgColor=color)
                ws.append([]);ws.append([('Balanced Accuracy (%)' if metric=='BA' else 'Accuracy (%)')+'；空白=AT未完成完整被试与种子；所有均值100轮。'])
                ws.merge_cells(start_row=ws.max_row,start_column=1,end_row=ws.max_row,end_column=7)
                ws.append(['黄>学生CE；绿>教师CE；红>二者；橙=教师CE；蓝=学生CE。'])
                ws.merge_cells(start_row=ws.max_row,start_column=1,end_row=ws.max_row,end_column=7)
            for ds in datasets:
                for role,model in (('small',small),('big',big)):
                    base,ce,at,mean,low,high=aggregate(pair,ds,role,'BA'); data=groups[pair,ds,role]
                    n=sum(r['AT_BA'] is not None for r in data)
                    value={'pair':pair,'dataset':ds,'model':model,'role':role,'completed':n,'expected':len(data),
                           'DMLDS_BA':base,'CE_BA':ce,'AT_BA':at,'delta_pp':mean,'ci95_low':low,'ci95_high':high}
                    statistics.append(value)
                    deltas.append([NAMES[model],'DML-DS+AT − DML-DS',NAMES[big],labels[datasets.index(ds)],role,n,len(data),base,at,mean,low,high])
                    cell=deltas.cell(deltas.max_row,10)
                    if mean is not None and abs(mean)>1e-10:cell.fill=PatternFill('solid',fgColor='C6EFCE' if mean>0 else 'FFC7CE')
                    cell.number_format='+0.00;-0.00;0.00'
    raw=wb.create_sheet('被试种子详情');raw.append(list(rows[0]))
    for row in rows:raw.append(list(row.values()))
    for ws in wb:
        ws.sheet_view.showGridLines=False;ws.freeze_panes='C2'
        for c in ws[1]:c.fill=PatternFill('solid',fgColor='1F4E78');c.font=Font(bold=True,color='FFFFFF')
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True)
                if isinstance(c.value,float) and c.number_format=='General':c.number_format='0.00'
        for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=24 if col[0].column<3 else 18
    overview.column_dimensions['B'].width=110
    for row in overview.iter_rows(min_row=2):
        overview.row_dimensions[row[0].row].height=34;row[1].alignment=Alignment(horizontal='left',wrap_text=True)
    path=report/'AT全配对_100epoch_结果与增益.xlsx';tmp=report/f'.report.{os.getpid()}.xlsx';wb.save(tmp);tmp.replace(path)
    write_json(report/'summary.json',{'total_units':len(manifest['jobs']),'completed':completed,'reused':manifest['reuse_units'],
        'new_completed':completed-manifest['reuse_units'],'new_expected':manifest['new_units'],'epochs':100,'statistics':statistics,'workbook':str(path)})
    tmp=report/f'.folds.{os.getpid()}.csv'
    with tmp.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    tmp.replace(report/'AT全配对_逐被试种子.csv')
    print('AT report exported:',completed,'/',len(manifest['jobs']),flush=True)


if __name__=='__main__':main()
