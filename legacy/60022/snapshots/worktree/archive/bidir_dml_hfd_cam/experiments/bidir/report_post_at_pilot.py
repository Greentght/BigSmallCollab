"""Traceable five-setting pilot workbook; incomplete three-seed cells stay blank."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import t as student_t,ttest_1samp
from sklearn.metrics import balanced_accuracy_score
from openpyxl import Workbook
from openpyxl.styles import Alignment,Font,PatternFill
from openpyxl.utils import get_column_letter

from experiments.bidir import post_at_pilot_protocol as p
from experiments.storage import require_report_output

LABELS={'none':'none','dml_ds':'DML-DS','dml_ds_at':'DML-DS+AT','pcgrad':'DML-DS+AT+PCGrad',
        'bd_kd':'DS+BD-KD+AT','cam_ce':'DML-DS+CAM-CE','cat_kd':'DML-DS+CAM-CE+CAT-KD'}
METHODS=tuple(LABELS)


def model_metric(doc,name,role,metric):
    if 'models' in doc:return float(doc['models'][name][metric])
    if role in doc and metric in doc[role]:return float(doc[role][metric])
    raise ValueError('Unrecognized reference score layout')


def prediction_metrics(reference,name,role):
    path=Path(reference['evaluation']).with_name('predictions.npz')
    if p.sha(path)!=reference['predictions_sha256']:raise ValueError('Retained predictions changed')
    with np.load(path,allow_pickle=False) as data:
        predicted=data[name] if name in data.files else data[role]
        return dict(accuracy=float(np.mean(predicted==data['y'])*100),
                    balanced_accuracy=float(balanced_accuracy_score(data['y'],predicted)*100))


def rows(c,frozen,root,jobs):
    result=[]
    for case in c['cases']:
        pair,dataset=case['pair'],case['dataset'];key=pair+':'+dataset
        for subject in range(case['subjects']):
            for seed in c['seeds']:
                reference=frozen['references'][f'{key}:{subject}:{seed}']
                for side,(name,role) in enumerate(zip(pair.split('_'),('big','small'))):
                    ce=reference['ce'][role]
                    for metric in ('accuracy','balanced_accuracy'):
                        result.append(dict(pair=pair,dataset=dataset,subject=subject,seed=seed,model=p.NAMES[name],
                            role=role,method='none',metric=metric,value=ce[metric],source=ce['evaluation'],source_sha256=ce['evaluation_sha256']))
                    for method,ref in reference['retained'].items():
                        path=Path(ref['evaluation'])
                        if p.sha(path)!=ref['evaluation_sha256']:raise ValueError('Frozen baseline changed')
                        values=prediction_metrics(ref,name,role)
                        for metric in ('accuracy','balanced_accuracy'):
                            result.append(dict(pair=pair,dataset=dataset,subject=subject,seed=seed,model=p.NAMES[name],
                                role=role,method=method,metric=metric,value=values[metric],
                                source=str(path),source_sha256=ref['evaluation_sha256']))
    for spec in jobs:
        if not p.complete(root,spec):continue
        path=p.folder(root,spec)/'evaluation.json';doc=json.loads(path.read_text())
        for name,role in zip(spec['pair'].split('_'),('big','small')):
            for metric in ('accuracy','balanced_accuracy'):
                result.append(dict(pair=spec['pair'],dataset=spec['dataset'],subject=spec['subject'],seed=spec['seed'],
                    model=p.NAMES[name],role=role,method=spec['condition'],metric=metric,
                    value=model_metric(doc,name,role,metric),source=str(path),source_sha256=p.sha(path)))
    return result


def aggregate(c,records):
    grouped=defaultdict(list)
    for r in records:grouped[r['pair'],r['dataset'],r['role'],r['method'],r['metric']].append(r)
    result={}
    for case in c['cases']:
        for role in ('big','small'):
            for method in METHODS:
                for metric in ('accuracy','balanced_accuracy'):
                    key=case['pair'],case['dataset'],role,method,metric;group=grouped[key]
                    expected={(s,z) for s in range(case['subjects']) for z in c['seeds']}
                    actual=[(r['subject'],r['seed']) for r in group]
                    if len(actual)!=len(set(actual)):raise ValueError('Duplicate result units')
                    if set(actual)==expected:
                        result[key]=mean(mean(r['value'] for r in group if r['seed']==z) for z in c['seeds'])
    return result


def paired(c,records):
    lookup={(r['pair'],r['dataset'],r['role'],r['method'],r['metric'],r['subject'],r['seed']):r['value'] for r in records}
    result=[]
    for case in c['cases']:
        for role in ('big','small'):
            for method in p.CONDITIONS:
                for reference in ('none','dml_ds','dml_ds_at')+ (('cam_ce',) if method=='cat_kd' else ()):
                    for metric in ('accuracy','balanced_accuracy'):
                        differences=[]
                        for subject in range(case['subjects']):
                            values=[]
                            for seed in c['seeds']:
                                a=(case['pair'],case['dataset'],role,method,metric,subject,seed)
                                b=(case['pair'],case['dataset'],role,reference,metric,subject,seed)
                                if a in lookup and b in lookup:values.append(lookup[a]-lookup[b])
                            if len(values)==3:differences.append(mean(values))
                        if len(differences)!=case['subjects']:continue
                        d=np.asarray(differences);se=float(d.std(ddof=1)/np.sqrt(len(d)))
                        half=float(student_t.ppf(.975,len(d)-1)*se)
                        result.append(dict(pair=case['pair'],dataset=case['dataset'],role=role,method=method,
                            reference=reference,metric=metric,subjects=len(d),mean_delta_pp=float(d.mean()),
                            ci95_low_pp=float(d.mean()-half),ci95_high_pp=float(d.mean()+half),
                            positive_subjects=int((d>0).sum()),negative_subjects=int((d<0).sum()),
                            p_uncorrected=float(ttest_1samp(d,0).pvalue) if se else (1. if not d.mean() else 0.)))
    primary=[r for r in result if r['role']=='small' and r['metric']=='accuracy' and
             ((r['method'] in ('pcgrad','bd_kd') and r['reference']=='dml_ds_at') or
              (r['method']=='cat_kd' and r['reference']=='cam_ce'))]
    for row in result:row['p_holm_15_primary']=None
    if len(primary)==15:
        previous=0.
        for i,row in enumerate(sorted(primary,key=lambda r:r['p_uncorrected'])):
            previous=max(previous,min(1.,(15-i)*row['p_uncorrected']))
            row['p_holm_15_primary']=previous
    return result


def style(sheet):
    sheet.sheet_view.showGridLines=False;sheet.freeze_panes='C2'
    for cell in sheet[1]:
        cell.fill=PatternFill('solid',fgColor='1F4E78');cell.font=Font(color='FFFFFF',bold=True)
        cell.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True)
    for row in sheet.iter_rows(min_row=2):
        for cell in row:cell.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True)
    for i in range(1,sheet.max_column+1):sheet.column_dimensions[get_column_letter(i)].width=22 if i>2 else 26
    sheet.row_dimensions[1].height=50


def workbook(c,frozen,records,scores,differences,path):
    book=Workbook();book.remove(book.active)
    for metric,label in [('accuracy','Accuracy'),('balanced_accuracy','BA')]:
        for role,title in [('small','小模型'),('big','大模型')]:
            sheet=book.create_sheet(title+'_'+label)
            sheet.append(['student' if role=='small' else 'model','method']+
                [' → '.join(p.NAMES[x] for x in case['pair'].split('_'))+' / '+case['dataset'] for case in c['cases']])
            for name in ('CBraMod','MIRepNet','NeuroGPT'):
                values=[scores.get((case['pair'],case['dataset'],'big','none',metric)) if p.NAMES[case['pair'].split('_')[0]]==name else None for case in c['cases']]
                sheet.append([name,'none']+values)
                for cell in sheet[sheet.max_row]:cell.fill=PatternFill('solid',fgColor='FAC090')
            names=('IFNet','EEGNet') if role=='small' else ('CBraMod','MIRepNet','NeuroGPT')
            for name in names:
                for method in METHODS:
                    if role=='big' and method=='none':continue
                    values=[]
                    for case in c['cases']:
                        current=p.NAMES[case['pair'].split('_')[1 if role=='small' else 0]]
                        key=case['pair'],case['dataset'],role,method,metric
                        values.append(scores.get(key) if current==name else None)
                    sheet.append([name,LABELS[method]]+values)
                    for i,case in enumerate(c['cases'],3):
                        cell=sheet.cell(sheet.max_row,i);cell.number_format='0.00'
                        if method=='none':cell.fill=PatternFill('solid',fgColor='93CDDD');continue
                        if cell.value is None:continue
                        teacher=scores.get((case['pair'],case['dataset'],'big','none',metric))
                        own=scores.get((case['pair'],case['dataset'],role,'none',metric))
                        if teacher is None or own is None:continue
                        big,small=cell.value>teacher,cell.value>own
                        color='FFC7CE' if big and small else 'C6EFCE' if big else 'FFF2CC' if small else None
                        if color:cell.fill=PatternFill('solid',fgColor=color)
            sheet.append([])
            for text,color in [('大于二者：红色','FFC7CE'),('大于大模型：绿色','C6EFCE'),('大于自身 CE：黄色','FFF2CC')]:
                sheet.append([text]);sheet.cell(sheet.max_row,1).fill=PatternFill('solid',fgColor=color)
            note_rows=[]
            for note in [f'{label} (%)；先每种子内按被试等权平均，再平均 666、667、668。未完成全部被试/种子则留空。',
                         '三种新方法各 132 次；CAM-CE 对照 132 次；全部 100 epoch、30% 校准/70% 测试、固定末轮。',
                         'PCGrad、BD-KD 保留 AT。CAT-KD 与 CAM-CE 对照均不加 AT；CAT 增益以二者差值为准。',
                         'CAT-KD 为 EEG 在线双向适配：训练期辅助 CAM 头；原分类头用于独立推理。',
                         '初始 CE 固定保留；本轮基础配方已冻结，不随其他队列发布新配方而重标。']:
                sheet.append([note]);sheet.merge_cells(start_row=sheet.max_row,start_column=1,end_row=sheet.max_row,end_column=7)
                note_rows.append(sheet.max_row)
            style(sheet)
            for number in note_rows:
                sheet.cell(number,1).alignment=Alignment(horizontal='left',wrap_text=True)
                sheet.row_dimensions[number].height=32
            for row in sheet.iter_rows(min_row=2,max_row=4,min_col=3):
                for cell in row:cell.number_format='0.00'
    plan=book.create_sheet('最终实验方案')
    plan.append(['项目','设定'])
    plan.append(['规模','5 组 × 4 条件 × 全被试 × 3 种子 = 528 次双模型训练；100 epoch'])
    plan.append(['配对统计','三个种子先在被试内平均；被试配对差的 t 区间。15 项预设小模型 Accuracy 主比较完整后统一 Holm 校正；差值颜色不代表显著性。'])
    for case in c['cases']:plan.append([case['pair'],case['dataset']+'；'+str(case['subjects'])+' 人；'+case['purpose']])
    for name in ('pcgrad','bd_kd','cat_kd'):plan.append([name,json.dumps(c[name],ensure_ascii=False)])
    for key,recipe in frozen['recipes'].items():plan.append([key,json.dumps(recipe,ensure_ascii=False)])
    style(plan);plan.column_dimensions['B'].width=110
    for row in plan.iter_rows(min_row=2):plan.row_dimensions[row[0].row].height=70
    if differences:
        sheet=book.create_sheet('被试配对差值与区间');keys=list(differences[0]);sheet.append(keys)
        for row in differences:sheet.append([row[k] for k in keys])
        style(sheet)
        column=keys.index('mean_delta_pp')+1
        for row in sheet.iter_rows(min_row=2,min_col=column,max_col=column):
            cell=row[0];cell.number_format='+0.00;-0.00;0.00'
            if cell.value:cell.fill=PatternFill('solid',fgColor='C6EFCE' if cell.value>0 else 'FFC7CE')
    sheet=book.create_sheet('逐被试种子与来源')
    if records:
        keys=list(records[0]);sheet.append(keys)
        for row in records:sheet.append([row[k] for k in keys])
        style(sheet);sheet.column_dimensions['K'].width=90
    temp=path.with_name(path.stem+'.tmp.xlsx');book.save(temp);temp.replace(path)


def main():
    c=p.settings();root,report=p.roots(c);frozen=json.loads((root/'frozen.json').read_text())
    jobs=json.loads((root/'manifest.json').read_text())['jobs']
    records=rows(c,frozen,root,jobs);scores=aggregate(c,records);differences=paired(c,records)
    summary=dict(total=528,completed=sum(p.complete(root,s) for s in jobs),epochs=100,seeds=c['seeds'],
                 base_parameter_yaml_sha256=frozen['source_parameter_yaml_sha256'],
                 scores=[dict(pair=k[0],dataset=k[1],role=k[2],method=k[3],metric=k[4],value=v) for k,v in scores.items()],
                 paired=differences)
    p.write_json(require_report_output(report/'summary.json'),summary)
    for filename,items in [('逐被试种子结果与来源.csv',records),('配对差值.csv',differences)]:
        if not items:continue
        path=require_report_output(report/filename);tmp=path.with_name(path.name+'.tmp')
        with tmp.open('w',newline='',encoding='utf-8-sig') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(items[0]));writer.writeheader();writer.writerows(items)
        tmp.replace(path)
    workbook(c,frozen,records,scores,differences,require_report_output(report/'AT后续五组实验_方案与结果.xlsx'))

if __name__=='__main__':main()
