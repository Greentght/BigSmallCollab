"""Report actual paired AT and matched tuned DML-DS predictions; no YAML scores."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'

import csv
import json
from math import sqrt
from pathlib import Path
from statistics import mean,stdev

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment,Font,PatternFill
from scipy.stats import t

from experiments.bidir.tuned_at_protocol import (
    ROOT,settings,roots,sha,write_json,complete,result_path,check_baseline)
from experiments.storage import require_report_output

NAMES={'cbramod':'CBraMod','mirepnet':'MIRepNet','neurogpt':'NeuroGPT','ifnet':'IFNet','adfcnn':'ADFCNN'}
LABELS={'BNCI2014001':'001','BNCI2014004':'004','BNCI2015001':'15001','AlexMI':'AlexMI'}


def comparison_fill(score,teacher,student):
    if score is None or teacher is None or student is None:return None
    a,b=score>teacher,score>student
    return 'FFC7CE' if a and b else 'C6EFCE' if a else 'FFF2CC' if b else None


def aggregate(rows,subjects,seeds,metric):
    expected={(s,z) for s in range(subjects) for z in seeds}
    if len(rows)!=len(expected) or {(r['subject'],r['seed']) for r in rows}!=expected:return None
    return mean(mean(r[metric] for r in rows if r['seed']==z) for z in seeds)


def verify_metrics(path,document):
    if sha(path.with_name('predictions.npz'))!=document['predictions_sha256']:raise ValueError('Prediction hash differs')
    with np.load(path.with_name('predictions.npz'),allow_pickle=False) as values:
        y=values['y']
        if len(set(values['uids'].tolist()))!=len(y):raise ValueError('Duplicate prediction UID')
        for name,record in document['models'].items():
            pred=values[name]
            actual=dict(accuracy=float(np.mean(pred==y)*100),
                balanced_accuracy=float(mean(np.mean(pred[y==c]==c) for c in np.unique(y))*100))
            if any(abs(actual[k]-record[k])>1e-10 for k in actual):raise ValueError('Stored metric differs from actual predictions')


def paired(rows,subjects,seeds):
    if aggregate(rows,subjects,seeds,'difference_pp') is None:return None
    values=[mean(r['difference_pp'] for r in rows if r['subject']==s) for s in range(subjects)]
    avg=mean(values);se=stdev(values)/sqrt(len(values));half=float(t.ppf(.975,len(values)-1))*se
    p=float(2*t.sf(abs(avg/se),len(values)-1)) if se else (0.0 if avg else 1.0)
    return dict(mean_difference_pp=avg,CI95_unadjusted=[avg-half,avg+half],p_unadjusted=p,
                subject_mean_differences_pp=values)


def main():
    cfg=settings();root,report=roots(cfg);frozen=json.loads((root/'frozen.json').read_text())
    jobs=json.loads((report/'manifest.json').read_text())['jobs']
    historical=ROOT/'results/dml_ds_fewshot_100epoch_ce_compare_v1/DMLDS_100epoch_逐被试种子.csv'
    if sha(historical)!=frozen['historical_report_sha256']:raise ValueError('Historical CE reference changed')
    with historical.open(encoding='utf-8-sig') as stream:
        ce={(r['pair'],r['dataset'],r['role'],int(r['subject']),int(r['seed'])):r for r in csv.DictReader(stream)}
    rows=[];completed=0
    for spec in jobs:
        big,small=spec['pair'].split('_');path=Path(spec['baseline']['evaluation'])
        if sha(path)!=spec['baseline']['evaluation_sha256']:raise ValueError('Matched DML-DS result changed')
        baseline=json.loads(path.read_text());verify_metrics(path,baseline)
        documents=[('dml_ds',path,baseline)]
        if complete(root,spec):
            completed+=1;at_path=result_path(root,spec);doc=json.loads(at_path.read_text())
            check_baseline(doc['identity'],spec,False);verify_metrics(at_path,doc)
            documents.append(('dml_ds_at',at_path,doc))
        for method,source,doc in documents:
            for role,name in [('big',big),('small',small)]:
                reference=ce[spec['pair'],spec['dataset'],role,spec['subject'],spec['seed']]
                if sha(Path(reference['CE_source']))!=reference['CE_source_sha256']:raise ValueError('Historical CE source changed')
                metrics=doc['models'][name];i=doc['identity'];loss=i['directional_loss_parameters']
                rows.append(dict(student=NAMES[name],role=role,method=method,pair=spec['pair'],dataset=spec['dataset'],
                    subject=spec['subject'],seed=spec['seed'],epochs=100,
                    accuracy_percent=metrics['accuracy'],balanced_accuracy_percent=metrics['balanced_accuracy'],
                    CE_accuracy_percent=float(reference['CE_accuracy']),CE_balanced_accuracy_percent=float(reference['CE_BA']),
                    difference_pp=metrics['accuracy']-baseline['models'][name]['accuracy'],
                    teacher_lr=i['big_training']['lr'],teacher_weight_decay=i['big_training']['weight_decay'],
                    student_lr=i['small_training']['lr'],student_weight_decay=i['small_training']['weight_decay'],
                    batch_size=i['batch_size'],alpha_teacher=loss['big_DS'],alpha_student=loss['small_DS'],
                    lambda_teacher_from_student=loss['big_from_small_KL'],lambda_student_from_teacher=loss['small_from_big_KL'],
                    temperature=loss['temperature'],at_weight=cfg['at_weight'] if method=='dml_ds_at' else 0,
                    source=str(source),source_sha256=sha(source),CE_source=reference['CE_source']))
    summary=dict(completed=completed,total=len(jobs),epochs=100,seeds=cfg['seeds'],cases=[])
    wb=Workbook();intro=wb.active;intro.title='实验说明'
    for row in [('项目','五组锁定 DML-DS 配方加入 AT'),('设置','被试内 few-shot：30%校准训练、70%固定测试；100 epoch，666/667/668。'),
        ('主要比较','DML-DS+AT 对同配方 DML-DS；相同初始化、预处理、批量、优化器及双向 CE/DS/KL 参数。'),
        ('AT','沿用项目双向三层 AT，双方目标 detach，三个层损失求和；权重1；前5轮0，第6–10轮线性升至1。'),
        ('参数起点','使用最近已完成的 parameter_batch2 最终配方；与仍在运行的教师调参分开记录。'),
        ('CE参考','固定历史100轮三种子CE，不是本次重跑；CE与调优方法可能有训练参数及RNG差异。'),
        ('汇总','每种子内受试者等权均值，再对三个种子等权；缺任何被试/种子均留空。'),
        ('统计','AT−匹配DML-DS：先每被试平均三种子差值，受试者配对t区间；95%区间未校正，p作10项Holm校正。'),
        ('推理','教师和学生分别独立主头推理；分数来自实际预测文件复算，参数YAML无分数。'),
        ('探索性质','这些单元曾被查看测试表现，本次为开发性比较。'),('进度',f'{completed}/{len(jobs)} 完成')]:intro.append(row)
    stats=[]
    for index,case in enumerate(cfg['cases'],1):
        pair,dataset=case['pair'],case['dataset'];big,small=pair.split('_')
        group=[r for r in rows if (r['pair'],r['dataset'])==(pair,dataset)]
        item=dict(pair=pair,dataset=dataset,completed=sum(r['method']=='dml_ds_at' and r['role']=='small' for r in group),
                  total=case['subjects']*len(cfg['seeds']),models={})
        for role,name in [('big',big),('small',small)]:
            values=[r for r in group if r['role']==role and r['method']=='dml_ds_at']
            stat=paired(values,case['subjects'],cfg['seeds']);item['models'][name]=stat
            if stat is not None:stats.append(stat)
        summary['cases'].append(item)
        for metric,title,ce_metric in [('accuracy_percent','Acc','CE_accuracy_percent'),
                                      ('balanced_accuracy_percent','BA','CE_balanced_accuracy_percent')]:
            ws=wb.create_sheet(f'{index}_{NAMES[big]}_{LABELS[dataset]}_{title}'[:31])
            ws.append(['student','method',f'{dataset} '+('Accuracy (%)' if title=='Acc' else 'Balanced Accuracy (%)')])
            base={role:[r for r in group if r['role']==role and r['method']=='dml_ds'] for role in ('big','small')}
            refs={role:aggregate(base[role],case['subjects'],cfg['seeds'],ce_metric) for role in base}
            ws.append([NAMES[big],'none',refs['big']]);ws.append([NAMES[small],'none',refs['small']])
            for role,name in [('small',small),('big',big)]:
                for method,label in [('dml_ds','DML-DS'),('dml_ds_at','DML-DS+AT')]:
                    matching=[r for r in group if r['role']==role and r['method']==method]
                    value=aggregate(matching,case['subjects'],cfg['seeds'],metric);ws.append([NAMES[name],label,value])
                    color=comparison_fill(value,refs['big'],refs['small'])
                    if color:ws.cell(ws.max_row,3).fill=PatternFill('solid',fgColor=color)
            for row,color in [(2,'FAC090'),(3,'93CDDD')]:
                for cell in ws[row]:cell.fill=PatternFill('solid',fgColor=color)
            ws.append([])
            for text,color in [('大于小模型CE','FFF2CC'),('大于大模型CE','C6EFCE'),('大于二者CE','FFC7CE')]:
                ws.append([text]);ws.cell(ws.max_row,1).fill=PatternFill('solid',fgColor=color)
            for note in ['颜色基于同架构、数据集和指标的历史CE；严格大于，持平不着色。',
                         'AT增量应比较本表DML-DS+AT与匹配DML-DS；CE仅为历史参考。',
                         f"种子666,667,668；每种子{case['subjects']}位受试者等权，再三种子等权。未完成组留空。",
                         '主头推理；AT权重1，5轮预热+5轮升权；初始化、数据与DML-DS配方一致。']:
                ws.append([note]);ws.merge_cells(start_row=ws.max_row,start_column=1,end_row=ws.max_row,end_column=3)
                ws.cell(ws.max_row,1).alignment=Alignment(horizontal='left',vertical='center',wrap_text=True)
                ws.row_dimensions[ws.max_row].height=32
            for row in ws.iter_rows(min_row=2,max_row=7,min_col=3,max_col=3):row[0].number_format='0.00'
    for rank,stat in enumerate(sorted(stats,key=lambda x:x['p_unadjusted'])):
        adjusted=min(1.0,(10-rank)*stat['p_unadjusted'])
        stat['p_Holm_10']=max(adjusted,max((s.get('p_Holm_10',0) for s in stats),default=0))
    for ws in wb:
        ws.sheet_view.showGridLines=False;ws.freeze_panes='C2';ws.column_dimensions['A'].width=25
        ws.column_dimensions['B'].width=24 if ws!=intro else 110;ws.column_dimensions['C'].width=38
        for cell in ws[1]:cell.fill=PatternFill('solid',fgColor='1F4E78');cell.font=Font(bold=True,color='FFFFFF')
        for row in ws:
            for cell in row:
                if cell.alignment.horizontal is None:
                    cell.alignment=Alignment(horizontal='left' if ws==intro else 'center',vertical='center',wrap_text=True)
        if ws==intro:
            for r in range(2,ws.max_row+1):ws.row_dimensions[r].height=35
    wb.save(require_report_output(report/'五组调优_DMLDS_AT_3seed.xlsx'))
    write_json(require_report_output(report/'summary.json'),summary)
    if rows:
        with require_report_output(report/'subject_seed_results.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(dict(completed=completed,total=len(jobs)),ensure_ascii=False))


if __name__=='__main__':main()
