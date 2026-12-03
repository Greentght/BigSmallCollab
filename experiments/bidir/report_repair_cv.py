"""Prediction-based progress for the repair search; incomplete cohorts stay blank."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'

import csv
from datetime import datetime
from fractions import Fraction
import json
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment,Font,PatternFill

from experiments.bidir import repair_cv_protocol as p
from experiments.bidir.report_dml_at_inventory import source,metric,color
from experiments.bidir.repair_eight_progress import complete
from experiments.storage import require_report_output


def evaluation(path,scope):
    if scope=='test':return source(str(path))
    path=Path(path);doc=json.loads(path.read_text())
    if doc['epochs']!=100 or doc['evaluation_scope']!='validation' or doc['method'] not in ('dml_ds','dml_ds_at'):
        raise ValueError('Candidate progress requires a complete validation run')
    pred=path.with_name('predictions.npz')
    if p.sha(pred)!=doc['predictions_sha256']:raise ValueError('Validation predictions changed')
    metrics={}
    with np.load(pred,allow_pickle=False) as a:
        y=a['y'];uids=a['uids'].astype(str).tolist()
        if len(uids)!=len(y) or len(set(uids))!=len(y):raise ValueError('Duplicate validation trial')
        for model in doc['job']['pair'].split('_'):
            values=a[model]
            metrics[model]=dict(accuracy=Fraction(int((values==y).sum())*100,len(y)),
                balanced_accuracy=mean(Fraction(int((values[y==k]==k).sum())*100,int((y==k).sum())) for k in np.unique(y)))
    return dict(path=str(path),metrics=metrics,evaluation_scope='validation')


def main():
    c=p.settings();root,report=p.roots(c);f=json.loads((root/'frozen.json').read_text())
    manifests={}
    for stage,path in [('D',report/'manifest_D.json'),('B',report/'manifest_B.json'),('final',root/'final_manifest.json')]:
        if path.exists():manifests[stage]=json.loads(path.read_text())['jobs']
    groups={};counts={};raw=[]
    for stage,jobs in manifests.items():
        counts[stage]=dict(completed=0,total=len(jobs))
        for s in jobs:
            if not complete(root,s):continue
            counts[stage]['completed']+=1
            r=evaluation(p.folder(root,s)/'evaluation.json','test' if stage=='final' else 'validation');key=stage,s['pair'],s['dataset'],s['profile']
            groups.setdefault(key,[]).append((s,r))
            for role,model in zip(('big','small'),s['pair'].split('_')):
                m=metric(r,model,role)
                raw.append(dict(student=model,method=s['method'],stage=stage,pair=s['pair'],dataset=s['dataset'],
                    profile=s['profile'],subject=s['subject'],seed=s['seed'],inner_fold=s.get('inner_fold'),epochs=100,
                    accuracy_percent=float(m['accuracy']),balanced_accuracy_percent=float(m['balanced_accuracy']),
                    parameters=json.dumps(s['parameters'],ensure_ascii=False,sort_keys=True),source=r['path']))
    wb=Workbook();intro=wb.active;intro.title='说明与进度';intro.append(['项目','内容'])
    for row in [('核验时间',datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')),
        ('方法范围','仅DML-DS和DML-DS+AT；不新增CE、DS-only训练。'),
        ('协议','被试内few-shot，30%校准/70%测试；校准内分层3折交叉验证；100轮；666/667/668。'),
        ('选参','合并三折OOF预测后计算学生Accuracy；被试、种子等权。同分依次比较验证交叉熵与候选编号。BA同时记录。'),
        ('完整性','缺任一被试或种子时不填汇总分数；所有指标由真实预测复算。'),
        ('CE参考','只引用已冻结历史CE；不覆盖初始基线。教师和学生均独立主头推理。'),
        ('正式参数','本次候选单独冻结；完成选参及同配方AT后更新正式YAML和主表。'),
        ('探索性质','这些组合由此前观察结果圈定，本轮为开发性实验。')]:intro.append(row)
    for stage,v in counts.items():intro.append([stage,json.dumps(v,ensure_ascii=False)])
    val=wb.create_sheet('验证候选与参数');val.append(['student','method','dataset','stage','profile','completed','expected','student_Accuracy (%)','student_BA (%)','student_validation_CE','parameters'])
    for stage,jobs in manifests.items():
        if stage=='final':continue
        for case in c['cases']:
            if stage not in case['stages']:continue
            small=case['pair'].split('_')[1];expected={(u,z,k) for u in range(case['subjects']) for z in c['seeds'] for k in range(3)}
            for n in range(5):
                name=stage+str(n);g=groups.get((stage,case['pair'],case['dataset'],name),[])
                full=len(g)==len(expected) and {(s['subject'],s['seed'],s['inner_fold']) for s,_ in g}==expected
                pooled=p.oof_metrics(c,f,root,case,[s for s,_ in g])[small] if full else None
                acc=pooled['accuracy'] if full else None
                ba=pooled['balanced_accuracy'] if full else None
                exemplar=next(s for s in jobs if (s['pair'],s['dataset'],s['profile'])==(case['pair'],case['dataset'],name))
                val.append([small,exemplar['method'],case['dataset'],stage,name,len(g),len(expected),float(acc) if full else None,float(ba) if full else None,pooled['cross_entropy'] if full else None,json.dumps(exemplar['parameters'],ensure_ascii=False)])
    finals=manifests.get('final',[])
    for index,case in enumerate(c['cases'],1):
        pair,ds=case['pair'],case['dataset'];big,small=pair.split('_');cohort=[s for s in finals if (s['pair'],s['dataset'])==(pair,ds)]
        refs=[f['references'][f'{pair}:{ds}:{u}:{z}'] for u in range(case['subjects']) for z in c['seeds']]
        ce=[source(r['legacy_AT_job']['ce_small']) for r in refs];teachers=[source(r['legacy_AT_job']['ce_big']) for r in refs]
        for m,title in [('accuracy','Acc'),('balanced_accuracy','BA')]:
            ws=wb.create_sheet(f'{index}_{p.label(pair)}_{title}');ws.append(['student','method',ds])
            tc=float(mean(metric(r,big,'big')[m] for r in teachers));sc=float(mean(metric(r,small,'small')[m] for r in ce))
            ws.append([big,'none（固定历史参考）',tc]);ws.append([small,'none（固定历史参考）',sc])
            for row,fill in [(2,'FAC090'),(3,'93CDDD')]:
                for cell in ws[row]:cell.fill=PatternFill('solid',fgColor=fill)
            for role,model in [('small',small),('big',big)]:
                for method in ('dml_ds','dml_ds_at'):
                    relevant=[s for s in cohort if s['method']==method]
                    valid=len(relevant)==len(refs) and all(complete(root,s) for s in relevant)
                    values=[source(str(p.folder(root,s)/'evaluation.json')) for s in relevant] if valid else []
                    if method=='dml_ds' and 'D' not in case['stages']:
                        values=[source(r['baseline']['evaluation']) for r in refs];valid=True
                    score=float(mean(metric(r,model,role)[m] for r in values)) if valid else None
                    ws.append([model,method,score]);fill=color(score,tc,sc,role)
                    if fill:ws.cell(ws.max_row,3).fill=PatternFill('solid',fgColor=fill)
            ws.append([]);ws.append(['Accuracy (%)' if m=='accuracy' else 'Balanced Accuracy (%)'])
            ws.append(['学生黄=超过自身CE；教师绿=超过自身CE；红=超过两侧CE；严格大于。'])
    for ws in wb:
        ws.sheet_view.showGridLines=False;ws.freeze_panes='C2'
        for cell in ws[1]:cell.fill=PatternFill('solid',fgColor='1F4E78');cell.font=Font(bold=True,color='FFFFFF')
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True)
                if isinstance(cell.value,float):cell.number_format='0.00'
        for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=26
    intro.column_dimensions['B'].width=110;val.column_dimensions['K'].width=70
    path=require_report_output(report/'三折调参_DMLDS_AT_进度结果.xlsx');tmp=path.with_name('.repair_report.tmp.xlsx');wb.save(tmp);tmp.replace(path)
    if raw:
        with require_report_output(report/'subject_seed_results.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(raw[0]));writer.writeheader();writer.writerows(raw)
    p.write_json(require_report_output(report/'summary.json'),dict(stages=counts,methods=c['methods'],new_ce_or_ds_only_jobs=0,workbook=str(path)))


if __name__=='__main__':main()
