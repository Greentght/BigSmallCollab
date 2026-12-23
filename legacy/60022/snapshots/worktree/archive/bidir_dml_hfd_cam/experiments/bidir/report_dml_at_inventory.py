"""Audited 100-epoch DML-DS/AT results, with fixed and five tuned recipes separate."""
from __future__ import annotations

import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'

from collections import Counter,defaultdict
import csv
import fcntl
from datetime import datetime
from functools import lru_cache
from fractions import Fraction
import json
from pathlib import Path
import shutil
from statistics import mean
from zoneinfo import ZoneInfo

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment,Font,PatternFill

from experiments.bidir import at_all_protocol as full
from experiments.bidir import tuned_at_protocol as tuned
from experiments.bidir.budget100 import ROOT,epoch_count,write_json
from experiments.bidir.queue_nine_tuning import workers,pid_start
from experiments.storage import REPORTS_ROOT,require_report_output

REPORT=REPORTS_ROOT/'dml_ds_at_100epoch_all45_audit_v1'
NAMES={'cbramod':'CBraMod','mirepnet':'MIRepNet','neurogpt':'NeuroGPT',
       'ifnet':'IFNet','eegnet':'EEGNet','adfcnn':'ADFCNN'}
DATASETS={'BNCI2014004':9,'BNCI2014001':9,'BNCI2014001-4':9,'BNCI2015001':12,'AlexMI':8}
SEEDS=[666,667,668]


def aggregate(rows,subjects,metric):
    required={(s,z) for s in range(subjects) for z in SEEDS}
    if len(rows)!=len(required) or {(r['subject'],r['seed']) for r in rows}!=required:
        raise ValueError('Incomplete or duplicate subject/seed cohort')
    return float(mean(mean(r.get('_exact',r)[metric] for r in rows if r['seed']==z) for z in SEEDS))


def same_trials(first,second):
    if first['uids']!=second['uids'] or first['truth']!=second['truth']:
        raise ValueError('Compared results have different test trials or labels')
    for field in ('source_manifest_sha256','train_uid_sha256'):
        if first['identity'].get(field)!=second['identity'].get(field):
            raise ValueError('Compared results have different sources or calibration trials')


@lru_cache(maxsize=None)
def source(path):
    p=Path(path);doc=json.loads(p.read_text());identity=doc['identity']
    epochs=doc.get('epochs',epoch_count(doc))
    if epochs!=100 or identity.get('smoke'):raise ValueError('Only formal 100-epoch results are reportable')
    if doc.get('evaluation_scope','test')!='test':raise ValueError('Validation cannot be reported as test')
    pred=p.with_name('predictions.npz');metrics={}
    with np.load(pred,allow_pickle=False) as archive:
        y=archive['y'];uids=archive['uids'].astype(str).tolist()
        if len(uids)!=len(y) or len(set(uids))!=len(uids):raise ValueError('Missing or duplicate trial UID')
        for key in archive.files:
            if key in ('y','uids'):continue
            values=archive[key]
            if values.shape!=y.shape:continue
            metrics[key]=dict(accuracy=Fraction(int(np.count_nonzero(values==y))*100,len(y)),
                balanced_accuracy=mean(Fraction(int(np.count_nonzero(values[y==c]==c)),int(np.count_nonzero(y==c)))
                                       for c in np.unique(y))*100)
        truth=y.tolist()
    return dict(path=str(p),evaluation_sha256=full.sha(p),predictions_sha256=full.sha(pred),
                epochs=epochs,identity=identity,uids=uids,truth=truth,metrics=metrics)


def checked(path,expected):
    result=source(str(path))
    if result['evaluation_sha256']!=expected:raise ValueError('Frozen evaluation hash changed')
    return result


def metric(record,architecture,role):
    key=architecture if architecture in record['metrics'] else role
    if key not in record['metrics']:raise ValueError('Missing model prediction array')
    return record['metrics'][key]


def full_rows():
    cfg=full.settings();_,report=full.roots(cfg);manifest=json.loads((report/'manifest.json').read_text())
    required={(b+'_'+s,d,u,z) for b in cfg['teachers'] for s in cfg['students']
              for d,n in DATASETS.items() for u in range(n) for z in SEEDS}
    jobs=manifest['jobs']
    if len(jobs)!=1269 or {(s['pair'],s['dataset'],s['subject'],s['seed']) for s in jobs}!=required:
        raise ValueError('Expected exactly the full 45-setting cohort')
    rows=[]
    for job in jobs:
        if not full.complete(job):raise ValueError('Full-scope AT is not complete')
        base=checked(job['baseline'],job['baseline_sha256'])
        if base['predictions_sha256']!=job['baseline_predictions_sha256']:raise ValueError('Baseline predictions changed')
        at=source(str(full.result_path(job)));same_trials(base,at)
        for role,model in zip(('big','small'),job['pair'].split('_')):
            ce=checked(job['ce_'+role],job['ce_'+role+'_sha256']);same_trials(base,ce)
            rows.append(row('固定配方全45组',job,role,model,base,at,ce))
    return rows,manifest


def row(version,job,role,model,base,at,ce):
    from experiments.bidir.fixed_ce_reference import reference
    original_ce=ce
    fixed=reference(job,model)
    ce=checked(fixed['path'],fixed['evaluation_sha256'])
    same_trials(base,ce)
    big,small=job['pair'].split('_')
    r=dict(version=version,pair=job['pair'],teacher=NAMES[big],student=NAMES[small],model=NAMES[model],
           role=role,dataset=job['dataset'],subject=job['subject'],seed=job['seed'],epochs=100,
           at_origin='missing_matched_AT' if at is None else 'reused_observed_100epoch' if job.get('reuse_result') else 'new_training')
    exact={}
    for label,record in [('none',ce),('dml_ds',base),('dml_ds_at',at)]:
        value=metric(record,model,role) if record else dict(accuracy=None,balanced_accuracy=None)
        for m,v in value.items():r[label+'_'+m]=float(v) if v is not None else None;exact[label+'_'+m]=v
        r[label+'_source']=record['path'] if record else '';r[label+'_source_sha256']=record['evaluation_sha256'] if record else ''
    r['_exact']=exact
    original=metric(original_ce,model,role)
    r.update(original_pair_none_accuracy=float(original['accuracy']),
             original_pair_none_balanced_accuracy=float(original['balanced_accuracy']),
             original_pair_none_source=original_ce['path'],original_pair_none_source_sha256=original_ce['evaluation_sha256'],
             ce_parameter_sha256=fixed['parameter_sha256'])
    return r


def tuned_rows():
    cfg=tuned.settings();root,report=tuned.roots(cfg);manifest=json.loads((report/'manifest.json').read_text())
    historical=REPORTS_ROOT/'dml_ds_fewshot_100epoch_ce_compare_v1/DMLDS_100epoch_逐被试种子.csv'
    frozen=json.loads((root/'frozen.json').read_text())
    if full.sha(historical)!=frozen['historical_report_sha256']:raise ValueError('Historical CE table changed')
    with historical.open(encoding='utf-8-sig') as stream:
        lookup={(r['pair'],r['dataset'],r['role'],int(r['subject']),int(r['seed'])):r for r in csv.DictReader(stream)}
    rows=[]
    if len(manifest['jobs'])!=141:raise ValueError('Expected the five tuned AT cohorts')
    for job in manifest['jobs']:
        if not tuned.complete(root,job):raise ValueError('Five-setting tuned AT is incomplete')
        at=source(str(tuned.result_path(root,job)));base=checked(job['baseline']['evaluation'],job['baseline']['evaluation_sha256'])
        if base['predictions_sha256']!=job['baseline']['predictions_sha256']:raise ValueError('Tuned baseline predictions changed')
        tuned.check_baseline(at['identity'],job,False);same_trials(base,at)
        for role,model in zip(('big','small'),job['pair'].split('_')):
            ref=lookup[job['pair'],job['dataset'],role,job['subject'],job['seed']]
            ce=checked(ref['CE_source'],ref['CE_source_sha256'])
            # Older readers call the full outer calibration set train_uid; new final jobs use the same UID digest.
            same_trials(base,ce)
            rows.append(row('调优配方五组',job,role,model,base,at,ce))
    return rows,manifest


def locked_rows(manifest,tmanifest):
    from experiments.bidir.locked_dml_results import locked_sources,matched_at_version
    from experiments.bidir import final_dml_config as official
    published=official.verify_published()
    plan_path=official.REPORT/'reproduction_manifest.json'
    fresh=json.loads(plan_path.read_text())['jobs'] if plan_path.exists() else []
    fresh={(j['pair'],j['dataset'],j['subject'],j['seed'],j['spec']['method']):j for j in fresh}
    recipes=official.fixed_sources()
    tuned_root,_=tuned.roots(tuned.settings())
    tlookup={(s['pair'],s['dataset'],s['subject'],s['seed']):s for s in tmanifest['jobs']}
    rows=[];coverage=[];counts=defaultdict(lambda:defaultdict(int))
    for job in manifest['jobs']:
        key=job['pair'],job['dataset'];recipe=recipes[key];ref=recipe['sources'][job['subject'],job['seed']]
        base=checked(ref['path'],ref['sha256']);old=checked(job['baseline'],job['baseline_sha256']);same_trials(base,old)
        label=NAMES[job['pair'].split('_')[0]]+'-'+NAMES[job['pair'].split('_')[1]]
        for method in official.METHODS:
            candidate=fresh.get((*key,job['subject'],job['seed'],method))
            if candidate and candidate['parameters']!=published[job['dataset']][label][method]:
                fresh.pop((*key,job['subject'],job['seed'],method))
        new_ds=fresh.get((*key,job['subject'],job['seed'],'dml_ds'))
        if new_ds and official.completion(new_ds):
            base=source(str(Path(new_ds['output'])/'evaluation.json'));same_trials(base,old)
        tjob=tlookup.get((*key,job['subject'],job['seed']))
        version=matched_at_version(ref['path'],ref['sha256'],job,tjob);at=None
        if version=='fixed':at=source(str(full.result_path(job)))
        elif version=='tuned':
            if not tuned.complete(tuned_root,tjob):raise ValueError('Matched tuned AT is incomplete')
            at=source(str(tuned.result_path(tuned_root,tjob)));tuned.check_baseline(at['identity'],tjob,False)
        if 'at_sources' in recipe:
            reference=recipe['at_sources'][job['subject'],job['seed']]
            at=checked(reference['path'],reference['sha256'])
        new_at=fresh.get((*key,job['subject'],job['seed'],'dml_ds_at'))
        if new_at:
            retained=official.retained_reference(new_at,new_at['parameters'],ref['sha256'])
            if retained:at=source(retained)
        if at:same_trials(base,at)
        counts[key]['dml_ds_completed']+=1;counts[key]['matched_AT_completed']+=int(at is not None)
        for role,model in zip(('big','small'),job['pair'].split('_')):
            ce=checked(job['ce_'+role],job['ce_'+role+'_sha256']);same_trials(base,ce)
            rows.append(row('最新锁定配方主表',job,role,model,base,at,ce))
    for (pair,dataset),recipe in recipes.items():
        p=recipe['parameters'];coverage.append(dict(pair=pair,dataset=dataset,origin=recipe['origin'],profile=recipe['profile'],
            **counts[pair,dataset],expected=DATASETS[dataset]*3,teacher_lr=p['teacher']['lr'],teacher_wd=p['teacher']['weight_decay'],
            student_lr=p['student']['lr'],student_wd=p['student']['weight_decay'],batch_size=p['batch_size'],
            alpha_teacher=p['alpha_teacher'],alpha_student=p['alpha_student'],
            lambda_teacher_from_student=p['lambda_teacher_from_student'],lambda_student_from_teacher=p['lambda_student_from_teacher'],
            temperature=p['temperature']))
    return rows,coverage


def color(score,teacher,student,role):
    if score is None:return None
    a,b=score>teacher,score>student
    if a and b:return 'FFC7CE'
    if role=='small' and b:return 'FFF2CC'
    if role=='big' and a:return 'C6EFCE'
    return None


def notes(ws,lines,role=None):
    ws.append([])
    legend=[]
    if role in (None,'small'):legend.append(('学生高于自身none','FFF2CC'))
    if role in (None,'big'):legend.append(('教师高于自身none','C6EFCE'))
    legend.append(('高于二者none（保留红色）','FFC7CE'))
    for label,fill in legend:
        ws.append([label]);ws.cell(ws.max_row,1).fill=PatternFill('solid',fgColor=fill)
    for line in lines:
        ws.append([line]);ws.merge_cells(start_row=ws.max_row,start_column=1,end_row=ws.max_row,end_column=ws.max_column)
        ws.cell(ws.max_row,1).alignment=Alignment(horizontal='left',vertical='center',wrap_text=True)
        ws.row_dimensions[ws.max_row].height=32


def queue_state():
    result=[]
    for name,label in [('fewshot_dml_ds_tuning_100ep_v1','额外A/B学生调参及对照重训'),
                       ('dml_ds_teacher_direction_fewshot_100_v1','五组教师优化器及方向权重搜索'),
                       ('dml_ds_tuned_at_five_fewshot_100_v1','五组调优配方AT'),
                       ('dml_ds_final_yaml_fewshot_100_v1','正式YAML同配方AT补齐'),
                       ('dml_ds_repair_eight_fewshot_100_v1','八项DML-DS与AT修复搜索（无新增CE或DS-only）')]:
        root=REPORTS_ROOT/name;path=root/('status.json' if name.startswith('fewshot_') else 'controller.json')
        if not path.exists():continue
        d=json.loads(path.read_text());entry=dict(experiment=name,label=label,status=d)
        if 'controller_pid' in d:entry['controller_alive']=pid_start(d['controller_pid'])==d['controller_start']
        result.append(entry)
    active=[]
    for pid,w in workers().items():
        p=Path(w['folder']);job=p/'job.json'
        if not job.exists():job=p/'task.json'
        spec=json.loads(job.read_text()) if job.exists() else {}
        active.append(dict(pid=pid,gpu=w['gpu'],experiment=spec.get('experiment'),pair=spec.get('pair') or
            str(spec.get('teacher'))+'_'+str(spec.get('student')),dataset=spec.get('dataset'),
            method=spec.get('method','dml_ds'),phase=spec.get('phase'),subject=spec.get('subject'),seed=spec.get('seed')))
    return result,active


def export():
    from experiments.bidir.fixed_ce_reference import prepare as prepare_ce
    REPORT.mkdir(parents=True,exist_ok=True)
    _,source_report=full.roots(full.settings())
    prepare_ce(json.loads((source_report/'manifest.json').read_text())['jobs'])
    rows,manifest=full_rows();extra,tmanifest=tuned_rows()
    current,coverage=locked_rows(manifest,tmanifest);rows+=extra+current
    origins=Counter(c['origin'] for c in coverage)
    missing_AT=[dict(pair=c['pair'],dataset=c['dataset']) for c in coverage if c['matched_AT_completed']!=c['expected']]
    groups=defaultdict(list)
    for r in rows:groups[r['version'],r['pair'],r['dataset'],r['role']].append(r)
    summary=[]
    for (version,pair,dataset,role),values in groups.items():
        first=values[0];record={k:first[k] for k in ('version','pair','teacher','student','model','role','dataset','epochs')}
        record.update(subjects=DATASETS[dataset],seeds='666,667,668')
        for field in ('none_accuracy','dml_ds_accuracy','dml_ds_at_accuracy','none_balanced_accuracy',
                      'dml_ds_balanced_accuracy','dml_ds_at_balanced_accuracy'):
            record[field]=aggregate(values,DATASETS[dataset],field) if all(r[field] is not None for r in values) else None
        record['AT_minus_DMLDS_accuracy_pp']=(record['dml_ds_at_accuracy']-record['dml_ds_accuracy']) if record['dml_ds_at_accuracy'] is not None else None
        summary.append(record)
    rows=[{k:v for k,v in r.items() if k!='_exact'} for r in rows]
    now=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds');states,active=queue_state()
    wb=Workbook();intro=wb.active;intro.title='先看这里_完成与在跑'
    from experiments.bidir import final_dml_config as official
    official_parameters=official.verify_published()
    for line in [('项目','100 epoch 正式参数DML-DS与同配方AT主表'),('核验时间',now),
        ('正式参数文件',str(official.CONFIG.relative_to(ROOT))+'；SHA256='+full.sha(official.CONFIG)),
        ('主表选择','每个数据集、每个配对、每个方法只有一套正式参数；训练与汇总校验同一YAML参数指纹。'),
        ('当前覆盖',f'DML-DS完整45/45组；同配方AT完整{45-len(missing_AT)}/45组。缺少AT的组合见“主表参数与AT覆盖”。'),
        ('方法配方匹配','每个方法按自己的固定参数指纹核验；历史结果与该条目不匹配时不能改标签复用。'),
        ('协议','被试内few-shot：30%校准训练、70%测试；100 epoch；种子666/667/668。'),
        ('汇报指标','同时保留 Accuracy (%) 与 Balanced Accuracy (%)，分别标明指标；教师和学生均提供两种指标的比较页。'),
        ('汇总','每种子内受试者等权平均，再三个种子等权；以正确样本计数的精确分数汇总后转百分比，避免浮点误差把持平误判为提高。'),
        ('着色规则','学生结果仅突出高于学生自身none的提升（黄色）；教师结果仅突出高于教师自身none的提升（绿色）。原有高于二者none的红色保留；持平或下降不填比较色。'),
        ('固定CE参考','用户指定：IFNet采用CBraMod页历史CE，EEGNet/ADFCNN采用NeuroGPT页历史CE；全部教师页复用同一学生来源。MIRepNet仍为独立CE，其他教师保留IFNet配对参考。'),
        ('学生CE数值协议','所选历史CE均为100轮，batch依次16/32/32；保留各自配对初始化和全局Dropout随机数流程，不标作新独立随机数协议。'),
        ('历史CE说明','CBraMod/NeuroGPT历史none在不同学生配对中存在差异，不能称作唯一独立教师CE。本表每教师每数据集只展示一个明确的固定历史参考。'),
        ('原配对CE','逐被试原始表的original_pair_none列保留旧配对CE及来源，不再把它们当作同一学生的唯一baseline。'),
        ('实现验证','正式YAML入口对各数值实现做真实数据预检；预检不计入100轮结果。历史未保留的初始化证据不补写。'),
        ('输入','宽带源；MIRepNet按模型要求8–30Hz、校准训练集EA、45通道；其余按原生输入。'),
        ('任务状态','下方列出核验时各队列状态；正式YAML队列补齐当前参数缺少的同配方AT。')]:intro.append(line)
    for entry in states:
        d=entry['status'];intro.append([entry['label'],json.dumps({k:d[k] for k in ('stage','completed','total','completed_in_stage','total_in_stage','C','D','final') if k in d},ensure_ascii=False)])
    index={(r['version'],r['pair'],r['dataset'],r['role']):r for r in summary}
    datasets=list(DATASETS)
    for version,prefix in [('最新锁定配方主表',''),('固定配方全45组','历史_')]:
      for teacher in ('cbramod','mirepnet','neurogpt'):
        for role,label in [('small','学生'),('big','教师')]:
            for metric,title in [('accuracy','Acc'),('balanced_accuracy','BA')]:
                ws=wb.create_sheet(f'{prefix}{NAMES[teacher]}_{label}_{title}');ws.append(['student','method',*datasets])
                reference=[index['固定配方全45组',teacher+'_ifnet',d,'big']['none_'+metric] for d in datasets]
                ws.append([NAMES[teacher],'none（固定历史参考）',*reference])
                for cell in ws[2]:cell.fill=PatternFill('solid',fgColor='FAC090')
                for small in ('ifnet','eegnet','adfcnn'):
                    pair=teacher+'_'+small
                    ce=[index['固定配方全45组',pair,d,'small']['none_'+metric] for d in datasets]
                    ws.append([NAMES[small],'none',*ce])
                    for cell in ws[ws.max_row]:cell.fill=PatternFill('solid',fgColor='93CDDD')
                    model=NAMES[small] if role=='small' else NAMES[teacher]+'（配对 '+NAMES[small]+'）'
                    for key,method in [('dml_ds','DML-DS'),('dml_ds_at','DML-DS+AT')]:
                        values=[index[version,pair,d,role][key+'_'+metric] for d in datasets]
                        ws.append([model,method,*values])
                        for column,value in enumerate(values,3):
                            fill=color(value,reference[column-3],ce[column-3],role)
                            if fill:ws.cell(ws.max_row,column).fill=PatternFill('solid',fgColor=fill)
                notes(ws,[('Accuracy (%)' if title=='Acc' else 'Balanced Accuracy (%)')+'；'+version+'；100轮、三种子，逐被试预测复算。',
                    'AT留空表示尚无当前锁定配方的完整三种子结果；原配方结果见历史页。',
                    '同一模型同一数据集的CE在全部教师页一致；模型方法参数可以不同，历史原配对CE另列溯源。',
                    ('学生只显示高于自身none的提升（黄色），原有红色保留；不再标绿色。' if role=='small' else
                     '教师只显示高于自身none的提升（绿色），原有红色保留；不再标黄色。')],role=role)
    for number,case in enumerate(tmanifest['config']['cases'],1):
        pair,dataset=case['pair'],case['dataset'];big,small=pair.split('_')
        for metric,title in [('accuracy','Acc'),('balanced_accuracy','BA')]:
            ws=wb.create_sheet(f'调优{number}_{NAMES[big]}_{title}')
            ws.append(['student','method',dataset])
            teacher=index['调优配方五组',pair,dataset,'big']['none_'+metric]
            student=index['调优配方五组',pair,dataset,'small']['none_'+metric]
            ws.append([NAMES[big],'none（固定历史参考）',teacher]);ws.append([NAMES[small],'none',student])
            for line,fill in [(2,'FAC090'),(3,'93CDDD')]:
                for cell in ws[line]:cell.fill=PatternFill('solid',fgColor=fill)
            for role,model in [('small',NAMES[small]),('big',NAMES[big]+'（配对 '+NAMES[small]+'）')]:
                for key,method in [('dml_ds','DML-DS'),('dml_ds_at','DML-DS+AT')]:
                    value=index['调优配方五组',pair,dataset,role][key+'_'+metric];ws.append([model,method,value])
                    fill=color(value,teacher,student,role)
                    if fill:ws.cell(ws.max_row,3).fill=PatternFill('solid',fgColor=fill)
            notes(ws,['Accuracy (%)' if title=='Acc' else 'Balanced Accuracy (%)',
                '本组使用已锁定的局部调参配方，不覆盖全45组固定配方结果；CE为历史固定参考。',
                '学生只标高于自身none的黄色，教师只标高于自身none的绿色；原有红色保留，持平或下降不填比较色。',
                '100轮；种子666/667/668；先种子内受试者等权，再种子等权。'])
    raw=wb.create_sheet('全部被试种子与来源');raw.append(list(rows[0]))
    for r in rows:raw.append(list(r.values()))
    sums=wb.create_sheet('全部组合汇总');sums.append(list(summary[0]))
    for r in summary:sums.append(list(r.values()))
    display_coverage=[]
    for c in coverage:
        r={k:v for k,v in c.items() if k not in ('origin','profile')}
        pair=c['pair'];b,s=pair.split('_');label=NAMES[b]+'-'+NAMES[s]
        for method in official.METHODS:r[method+'_parameter_sha256']=official.digest(official_parameters[c['dataset']][label][method])
        display_coverage.append(r)
    selected=wb.create_sheet('主表参数与AT覆盖');selected.append(list(display_coverage[0]))
    for r in display_coverage:selected.append(list(r.values()))
    params_sheet=wb.create_sheet('方法固定参数')
    params_sheet.append(['dataset','pair','method','teacher_optimizer','teacher_lr','teacher_weight_decay',
                        'student_optimizer','student_lr','student_weight_decay','batch_size','epochs',
                        'training_implementation','parameter_sha256','完整参数JSON'])
    for dataset,pairs in official_parameters.items():
        for pair,methods in pairs.items():
            for method,p in methods.items():
                params_sheet.append([dataset,pair,method,p['teacher']['optimizer_type'],p['teacher']['lr'],p['teacher']['weight_decay'],
                    p['student']['optimizer_type'],p['student']['lr'],p['student']['weight_decay'],p['batch_size'],p['epochs'],
                    p['training_implementation'],official.digest(p),json.dumps(p,ensure_ascii=False,sort_keys=True)])
    from experiments.bidir.fixed_ce_reference import load_parameters as ce_parameters
    ce_sheet=wb.create_sheet('CE固定参数')
    ce_sheet.append(['dataset','model','optimizer','lr','weight_decay','batch_size','epochs','randomness','完整参数JSON'])
    for dataset,models in ce_parameters().items():
        for model,p in models.items():
            ce_sheet.append([dataset,model,p['optimizer_type'],p['lr'],p['weight_decay'],p['batch_size'],p['epochs'],
                             json.dumps(p['randomness'],ensure_ascii=False),json.dumps(p,ensure_ascii=False,sort_keys=True)])
    running=wb.create_sheet('核验时实际训练进程');running.append(list(active[0]) if active else ['状态'])
    for r in active:running.append(list(r.values()))
    for ws in wb:
        ws.sheet_view.showGridLines=False;ws.freeze_panes='C2'
        for cell in ws[1]:cell.fill=PatternFill('solid',fgColor='1F4E78');cell.font=Font(bold=True,color='FFFFFF')
        for column in range(1,ws.max_column+1):ws.column_dimensions[ws.cell(1,column).column_letter].width=26 if column<3 else 20
        for cells in ws.iter_rows(min_row=2):
            for cell in cells:
                if cell.alignment.horizontal is None:cell.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True)
                if isinstance(cell.value,float):cell.number_format='0.00'
    intro.column_dimensions['B'].width=120
    for cells in intro.iter_rows(min_row=2):
        cells[1].alignment=Alignment(horizontal='left',vertical='center',wrap_text=True);intro.row_dimensions[cells[0].row].height=38
    latest=[r for r in summary if r['version']=='最新锁定配方主表']
    current_rows=[r for r in rows if r['version']=='最新锁定配方主表']
    for name,records in [('全部组合结果.csv',latest),('所有历史及当前版本.csv',summary),('逐被试种子结果与来源.csv',current_rows)]:
        with require_report_output(REPORT/name).open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    def save_book(path):
        temp=path.with_name(f'.{path.stem}.{os.getpid()}.xlsx');wb.save(temp);temp.replace(path)
    def copy_book(source,path):
        temp=path.with_name(f'.{path.stem}.{os.getpid()}.xlsx');shutil.copyfile(source,temp);temp.replace(path)
    save_book(require_report_output(REPORT/'100epoch_DMLDS_AT_历史记录与溯源.xlsx'))
    for name in list(wb.sheetnames):
        if name.startswith(('历史_','调优')):del wb[name]
    for name,records in [('全部组合汇总',latest),('全部被试种子与来源',current_rows)]:
        ws=wb[name];ws.delete_rows(2,ws.max_row)
        for r in records:ws.append(list(r.values()))
        for cells in ws.iter_rows(min_row=2):
            for cell in cells:
                cell.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True)
                if isinstance(cell.value,float):cell.number_format='0.00'
    output=require_report_output(REPORT/'100epoch_DMLDS_AT_正式参数结果.xlsx');save_book(output)
    copy_book(output,require_report_output(REPORT/'100epoch_DMLDS_AT_最新锁定参数_主表.xlsx'))
    # Keep the previously delivered link current as well.
    copy_book(output,require_report_output(REPORT/'100epoch_DMLDS_AT_全45组合_教师学生_核验汇总.xlsx'))
    registry={r[key+'_source']:dict(evaluation_sha256=r[key+'_source_sha256'],
        predictions_sha256=source(r[key+'_source'])['predictions_sha256'],epochs=100) for r in rows for key in ('none','dml_ds','dml_ds_at') if r[key+'_source']}
    write_json(require_report_output(REPORT/'source_provenance.json'),registry)
    doc=dict(time=now,full_settings=45,full_units_per_method=1269,full_AT_reused_units=54,tuned_settings=5,tuned_units_per_method=141,
        all_sources_formal_100epoch=True,predictions_recomputed=True,raw_rows=len(rows),summary=summary,
        full_manifest_sha256=full.sha(full.roots(full.settings())[1]/'manifest.json'),
        exporter_sha256=full.sha(Path(__file__)),queues=states,active=active,workbook=str(output))
    doc['latest_coverage']=coverage
    doc['latest_summary']=latest
    doc['latest_DMLDS_complete_settings']=45
    doc['latest_matched_AT_complete_settings']=45-len(missing_AT)
    doc['latest_missing_AT']=missing_AT
    from experiments.bidir.dml_parameter_catalog import CATALOG
    doc['parameter_catalog_sha256']=full.sha(CATALOG)
    doc['final_parameter_yaml']=str(official.CONFIG)
    doc['final_parameter_yaml_sha256']=full.sha(official.CONFIG)
    doc['workbook_metrics']=['Accuracy (%)','Balanced Accuracy (%)']
    doc['locked_result_resolver_sha256']=full.sha(Path(__file__).with_name('locked_dml_results.py'))
    write_json(require_report_output(REPORT/'audit_summary.json'),doc)
    print(json.dumps({k:doc[k] for k in ('full_settings','latest_DMLDS_complete_settings','latest_matched_AT_complete_settings','latest_missing_AT','workbook')},ensure_ascii=False))


def main():
    REPORT.mkdir(parents=True,exist_ok=True)
    with (REPORT/'.export.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);export()


if __name__=='__main__':main()
