"""Artifact-based reports for teacher optimizer and directional-KL tuning."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'

from collections import defaultdict
import copy
import csv
import json
from math import sqrt
from pathlib import Path
from statistics import mean,stdev

from openpyxl import Workbook
from openpyxl.styles import Alignment,Font,PatternFill
from scipy.stats import t
import yaml

from experiments.bidir.teacher_direction_protocol import (
    ROOT,complete,result_path,settings,roots,sha,write_json)
from experiments.storage import require_report_output

NAMES={'cbramod':'CBraMod','mirepnet':'MIRepNet','neurogpt':'NeuroGPT','ifnet':'IFNet','adfcnn':'ADFCNN'}
LABELS={'BNCI2014001':'001','BNCI2014004':'004','BNCI2015001':'15001','AlexMI':'AlexMI'}


def update_catalog(cfg,root,jobs,selection):
    """Only publish actual final optimizer values after every final cohort completes."""
    from experiments.bidir.dml_parameter_catalog import CATALOG,validate
    if len(jobs)!=141 or any(not complete(root,s) for s in jobs):return
    current=yaml.safe_load(CATALOG.read_text());updated=copy.deepcopy(current);sources={}
    for case in cfg['cases']:
        pair,dataset=case['pair'],case['dataset'];big,small=pair.split('_');label=NAMES[big]+'-'+NAMES[small]
        specs=[s for s in jobs if (s['pair'],s['dataset'])==(pair,dataset)]
        docs=[json.loads(result_path(root,s).read_text()) for s in specs]
        fields=[{k:d['identity'][k] for k in ('big_training','small_training','batch_size','directional_loss_parameters')} for d in docs]
        if any(x!=fields[0] for x in fields):raise ValueError('Final recipe mixes actual training parameters')
        p=updated[dataset][label]['dml_ds'];identity=fields[0];loss=identity['directional_loss_parameters']
        for role,key in [('teacher','big_training'),('student','small_training')]:
            actual=identity[key];p[role].update(optimizer_type=actual['optimizer'],lr=actual['lr'],weight_decay=actual['weight_decay'])
        p.update(parameter_status='fixed',parameter_origin='teacher_direction_completed',
            parameter_profile=specs[0]['teacher_profile']+'/'+specs[0]['profile'],
            alpha_teacher=loss['big_DS'],alpha_student=loss['small_DS'],
            lambda_teacher_from_student=loss['big_from_small_KL'],
            lambda_student_from_teacher=loss['small_from_big_KL'],temperature=loss['temperature'])
        sources[dataset+':'+label]={str(result_path(root,s)):sha(result_path(root,s)) for s in specs}
    validate(updated)
    tmp=CATALOG.with_name('.teacher_direction_parameters.tmp.yaml')
    tmp.write_text('# Parameters only. Evaluation metrics and provenance are stored under results/.\n'+yaml.safe_dump(updated,sort_keys=False,allow_unicode=True));tmp.replace(CATALOG)
    _,report=roots(cfg)
    write_json(require_report_output(report/'parameter_provenance.json'),dict(parameter_file=str(CATALOG.relative_to(ROOT)),
        parameter_sha256=sha(CATALOG),selection_hash=selection,sources=sources))
    from experiments.bidir.final_dml_config import CONFIG,publish,prepare
    if CONFIG.exists():
        publish();prepare()


def main():
    cfg=settings();root,report=roots(cfg);frozen=json.loads((root/'frozen.json').read_text())
    paths={'C':report/'manifest_C.json','D':report/'manifest_D.json','final':root/'final_manifest.json'}
    manifests={k:json.loads(p.read_text()) for k,p in paths.items() if p.exists()}
    selection={stage:json.loads((report/f'selection_{stage}.json').read_text()) for stage in ('C','D') if (report/f'selection_{stage}.json').exists()}
    groups=defaultdict(list);rows=[];counts={}
    for stage,manifest in manifests.items():
        done=[]
        for spec in manifest['jobs']:
            if not complete(root,spec):continue
            done.append(spec);doc=json.loads(result_path(root,spec).read_text())
            groups[stage,spec['pair'],spec['dataset'],spec['profile']].append((spec,doc))
            for model,metrics in doc['models'].items():
                rows.append(dict(student=NAMES[model],method='dml_ds',stage=stage,pair=spec['pair'],dataset=spec['dataset'],
                    profile=spec['profile'],teacher_profile=spec['teacher_profile'],subject=spec['subject'],seed=spec['seed'],
                    epochs=100,teacher_lr=spec['teacher_lr'],teacher_weight_decay=spec['teacher_weight_decay'],
                    student_lr=spec['student_lr'],student_weight_decay=spec['student_weight_decay'],
                    alpha_teacher=spec['alpha_big'],alpha_student=spec['alpha'],KL_small_from_big=spec['weight'],
                    KL_big_from_small=spec['weight_big'],temperature=spec['temperature'],batch_size=spec['batch_size'],
                    accuracy_percent=metrics['accuracy'],balanced_accuracy_percent=metrics['balanced_accuracy'],
                    reused='reuse' in spec,source=str(result_path(root,spec))))
        counts[stage]=dict(completed=len(done),total=len(manifest['jobs']),new_completed=sum('reuse' not in s for s in done),
                           reused_completed=sum('reuse' in s for s in done),new_total=sum('reuse' not in s for s in manifest['jobs']))
    historical=ROOT/'results/dml_ds_fewshot_100epoch_ce_compare_v1/DMLDS_100epoch_逐被试种子.csv'
    if sha(historical)!=frozen['historical_report_sha256']:raise ValueError('Historical CE reference changed')
    with historical.open(encoding='utf-8-sig') as stream:
        old={(r['pair'],r['dataset'],r['role'],int(r['subject']),int(r['seed'])):r for r in csv.DictReader(stream)}
    def cohort(stage,case,profile):
        rr=groups[stage,case['pair'],case['dataset'],profile];expected={(s,z) for s in range(case['subjects']) for z in cfg['seeds']}
        if len(rr)!=len(expected):return None
        if {(s['subject'],s['seed']) for s,_ in rr}!=expected:raise ValueError('Duplicate or missing subject/seed')
        return rr
    wb=Workbook();intro=wb.active;intro.title='说明与进度';intro.append(['项目','内容'])
    for row in [('协议','被试内few-shot，30%校准/70%测试，内部80%/20%验证，100epoch，666/667/668。'),
        ('范围','五组：CBraMod–IFNet/001；MIRepNet–ADFCNN/004；NeuroGPT–IFNet/004、15001、AlexMI。'),
        ('预算','C五套、D五套；每阶段705项含141复用，新搜索各564；最终至多141项。新增总上限1269。'),
        ('选参','每组以完整被试/三种子的学生验证BA选C，再选D；同分优先当前C0/D0；最终测试只在锁定后进行。'),
        ('训练','教师优化器类型、学生训练、DS、batch和T固定；C调教师lr/WD，D调双向KL。所有候选保留完整DML-DS。'),
        ('输入','验证宽带源；MIRepNet8–30Hz与实际训练子集EA；IFNet双频带及完整trial保留。'),
        ('统计','先每种子被试等权平均，再三种子等权平均；区间先被试内平均种子差，再跨被试95%t区间，未多重校正。'),
        ('对照','CE为历史固定参考；与上一轮独立RNG的DML-DS比较完整配方收益；不单独归因于DML。'),
        ('文件','参数YAML不含分数；所有分数读取真实evaluation及匹配完成记录。复用明确标记；缺任何被试/种子留空。'),
        ('颜色','橙教师CE，蓝学生CE，黄>学生CE，绿>教师CE，红>二者；严格大于。'),
        ('探索性质','五组由已观察测试表现圈定，属开发性调参；教师与学生均独立主头推理。')]:intro.append(row)
    for stage,count in counts.items():intro.append([stage,json.dumps(count,ensure_ascii=False)])
    val=wb.create_sheet('内部验证与候选参数');val.append(['student','method','teacher','dataset','stage','profile','完成','应有',
        '学生验证BA','教师验证BA','teacher_lr','teacher_wd','KL_S_from_B','KL_B_from_S','选定'])
    for stage in ('C','D'):
        if stage not in manifests:continue
        for case in cfg['cases']:
            big,small=case['pair'].split('_')
            for n in range(5):
                profile=stage+str(n);rr=cohort(stage,case,profile)
                specs=[s for s in manifests[stage]['jobs'] if (s['pair'],s['dataset'],s['profile'])==(case['pair'],case['dataset'],profile)]
                s=specs[0];chosen=selection.get(stage,{}).get('selected',{}).get(case['pair']+':'+case['dataset'])
                val.append([NAMES[small],'dml_ds',NAMES[big],LABELS[case['dataset']],stage,profile,
                    len(groups[stage,case['pair'],case['dataset'],profile]),case['subjects']*3,
                    mean(d['models'][small]['balanced_accuracy'] for _,d in rr) if rr else None,
                    mean(d['models'][big]['balanced_accuracy'] for _,d in rr) if rr else None,
                    s['teacher_lr'],s['teacher_weight_decay'],s['weight'],s['weight_big'],'是' if profile==chosen else ''])
    gain=wb.create_sheet('最终增益与区间');gain.append(['student','method','teacher','dataset','metric','reference','delta_pp','ci95_low','ci95_high'])
    final_doc=manifests.get('final');final_jobs=final_doc['jobs'] if final_doc else []
    for case in cfg['cases']:
        pair,ds=case['pair'],case['dataset'];big,small=pair.split('_');required=[(s,z) for s in range(case['subjects']) for z in cfg['seeds']]
        selected=final_doc['selection']['selected'][pair+':'+ds] if final_doc else None
        rr=cohort('final',case,selected) if selected else None
        for metric,suffix in [('accuracy','Acc'),('balanced_accuracy','BA')]:
            field='_accuracy' if metric=='accuracy' else '_BA'
            ce={role:mean(float(old[pair,ds,role,s,z]['CE'+field]) for s,z in required) for role in ('big','small')}
            ws=wb.create_sheet(f'{NAMES[big]}_{NAMES[small]}_{LABELS[ds]}_{suffix}')
            ws.append(['student','method',LABELS[ds]]);ws.append([NAMES[big],'none',ce['big']]);ws.append([NAMES[small],'none',ce['small']])
            for row,color in [(2,'FAC090'),(3,'93CDDD')]:
                for cell in ws[row]:cell.fill=PatternFill('solid',fgColor=color)
            for role,model in [('small',small),('big',big)]:
                previous={}
                for s,z in required:
                    ref=frozen['baseline_results'][f'{pair}:{ds}:{s}:{z}']['final']
                    if sha(ref['evaluation'])!=ref['evaluation_sha256']:raise ValueError('Previous result changed')
                    previous[s,z]=json.loads(Path(ref['evaluation']).read_text())['models'][model][metric]
                for label,score in [('dml_ds_previous',mean(previous.values())),
                                    ('dml_ds_teacher_direction',mean(d['models'][model][metric] for _,d in rr) if rr else None)]:
                    ws.append([NAMES[model],label,score])
                    if score is not None:
                        a,b=score>ce['big'],score>ce['small'];color='FFC7CE' if a and b else 'C6EFCE' if a else 'FFF2CC' if b else None
                        if color:ws.cell(ws.max_row,3).fill=PatternFill('solid',fgColor=color)
                if rr:
                    for control in ('CE','previous'):
                        delta=[]
                        for subject in range(case['subjects']):
                            values=[]
                            for spec,d in rr:
                                if spec['subject']!=subject:continue
                                s,z=spec['subject'],spec['seed'];base_score=float(old[pair,ds,role,s,z]['CE'+field]) if control=='CE' else previous[s,z]
                                values.append(d['models'][model][metric]-base_score)
                            delta.append(mean(values))
                        value=mean(delta);half=float(t.ppf(.975,len(delta)-1))*stdev(delta)/sqrt(len(delta))
                        gain.append([NAMES[model],'dml_ds_teacher_direction',NAMES[big],LABELS[ds],metric,control,value,value-half,value+half])
            ws.append([]);ws.append(['Accuracy (%)' if metric=='accuracy' else 'Balanced Accuracy (%)'])
            ws.append(['100epoch；666/667/668；空白=最终完整被试与种子未完成。橙教师CE/蓝学生CE/黄绿红比较规则见说明。'])
    for ws in wb:
        ws.sheet_view.showGridLines=False;ws.freeze_panes='C2'
        for c in ws[1]:c.fill=PatternFill('solid',fgColor='1F4E78');c.font=Font(bold=True,color='FFFFFF')
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True)
                if isinstance(c.value,float):c.number_format='0.00'
        for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=25
    for row in val.iter_rows(min_row=2):row[10].number_format='0.0E+00';row[11].number_format='0.0E+00'
    intro.column_dimensions['B'].width=120
    for row in intro.iter_rows(min_row=2):intro.row_dimensions[row[0].row].height=42;row[1].alignment=Alignment(horizontal='left',wrap_text=True)
    path=require_report_output(report/'DMLDS_教师优化与双向权重_进度结果.xlsx');tmp=path.with_name('.teacher_direction.tmp.xlsx');wb.save(tmp);tmp.replace(path)
    if rows:
        with require_report_output(report/'subject_seed_results.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    if final_doc and counts['final']['completed']==141:
        write_json(require_report_output(report/'selected_recipes.json'),dict(selection_C=selection['C'],selection_D=selection['D'],jobs=final_jobs))
        update_catalog(cfg,root,final_jobs,final_doc['selection_hash'])
    write_json(require_report_output(report/'summary.json'),dict(stages=counts,selection_C_locked='C' in selection,
        selection_D_locked='D' in selection,new_budget_upper_bound=1269,workbook=str(path),epochs=100,seeds=cfg['seeds']))


if __name__=='__main__':main()
