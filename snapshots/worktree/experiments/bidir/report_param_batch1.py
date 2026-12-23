"""First-batch combinations and complete-cohort validation/test results."""
from __future__ import annotations
from collections import defaultdict
import csv
import json
from math import sqrt
from statistics import mean,stdev

from openpyxl import Workbook
from openpyxl.styles import Alignment,Font,PatternFill
from openpyxl.utils import get_column_letter
from scipy.stats import t

from experiments.bidir.param_batch1_protocol import ROOT,complete,folder,roots,settings,sha,write_json
from experiments.storage import require_report_output

NAMES={'cbramod':'CBraMod','mirepnet':'MIRepNet','neurogpt':'NeuroGPT','ifnet':'IFNet','adfcnn':'ADFCNN'}
LABELS={'BNCI2014004':'004','BNCI2014001':'001','BNCI2014001-4':'001-4','BNCI2015001':'15001','AlexMI':'AlexMI'}


def main():
    cfg=settings();root,report=roots(cfg);manifest=json.loads((report/'manifest.json').read_text())
    frozen=json.loads((root/'frozen.json').read_text());source=ROOT/'results/dml_ds_fewshot_100epoch_ce_compare_v1/DMLDS_100epoch_逐被试种子.csv'
    if sha(source)!=frozen['historical_report_sha256']:raise ValueError('Historical comparison CSV changed')
    with source.open(encoding='utf-8-sig',newline='') as stream:old=list(csv.DictReader(stream))
    historical=defaultdict(list)
    for r in old:historical[r['pair'],r['dataset'],r['role']].append(r)
    final_path=root/'final_manifest.json';final=json.loads(final_path.read_text()) if final_path.exists() else None
    groups=defaultdict(list);raw=[]
    for spec in manifest['jobs']+(final['jobs'] if final else []):
        if not complete(root,spec):continue
        path=folder(root,spec)/'evaluation.json';r=json.loads(path.read_text());i=r['identity']
        groups[spec['phase'],spec['pair'],spec['dataset'],spec['profile']].append(r)
        for model,score in r['models'].items():
            raw.append({'student':NAMES[model],'method':'dml_ds','pair':spec['pair'],'dataset':spec['dataset'],
                'profile':spec['profile'],'phase':spec['phase'],'subject':spec['subject'],'seed':spec['seed'],'epochs':100,
                'alpha_big':spec['alpha_big'],'alpha_small':spec['alpha'],'KL_big_from_small':spec['weight_big'],
                'KL_small_from_big':spec['weight'],'temperature':spec['temperature'],
                'student_lr':i['small_training']['lr'],'student_weight_decay':i['small_training']['weight_decay'],
                'batch_size':i['batch_size'],'accuracy_percent':score['accuracy'],'balanced_accuracy_percent':score['balanced_accuracy'],
                'source':str(path)})
    def results(phase,c,p):return groups[phase,c['pair'],c['dataset'],p]
    def aggregate(phase,c,p,model,metric='balanced_accuracy'):
        rows=results(phase,c,p);expected={(s,z) for s in range(c['subjects']) for z in cfg['seeds']}
        if len(rows)!=len(expected):return None
        if {(r['job']['subject'],r['job']['seed']) for r in rows}!=expected:raise ValueError('Duplicate or missing fold')
        return mean(r['models'][model][metric] for r in rows)
    wb=Workbook();notes=wb.active;notes.title='说明';notes.append(['项目','内容'])
    for item in [('方法','8套配置全部保留大小模型DS及双向末层KL；本批不训练CE-only、DS-only或DML-only。'),
        ('范围','原9组：83个被试/设置×3种子=249单元；8套组合共1992次100-epoch搜索训练。'),
        ('最终测试','校准内验证选定每组一套完整配方，完整30%校准重训后评估70%测试，共249次；不自动加对照或下一批搜索。'),
        ('预算','所有正式训练100 epoch、种子666/667/668；短smoke只验证实现并明确排除正式成绩。'),
        ('选参','原30%校准内再分层划分80%训练/20%验证；只用小模型验证BA选配置，同分优先P0。'),
        ('固定','大模型DS=0.5、两辅助头等权、主头CE=1；原教师优化器/lr/wd不变；DS与KL从第1轮启用。'),
        ('方向','KL小←大=小模型接收大模型预测；KL大←小=大模型接收小模型预测；各自目标detach、保留T²。'),
        ('WD倍率','相对IFNet=0.01、ADFCNN=0.0001；倍率0.1/1/10分别产生实际架构对应值，已在参数表展开。'),
        ('batch','原生共同batch同时用于两模型，不使用梯度累积；native为CBraMod16、MIRepNet8、NeuroGPT32。'),
        ('随机性','模型、DS头及采样器独立RNG，所有组合模型初始化相同；不同batch会自然改变每epoch更新次数及BN统计。'),
        ('输入','验证宽带源；IFNet保留4–16/16–40双频带；MIRepNet8–30Hz及EA仅在实际训练子集拟合；训练推理完整4秒。'),
        ('参考','CE与默认DML-DS直接引用历史完整100轮记录，不新增消融训练。新配方调整优化及随机数控制，增益代表完整训练配方，不能单独归因于某个损失。'),
        ('聚合','BA与Accuracy均0–100；被试内3种子平均，再跨被试等权平均；缺被试或种子不填写聚合成绩。'),
        ('探索性质','这9组依据历史测试表现圈定，本轮是针对性调参。当前测试不参与参数选择；95%配对t区间未做多重比较校正。'),
        ('颜色','绝对成绩：橙教师CE、蓝学生CE；方法成绩黄>学生CE、绿>教师CE、红>二者。增益另用绿正红负。')]:notes.append(item)
    params=[]
    for name,p in cfg['profiles'].items():
        params.append({'profile':name,'alpha_big':.5,'alpha_small':p['alpha'],
            'KL_small_from_big':p['weight'],'KL_big_from_small':p['weight_big'],'temperature':p['temperature'],
            'student_lr':p['student_lr'],'IFNet_weight_decay':.01*p['student_wd_scale'],
            'ADFCNN_weight_decay':.0001*p['student_wd_scale'],'batch_size':p['batch_size'],'epochs':100})
    ws=wb.create_sheet('首批8套参数');ws.append(list(params[0]))
    for p in params:ws.append(list(p.values()))
    scope=wb.create_sheet('九组范围');scope.append(['student','method','teacher','dataset','subjects','seeds'])
    val=wb.create_sheet('校准内验证');val.append(['student','method','teacher','dataset','profile','完成','应有','验证BA(%)','验证Accuracy(%)','选定'])
    test=wb.create_sheet('选定配方测试');test.append(['student','method','teacher','dataset','profile','BA(%)','Accuracy(%)','完成','应有'])
    delta=wb.create_sheet('相对历史参考');delta.append(['student','method','teacher','dataset','profile','参考','BA差值百分点','95%CI下限','95%CI上限'])
    for c in cfg['cases']:
        big,small=c['pair'].split('_');key=c['pair']+':'+c['dataset'];chosen=final['selection']['selected'][key] if final else None
        scope.append([NAMES[small],'dml_ds',NAMES[big],LABELS[c['dataset']],c['subjects'],'666,667,668'])
        for profile in cfg['profiles']:
            val.append([NAMES[small],'dml_ds',NAMES[big],LABELS[c['dataset']],profile,
                len(results('search',c,profile)),c['subjects']*3,aggregate('search',c,profile,small),
                aggregate('search',c,profile,small,'accuracy'),'是' if chosen==profile else ''])
        refs={role:historical[c['pair'],c['dataset'],role] for role in ('big','small')}
        for role,rows in refs.items():
            expected={(s,z) for s in range(c['subjects']) for z in cfg['seeds']}
            if len(rows)!=len(expected) or {(int(r['subject']),int(r['seed'])) for r in rows}!=expected:raise ValueError('Historical reference cohort is incomplete')
        big_ce=mean(float(r['CE_BA']) for r in refs['big']);small_ce=mean(float(r['CE_BA']) for r in refs['small'])
        for name,role,color in [(big,'big','FAC090'),(small,'small','93CDDD')]:
            test.append([NAMES[name],'none',NAMES[big],LABELS[c['dataset']],'历史CE',
                mean(float(r['CE_BA']) for r in refs[role]),mean(float(r['CE_accuracy']) for r in refs[role]),c['subjects']*3,c['subjects']*3])
            for cell in test[test.max_row]:cell.fill=PatternFill('solid',fgColor=color)
        test.append([NAMES[small],'dml_ds_default',NAMES[big],LABELS[c['dataset']],'历史默认',
            mean(float(r['DMLDS_BA']) for r in refs['small']),mean(float(r['DMLDS_accuracy']) for r in refs['small']),c['subjects']*3,c['subjects']*3])
        for role,name in [('small',small),('big',big)]:
            score=aggregate('final',c,chosen,name) if chosen else None
            test.append([NAMES[name],'dml_ds_tuned',NAMES[big],LABELS[c['dataset']],chosen,score,
                aggregate('final',c,chosen,name,'accuracy') if chosen else None,len(results('final',c,chosen)) if chosen else 0,c['subjects']*3])
            if role=='small' and score is not None:
                a,b=score>big_ce,score>small_ce
                color='FFC7CE' if a and b else 'C6EFCE' if a else 'FFF2CC' if b else None
                if color:test.cell(test.max_row,6).fill=PatternFill('solid',fgColor=color)
            if score is not None:
                old_lookup={(int(r['subject']),int(r['seed'])):r for r in refs[role]}
                for ref in ['CE','DMLDS']:
                    by_subject=defaultdict(list)
                    for r in results('final',c,chosen):
                        s,z=r['job']['subject'],r['job']['seed']
                        by_subject[s].append(r['models'][name]['balanced_accuracy']-float(old_lookup[s,z][ref+'_BA']))
                    values=[mean(v) for v in by_subject.values()];gain=mean(values)
                    half=float(t.ppf(.975,len(values)-1)*stdev(values)/sqrt(len(values)))
                    delta.append([NAMES[name],'dml_ds_tuned',NAMES[big],LABELS[c['dataset']],chosen,ref,gain,gain-half,gain+half])
                    delta.cell(delta.max_row,7).fill=PatternFill('solid',fgColor='C6EFCE' if gain>0 else 'FFC7CE' if gain<0 else 'E7E6E6')
    raw_ws=wb.create_sheet('逐被试种子')
    if raw:
        raw_ws.append(list(raw[0]))
        for r in raw:raw_ws.append(list(r.values()))
    else:raw_ws.append(['状态','等待正式100轮结果'])
    for filename,rows in [('首批参数组合.csv',params),('subject_seed_results.csv',raw)]:
        if not rows:continue
        with require_report_output(report/filename).open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for ws in wb:
        ws.sheet_view.showGridLines=False;ws.freeze_panes='C2';ws.row_dimensions[1].height=32
        for cell in ws[1]:cell.fill=PatternFill('solid',fgColor='1F4E78');cell.font=Font(bold=True,color='FFFFFF')
        for row in ws.iter_rows():
            for cell in row:
                cell.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True)
                if isinstance(cell.value,float):cell.number_format='0.00'
        for i in range(1,ws.max_column+1):ws.column_dimensions[get_column_letter(i)].width=21
    ws=wb['首批8套参数']
    for row in ws.iter_rows(min_row=2):
        for cell in row[1:6]:cell.number_format='0.000'
        for cell in row[6:9]:cell.number_format='0.0E+00'
    notes.column_dimensions['B'].width=120
    for row in notes.iter_rows(min_row=2):notes.row_dimensions[row[0].row].height=42;row[1].alignment=Alignment(horizontal='left',wrap_text=True)
    path=require_report_output(report/'DMLDS_首批参数组合与进度.xlsx');tmp=path.with_name('.batch1.tmp.xlsx');wb.save(tmp);tmp.replace(path)
    write_json(require_report_output(report/'summary.json'),{'search_total':1992,'search_completed':sum(len(v) for k,v in groups.items() if k[0]=='search'),
        'final_total':249 if final else None,'final_completed':sum(len(v) for k,v in groups.items() if k[0]=='final'),
        'new_ce_or_ablation_jobs':0,'selection_locked':bool(final),'workbook':str(path)})


if __name__=='__main__':main()
