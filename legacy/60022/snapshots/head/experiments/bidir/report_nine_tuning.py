"""Plan, validation progress, locked selections and matched test reports for nine settings."""
from __future__ import annotations

from collections import defaultdict
import csv
import json
from math import sqrt
from statistics import mean, stdev

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from scipy.stats import t

from experiments.bidir.nine_tuning_protocol import ROOT, complete, folder, roots, settings, write_json
from experiments.storage import require_report_output

NAMES={'cbramod':'CBraMod','mirepnet':'MIRepNet','neurogpt':'NeuroGPT','ifnet':'IFNet','adfcnn':'ADFCNN'}
LABELS={'BNCI2014004':'004','BNCI2014001':'001','BNCI2014001-4':'001-4','BNCI2015001':'15001','AlexMI':'AlexMI'}


def main():
    cfg=settings();root,report=roots(cfg)
    manifest=json.loads((report/'manifest.json').read_text());jobs=manifest['jobs']
    final_path=root/'final_manifest.json'
    final=json.loads(final_path.read_text()) if final_path.exists() else None
    all_jobs=jobs+(final['jobs'] if final else [])
    groups=defaultdict(list);raw=[]
    for spec in all_jobs:
        if not complete(root,spec):continue
        out=folder(root,spec);r=json.loads((out/'evaluation.json').read_text())
        groups[spec['phase'],spec['pair'],spec['dataset'],spec['profile']].append(r)
        for name,score in r['models'].items():
            raw.append({'student':NAMES[name],'method':r['method'],'pair':spec['pair'],'dataset':spec['dataset'],
                'phase':spec['phase'],'profile':spec['profile'],'alpha':spec['alpha'],'lambda':spec['weight'],
                'temperature':spec['temperature'],'epochs':100,'subject':spec['subject'],'seed':spec['seed'],
                'accuracy_percent':score['accuracy'],'balanced_accuracy_percent':score['balanced_accuracy'],
                'source':str(out/'evaluation.json')})
    wb=Workbook();notes=wb.active;notes.title='说明';notes.append(['项目','内容'])
    for item in [('范围','仅预先列出的9组；83个被试/设置，种子666、667、668，共249个被试/种子单元。'),
        ('搜索','8个固定配置 ×249=1992次100-epoch验证训练；不自动追加学习率、温度或其他方法搜索。'),
        ('最终验证','按校准内部验证BA选择每组一个DML-DS候选。完整30%校准数据上重跑CE、默认DML-DS和选定配置，最多747次；相同配置去重。'),
        ('划分','原30%校准/70%测试不变；搜索时只在30%内分层随机80%训练/20%验证，所有EA仅在内层训练拟合。'),
        ('随机性','各模型、DS头和采样器使用独立且可恢复RNG；所有候选共享各自初始化和batch顺序；对照也重跑。'),
        ('历史对照','新随机数控制比旧配对入口更严格，因此最终收益只对比本轮匹配CE/BASE；历史9组分数只定义范围。'),
        ('配方','保持原实际学习率、weight decay与原生batch：CBraMod16、MIRepNet8、NeuroGPT32；无梯度累积。温度2，AT/HFD为0。'),
        ('输入','验证宽带源；IFNet仍为4–16与16–40Hz双分支；MIRepNet用8–30Hz输入及仅训练数据拟合的EA。'),
        ('聚合','主指标测试BA(%)，每被试先平均三个种子，再被试等权平均；每个配置缺任一被试/种子则均值留空。'),
        ('解释','梯度诊断只使用训练batch；IFNet分别记录两分支CE/DS/KL范数、加权比例、与主CE夹角及有符号均值/能量比。'),
        ('颜色','方法绝对成绩：黄>学生CE、绿>教师CE、红>二者；橙教师CE、蓝学生CE。增益列另用绿正/红负。'),
        ('不确定性','历史测试结果用于圈定9个待修复设置，本轮是针对性探索；验证选参不使用70%测试成绩。区间为未校正95%被试配对t区间。')]:notes.append(item)
    p=wb.create_sheet('参数表');p.append(['profile','method','DS权重alpha','KL权重lambda','temperature','epochs','用于选参'])
    for name,v in cfg['profiles'].items():
        method='none' if name=='CE' else 'ds_only' if name=='DS' else 'dml_kl' if name=='DML' else 'dml_ds'
        p.append([name,method,v['alpha'],v['lambda'],2,100,'是' if v['selectable'] else '仅对照'])
    scope=wb.create_sheet('九组范围');scope.append(['student','method','teacher','dataset','subjects','seeds','当前状态'])
    for c in cfg['cases']:
        a,b=c['pair'].split('_');key=c['pair']+':'+c['dataset']
        scope.append([NAMES[b],'dml_ds',NAMES[a],LABELS[c['dataset']],c['subjects'],'666,667,668',
                      final['selection']['selected'][key] if final else '校准内验证选参'])
    val=wb.create_sheet('验证结果');val.append(['student','method','teacher','dataset','profile','alpha','lambda','完成','应有','验证BA(%)','选定'])
    def scores(phase,case,profile,model,metric='balanced_accuracy'):
        data=groups[phase,case['pair'],case['dataset'],profile]
        if len(data)!=case['subjects']*3:return None
        actual={(r['job']['subject'],r['job']['seed']) for r in data}
        if actual!={(s,z) for s in range(case['subjects']) for z in cfg['seeds']}:raise ValueError('Duplicate or missing units')
        return mean(r['models'][model][metric] for r in data)
    for case in cfg['cases']:
        big,small=case['pair'].split('_');key=case['pair']+':'+case['dataset']
        for profile,v in cfg['profiles'].items():
            count=len(groups['search',case['pair'],case['dataset'],profile])
            val.append([NAMES[small],'dml_ds' if v['selectable'] else profile,NAMES[big],LABELS[case['dataset']],profile,v['alpha'],v['lambda'],
                        count,case['subjects']*3,scores('search',case,profile,small),
                        '是' if final and final['selection']['selected'][key]==profile else ''])
    test=wb.create_sheet('最终测试对照');test.append(['student','method','teacher','dataset','profile','测试BA(%)','测试Accuracy(%)','完成','应有'])
    differences=wb.create_sheet('最终增益与区间');differences.append(['student','method','teacher','dataset','profile','相对CE百分点','95%CI下限','95%CI上限'])
    for case in cfg['cases']:
        big,small=case['pair'].split('_');key=case['pair']+':'+case['dataset']
        profiles=list(dict.fromkeys(('CE','BASE',final['selection']['selected'][key]))) if final else ['CE','BASE']
        big_ce=scores('final',case,'CE',big);small_ce=scores('final',case,'CE',small)
        test.append([NAMES[big],'none',NAMES[big],LABELS[case['dataset']],'CE',big_ce,scores('final',case,'CE',big,'accuracy'),
                     len(groups['final',case['pair'],case['dataset'],'CE']),case['subjects']*3])
        for c in test[test.max_row]:c.fill=PatternFill('solid',fgColor='FAC090')
        for profile in profiles:
            score=scores('final',case,profile,small)
            label='none' if profile=='CE' else 'dml_ds_base' if profile=='BASE' else 'dml_ds_tuned'
            test.append([NAMES[small],label,NAMES[big],LABELS[case['dataset']],profile,score,scores('final',case,profile,small,'accuracy'),
                         len(groups['final',case['pair'],case['dataset'],profile]),case['subjects']*3])
            if profile=='CE':
                for c in test[test.max_row]:c.fill=PatternFill('solid',fgColor='93CDDD')
            elif score is not None and small_ce is not None and big_ce is not None:
                a,b=score>big_ce,score>small_ce
                color='FFC7CE' if a and b else 'C6EFCE' if a else 'FFF2CC' if b else None
                if color:test.cell(test.max_row,6).fill=PatternFill('solid',fgColor=color)
                peer={(r['job']['subject'],r['job']['seed']):r for r in groups['final',case['pair'],case['dataset'],'CE']}
                data=groups['final',case['pair'],case['dataset'],profile]
                ds=defaultdict(list)
                for r in data:
                    k=(r['job']['subject'],r['job']['seed'])
                    ds[k[0]].append(r['models'][small]['balanced_accuracy']-peer[k]['models'][small]['balanced_accuracy'])
                values=[mean(v) for v in ds.values()];gain=mean(values);half=float(t.ppf(.975,len(values)-1)*stdev(values)/sqrt(len(values)))
                differences.append([NAMES[small],label,NAMES[big],LABELS[case['dataset']],profile,gain,gain-half,gain+half])
                differences.cell(differences.max_row,6).fill=PatternFill('solid',fgColor='C6EFCE' if gain>0 else 'FFC7CE' if gain<0 else 'E7E6E6')
    details=wb.create_sheet('逐被试种子')
    if raw:
        details.append(list(raw[0]))
        for r in raw:details.append(list(r.values()))
        with require_report_output(report/'subject_seed_results.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(raw[0]));writer.writeheader();writer.writerows(raw)
    else:details.append(['状态','等待通过预检后的正式100轮结果'])
    for ws in wb:
        ws.sheet_view.showGridLines=False;ws.freeze_panes='C2'
        for c in ws[1]:c.fill=PatternFill('solid',fgColor='1F4E78');c.font=Font(bold=True,color='FFFFFF')
        ws.row_dimensions[1].height=32
        for row in ws.iter_rows():
            for c in row:
                c.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True)
                if isinstance(c.value,float):c.number_format='0.00'
        for i in range(1,ws.max_column+1):ws.column_dimensions[get_column_letter(i)].width=21
    notes.column_dimensions['B'].width=115
    for row in notes.iter_rows(min_row=2):notes.row_dimensions[row[0].row].height=42;row[1].alignment=Alignment(horizontal='left',wrap_text=True)
    path=require_report_output(report/'DMLDS_九组调参_参数与进度.xlsx');tmp=path.with_name('.nine_report.tmp.xlsx');wb.save(tmp);tmp.replace(path)
    write_json(require_report_output(report/'summary.json'),{'search_completed':sum(len(v) for k,v in groups.items() if k[0]=='search'),
        'search_total':len(jobs),'final_completed':sum(len(v) for k,v in groups.items() if k[0]=='final'),
        'final_total':len(final['jobs']) if final else None,'workbook':str(path),'selection_locked':bool(final)})


if __name__=='__main__':main()
