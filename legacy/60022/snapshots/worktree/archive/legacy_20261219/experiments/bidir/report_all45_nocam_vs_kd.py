"""Prediction-derived full/partial 45-cell reports, matched subject contrasts."""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'
import argparse
import csv
import io
import time
from pathlib import Path
import numpy as np
from scipy.stats import t
from experiments.bidir import all45_nocam_vs_kd_protocol as p
from experiments.bidir import fixed_fewshot as f
from experiments.storage import require_report_output

LABELS = {'teacher_ce':'Teacher CE','student_ce':'Student CE','direct_fc_kd_gated':'Direct fc KD','aux_fc_kd_folded':'Aux-FC Folded','aux_main':'Aux Main','aux_head':'aux_fc','aux_agree':'Aux agree','wcc_no_cam_folded':'WCC no_cam Folded','wcc_main':'WCC Main','wcc_head':'s_cam','wcc_agree':'WCC agree'}
CONTRASTS = (('wcc_no_cam_folded','student_ce'),('wcc_no_cam_folded','direct_fc_kd_gated'),('wcc_no_cam_folded','aux_fc_kd_folded'),('aux_fc_kd_folded','student_ce'),('aux_fc_kd_folded','direct_fc_kd_gated'),('direct_fc_kd_gated','student_ce'))


def aggregate(rows,subjects):
    expected = {(s,z) for s in range(subjects) for z in p.SEEDS}
    keys = [(r['subject'],r['seed']) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate subject/seed record')
    if set(keys) != expected:
        return None
    return {metric:float(np.mean([np.mean([r[metric] for r in rows if r['seed']==z]) for z in p.SEEDS])) for metric in ('accuracy','balanced_accuracy')}


def paired(rows_a,rows_b,subjects,metric):
    if aggregate(rows_a,subjects) is None or aggregate(rows_b,subjects) is None:
        return None
    a = {(r['subject'],r['seed']):r[metric] for r in rows_a}
    b = {(r['subject'],r['seed']):r[metric] for r in rows_b}
    values = [float(np.mean([a[s,z]-b[s,z] for z in p.SEEDS])) for s in range(subjects)]
    mean = float(np.mean(values))
    half = float(t.ppf(.975,subjects-1)*np.std(values,ddof=1)/np.sqrt(subjects))
    return dict(mean=mean,ci95=[mean-half,mean+half],positive=sum(x>0 for x in values),zero=sum(x==0 for x in values),negative=sum(x<0 for x in values),subjects=subjects,subject_deltas=values)


def _atomic_text(path,content):
    path = require_report_output(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(content)
    temp.replace(path)


def _method_row(frozen,spec):
    record = p.reuse_record(frozen,spec)
    path = Path(record['path']) if record else p.folder(spec)/'evaluation.json'
    doc = p.verify_record(record) if record else p.read(path)
    student = spec['pair'].split('_')[1]
    u,y,main = p.prediction(path,student)
    result = dict(subject=spec['subject'],seed=spec['seed'],source=p.source_record(path),wall_seconds=doc['wall_seconds'])
    result['main'] = p.metrics(y,main)
    if spec['arm'] == 'direct_fc_kd_gated':
        result.update(result['main'])
        return result
    with np.load(path.with_name('predictions.npz'),allow_pickle=False) as z:
        if record and spec['arm']=='wcc_no_cam_folded':
            aux,folded = z[student+'_cam_aux'],z[student+'_reparam']
        elif record:
            aux,folded = z[student+'_aux_fc'],z[student+'_folded']
        else:
            aux,folded = z[student+'_aux'],z[student+'_folded']
    result.update(p.metrics(y,folded))
    result.update(aux=p.metrics(y,aux),agree=float((main==aux).mean()*100),folding=doc['reparameterization'])
    return result


def _rollup(cells):
    # Only fully matched cells enter cross-arm rollups; partial jobs never count.
    complete = [c for c in cells if c['complete']]
    values = {}
    for metric in ('accuracy','balanced_accuracy'):
        values[metric] = dict(cells=len(complete),means={k:(float(np.mean([c['scores'][k][metric] for c in complete])) if complete else None) for k in LABELS if not k.endswith('agree')},comparisons={})
        for a,b in CONTRASTS:
            delta = [c['scores'][a][metric]-c['scores'][b][metric] for c in complete]
            values[metric]['comparisons'][a+'_vs_'+b] = dict(mean_delta=float(np.mean(delta)) if delta else None,win=sum(x>0 for x in delta),tie=sum(x==0 for x in delta),loss=sum(x<0 for x in delta))
    return values


def report(frozen,allow_partial=False):
    p.verify_frozen(frozen, allow_historical=True)
    cells = []
    complete_jobs = reused_jobs = 0
    for pair,ds in p.CASES:
        teacher,student = pair.split('_')
        n = p.DATASETS[ds]
        rows = {k:[] for k in LABELS if not k.endswith('agree')}
        arm_rows = {arm:[] for arm in p.ARMS}
        for subject in range(n):
            for seed in p.SEEDS:
                refs = frozen['references'][p.ref_key(pair,ds,subject,seed)]['ce']
                for label,name in (('teacher_ce',teacher),('student_ce',student)):
                    p.verify_record(refs[name])
                    _,y,pred = p.prediction(refs[name]['path'],name)
                    rows[label].append(dict(subject=subject,seed=seed,**p.metrics(y,pred),source=p.source_record(refs[name]['path'])))
                for arm in p.ARMS:
                    spec = p.job(pair,ds,arm,subject,seed)
                    if not p.validate_job(frozen,spec):
                        continue
                    complete_jobs += 1
                    reused_jobs += int(p.reuse_record(frozen,spec) is not None)
                    row = _method_row(frozen,spec)
                    rows[arm].append(row)
                    arm_rows[arm].append(row)
                    prefix = 'wcc' if arm=='wcc_no_cam_folded' else 'aux'
                    if arm != 'direct_fc_kd_gated':
                        for suffix,key in (('main','main'),('head','aux')):
                            rows[prefix+'_'+suffix].append(dict(subject=subject,seed=seed,**row[key]))
        scores = {key:aggregate(value,n) for key,value in rows.items()}
        for arm,prefix in (('wcc_no_cam_folded','wcc'),('aux_fc_kd_folded','aux')):
            scores[prefix+'_agree'] = float(np.mean([np.mean([r['agree'] for r in arm_rows[arm] if r['seed']==z]) for z in p.SEEDS])) if scores[arm] else None
        deltas = {metric:{a+'_vs_'+b:paired(rows[a],rows[b],n,metric) for a,b in CONTRASTS} for metric in ('accuracy','balanced_accuracy')}
        cells.append(dict(pair=pair,teacher=teacher,student=student,dataset=ds,expected_per_arm=n*3,completed_per_arm={k:len(v) for k,v in arm_rows.items()},complete=all(scores[k] is not None for k in p.ARMS),scores=scores,paired_subject_deltas=deltas,rows=rows))
    if not allow_partial and (complete_jobs!=3807 or reused_jobs!=243 or not all(c['complete'] for c in cells)):
        raise ValueError(f'Full report prohibited: {complete_jobs}/3807 completed')
    rollups = dict(overall=_rollup(cells),by_student={f.NAMES[s]:_rollup([c for c in cells if c['student']==s]) for s in p.STUDENTS},by_teacher={f.NAMES[t]:_rollup([c for c in cells if c['teacher']==t]) for t in p.TEACHERS},by_dataset={ds:_rollup([c for c in cells if c['dataset']==ds]) for ds in p.DATASETS})
    result = dict(updated_unix=time.time(),complete_cells=sum(c['complete'] for c in cells),total_cells=45,complete_jobs=complete_jobs,total_jobs=3807,reused_jobs=reused_jobs,new_complete_jobs=complete_jobs-reused_jobs,new_total_jobs=3564,allow_partial=allow_partial,frozen_sha256=p.frozen_hash(frozen),aggregation='Accuracy and Balanced Accuracy (%): equal subject mean within seed, equal mean of seeds 666/667/668; paired differences average seeds per subject before t-CI. Agreement is percent native/aux argmax agreement.',decision=p.DECISION,adfcnn_equivalence=frozen['adfcnn_equivalence'],compute='Per-job wall_seconds include model/data initialization, training and evaluation; concurrent GPU contention means these are observed costs, not controlled efficiency estimates. See retained rows.',cells=cells,rollups=rollups)
    p.REPORT.mkdir(parents=True,exist_ok=True)
    f.write_json(require_report_output(p.REPORT/'summary.json'),result)
    output = io.StringIO()
    fields = ['teacher','student','dataset','complete']+[k+'_'+metric for metric in ('accuracy','balanced_accuracy') for k in LABELS if not k.endswith('agree')]+['aux_agree','wcc_agree']
    for metric in ('accuracy','balanced_accuracy'):
        for a,b in CONTRASTS:
            fields += [f'{a}_vs_{b}_{metric}_{k}' for k in ('delta','ci95_low','ci95_high','pos','zero','neg')]
    writer = csv.DictWriter(output,fieldnames=fields)
    writer.writeheader()
    for cell in cells:
        row = {k:cell[k] for k in ('teacher','student','dataset','complete')}
        for k,score in cell['scores'].items():
            if k.endswith('agree'):
                row[k] = '' if score is None else f'{score:.2f}'
            else:
                for metric in ('accuracy','balanced_accuracy'):
                    row[k+'_'+metric] = '' if score is None else f'{score[metric]:.2f}'
        for metric in ('accuracy','balanced_accuracy'):
            for contrast,d in cell['paired_subject_deltas'][metric].items():
                if d:
                    for k,v in zip(('delta','ci95_low','ci95_high','pos','zero','neg'),(d['mean'],*d['ci95'],d['positive'],d['zero'],d['negative'])):
                        row[contrast+'_'+metric+'_'+k] = f'{v:.2f}' if k in ('delta','ci95_low','ci95_high') else v
        writer.writerow(row)
    _atomic_text(p.REPORT/'summary.csv',output.getvalue())
    lines = ['# Full 45-cell: WCC no_cam vs Aux-FC folded vs Direct fc KD','',f'Complete cells: {result["complete_cells"]}/45. New jobs: {result["new_complete_jobs"]}/3564. Reused jobs: {reused_jobs}/243.','',result['aggregation'],'',p.DECISION,'',frozen['adfcnn_equivalence'],'','Blank = incomplete/unavailable; no partial subject/seed average. Reused historical runs keep their original identities. CE references are never retrained. Teacher predictions must exactly equal frozen CE in every job.','']
    for metric,title in (('accuracy','Accuracy (%)'),('balanced_accuracy','Balanced Accuracy (%)')):
        lines += ['## '+title,'','| Teacher / Student / Dataset | '+' | '.join(LABELS.values())+' |','|---|'+'---:|'*len(LABELS)]
        for cell in cells:
            values = []
            for k in LABELS:
                value = cell['scores'][k]
                number = value if k.endswith('agree') else (None if value is None else value[metric])
                values.append('' if number is None else f'{number:.2f}')
            lines.append('| '+f'{f.NAMES[cell["teacher"]]} / {f.NAMES[cell["student"]]} / {cell["dataset"]}'+' | '+' | '.join(values)+' |')
        lines += ['','## Paired subject deltas: '+title,'','| Cell | Contrast | Delta (pp) | 95% CI | pos/zero/neg |','|---|---|---:|---|---|']
        for cell in cells:
            for contrast,d in cell['paired_subject_deltas'][metric].items():
                numbers = f'{d["mean"]:.2f} | [{d["ci95"][0]:.2f}, {d["ci95"][1]:.2f}] | {d["positive"]}/{d["zero"]}/{d["negative"]}' if d else ' | | '
                lines.append(f'| {cell["pair"]} / {cell["dataset"]} | {contrast} | {numbers} |')
        lines += ['','## Matched cell means: '+title,'','| Group | Complete cells | Teacher CE | Student CE | Direct | Aux Folded | WCC Folded |','|---|---:|---:|---:|---:|---:|---:|']
        groups = [('Overall',rollups['overall'])]+[(kind+': '+name,data) for kind in ('by_student','by_teacher','by_dataset') for name,data in rollups[kind].items()]
        for label,data in groups:
            block = data[metric]
            values = [block['means'][k] for k in ('teacher_ce','student_ce','direct_fc_kd_gated','aux_fc_kd_folded','wcc_no_cam_folded')]
            lines.append(f'| {label} | {block["cells"]} | '+' | '.join('' if x is None else f'{x:.2f}' for x in values)+' |')
        lines += ['','| Overall cell contrast | Mean delta (pp) | win/tie/loss |','|---|---:|---|']
        for contrast,d in rollups['overall'][metric]['comparisons'].items():
            mean = '' if d['mean_delta'] is None else f'{d["mean_delta"]:.2f}'
            lines.append(f'| {contrast} | {mean} | {d["win"]}/{d["tie"]}/{d["loss"]} |')
        lines.append('')
    lines += ['Observed wall time and per-subject/seed scores, folding checks, source hashes and uncertainty are retained in summary.json. These are fixed performance comparisons; temporal localization and a collaboration mechanism are not established by a positive score alone.','']
    _atomic_text(p.REPORT/'report.md','\n'.join(lines))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-partial',action='store_true')
    args = parser.parse_args()
    result = report(p.read(p.ROOT/'frozen.json'),args.allow_partial)
    print({k:result[k] for k in ('complete_cells','complete_jobs','new_complete_jobs')})


if __name__ == '__main__':
    main()
