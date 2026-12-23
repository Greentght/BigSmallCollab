"""Completeness-aware, prediction-verified physiological-head reports."""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key]='1'

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import t
from experiments.bidir import physio_head_kd_protocol as p
from experiments.bidir import fixed_fewshot as f
from experiments.storage import require_report_output,REPORTS_ROOT
from diagnostics.physio_head_kd_lib import VARIANTS


def aggregate(rows,key='accuracy'):
    identities=[(r['subject'],r['seed']) for r in rows]
    if len(set(identities))!=len(identities):raise ValueError('Duplicate subject/seed records')
    if set(identities)!={(s,z) for s in range(9) for z in p.SEEDS}:return None
    return float(np.mean([np.mean([r[key] for r in rows if r['seed']==seed]) for seed in p.SEEDS]))


def paired(a,b):
    if aggregate(a) is None or aggregate(b) is None:return None
    aa={(r['subject'],r['seed']):r['accuracy'] for r in a}
    bb={(r['subject'],r['seed']):r['accuracy'] for r in b}
    delta=np.array([np.mean([aa[s,z]-bb[s,z] for z in p.SEEDS]) for s in range(9)])
    mean=float(delta.mean());half=float(t.ppf(.975,8)*delta.std(ddof=1)/3)
    return dict(delta=mean,ci95_low=mean-half,ci95_high=mean+half,
        wins=int((delta>0).sum()),ties=int((delta==0).sum()),losses=int((delta<0).sum()),
        subjects=9,seeds=list(p.SEEDS),subject_deltas=delta.tolist(),df=8)


def write_csv(name,rows):
    path=require_report_output(p.REPORT/name);path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    if not fields:fields=['status']
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in row.items()})
    tmp.replace(path)


def historical_rows(frozen,pair,ds):
    paths=list(frozen['reporting_sources'])
    all45=next(Path(x) for x in paths if 'all45_nocam_vs_kd_100' in x)
    base=next(c for c in p.read(all45)['cells'] if (c['pair'],c['dataset'])==(pair,ds))
    result={}
    for label,key in (('WCC Default','wcc_no_cam_folded'),('Aux-FC Folded','aux_fc_kd_folded'),('Direct KD','direct_fc_kd_gated')):
        result[label]=[]
        for row in base['rows'][key]:
            record=row['source'];doc=p.historical.verify_record(record)
            with np.load(Path(record['path']).with_name('predictions.npz'),allow_pickle=False) as z:
                student=pair.split('_')[1]
                candidates=([student,'small'] if key=='direct_fc_kd_gated' else
                    [student+'_folded',student+'_reparam'] if key=='wcc_no_cam_folded' else
                    [student+'_folded'])
                pred=next((z[k] for k in candidates if k in z),None)
                if pred is None:raise ValueError('Historical folded prediction missing')
                actual=p.historical.metrics(z['y'],pred)['accuracy']
                if abs(actual-row['accuracy'])>1e-9:raise ValueError('Historical reported accuracy differs from predictions')
            result[label].append(dict(subject=row['subject'],seed=row['seed'],accuracy=actual,source=record))
    # Tuned summary contains aggregate values, not subject rows. Reconstruct
    # the retained ordered prediction records; never invent paired uncertainty.
    from experiments.bidir import wcc_tuned_all45_protocol as tuned
    result['WCC Tuned']=[]
    for s in range(9):
        for seed in p.SEEDS:
            out=tuned.folder(tuned.job(pair,ds,subject=s,seed=seed))
            path=out/'evaluation.json'
            if not path.exists():continue
            doc=p.read(path);student=pair.split('_')[1]
            with np.load(out/'predictions.npz',allow_pickle=False) as z:
                key=next((k for k in (student+'_folded',student+'_reparam') if k in z),None)
                if key is None:raise ValueError('Tuned folded predictions missing')
                accuracy=p.historical.metrics(z['y'],z[key])['accuracy']
            expected=doc['models'][student]['folded']['accuracy']
            if abs(accuracy-expected)>1e-9:raise ValueError('Tuned retained score differs')
            result['WCC Tuned'].append(dict(subject=s,seed=seed,accuracy=accuracy,source=p.historical.source_record(path)))
    return result


def report(frozen,allow_partial=False):
    p.verify_frozen(frozen)
    for path,sha in frozen['reporting_sources'].items():
        if f.sha(path)!=sha:raise ValueError('Historical report changed')
    a_records=[];a_summary=[];a_complete=0
    for ds in p.DATASETS:
        for s in range(9):
            for seed in p.SEEDS:
                out=p.folder('stepA',ds,s,seed)
                if not p.completed(out):continue
                a_complete+=1
                doc=p.read(out/'evaluation.json')
                for row in doc['rows']:
                    flat=dict(dataset=ds,subject=s,seed=seed,teacher=row['teacher'],variant=row['variant'],
                        source=str(out/'evaluation.json'),source_sha256=f.sha(out/'evaluation.json'))
                    for scope in ('test','insample','oof'):
                        flat.update({scope+'_'+key:value for key,value in row[scope].items()})
                    flat.update({key:row[key] for key in ('nuisance_r2','nuisance_max_abs_correlation',
                        'haufe_cos_mubeta','riem_within_correlation','selection_form1','selection_form2')})
                    a_records.append(flat)
        for teacher in p.TEACHERS:
            for variant in VARIANTS:
                rows=[r for r in a_records if (r['dataset'],r['teacher'],r['variant'])==(ds,teacher,variant)]
                keys=['test_accuracy','test_nll','test_ece','insample_accuracy','insample_nll','insample_ece',
                    'insample_entropy','insample_one_hot_collapse_fraction','oof_accuracy','oof_nll','oof_ece',
                    'oof_entropy','oof_one_hot_collapse_fraction','nuisance_r2','nuisance_max_abs_correlation',
                    'haufe_cos_mubeta','riem_within_correlation']
                a_summary.append(dict(dataset=ds,teacher=teacher,variant=variant,completed=len(rows),expected=27,
                                      **{key:aggregate(rows,key) for key in keys}))
    b_records=[];b_summary=[];comparisons=[];cells=[];b_complete=0
    for pair,ds in p.CASES:
        groups={arm:[] for arm in p.ARMS}
        for s in range(9):
            for seed in p.SEEDS:
                out=p.folder('stepB',ds,s,seed,pair)
                for arm in p.ARMS:
                    base=dict(pair=pair,dataset=ds,subject=s,seed=seed,arm=arm)
                    if arm=='student_ce':
                        name=pair.split('_')[1];ref=p.reference(frozen,name,ds,s,seed)
                        p.historical.verify_record(ref)
                        _,y,pred=p.historical.prediction(ref['path'],name)
                        row=dict(base,accuracy=p.historical.metrics(y,pred)['accuracy'],source=ref['path'],
                            main_accuracy=p.historical.metrics(y,pred)['accuracy'],aux_accuracy=None,
                            ce_prediction_mismatches=0,reused=True,wall_seconds=0.)
                    else:
                        armout=out/arm
                        if not p.completed(armout):continue
                        doc=p.read(armout/'evaluation.json');metrics=doc['metrics'];fold=doc['folding']
                        with np.load(armout/'predictions.npz',allow_pickle=False) as z:
                            actual=p.historical.metrics(z['y'],z['folded'])['accuracy']
                        if actual!=metrics['folded']['accuracy']:raise ValueError('New prediction/score mismatch')
                        grad=[x['grad_cosine'] for x in doc['diagnostics'] if x['grad_cosine'] is not None]
                        row=dict(base,accuracy=actual,main_accuracy=metrics['main']['accuracy'],aux_accuracy=metrics['aux']['accuracy'],
                            source=str(armout/'evaluation.json'),source_sha256=f.sha(armout/'evaluation.json'),
                            grad_cosine=float(np.mean(grad)) if grad else None,wall_seconds=doc['wall_seconds'],**fold)
                        b_complete+=1
                    groups[arm].append(row);b_records.append(row)
        for arm,rows in groups.items():
            keys=['accuracy','main_accuracy','aux_accuracy','weight_cosine','rms_ratio','grad_cosine',
                  'max_fold_logit_diff','fold_pred_mismatches','wall_seconds']
            summary=dict(pair=pair,dataset=ds,arm=arm,completed=len(rows),expected=27)
            for key in keys:
                summary[key]=aggregate(rows,key) if rows and all(r.get(key) is not None for r in rows) else None
            b_summary.append(summary)
        refs=historical_rows(frozen,pair,ds)
        refs.update({arm:groups[arm] for arm in p.ARMS[:3]})
        cell_comparisons=[]
        for arm in p.ARMS[1:]:
            for control,rows in refs.items():
                d=paired(groups[arm],rows)
                row=dict(pair=pair,dataset=ds,arm=arm,reference=control,complete=d is not None,
                         **(d or dict(delta=None,ci95_low=None,ci95_high=None,wins=None,ties=None,losses=None)))
                comparisons.append(row);cell_comparisons.append(row)
        for a,b in (('form1_oof_folded','form1_insample_folded'),('form2_oof_folded','form2_insample_folded'),
                    ('form1_oof_folded','form2_oof_folded'),('form1_insample_folded','form2_insample_folded')):
            d=paired(groups[a],groups[b])
            comparisons.append(dict(pair=pair,dataset=ds,arm=a,reference=b,complete=d is not None,
                **(d or dict(delta=None,ci95_low=None,ci95_high=None,wins=None,ties=None,losses=None))))
        complete=all(len(rows)==27 for rows in groups.values())
        decisions={}
        for arm in ('form1_oof_folded','form2_oof_folded'):
            primary=[r for r in cell_comparisons if r['arm']==arm and r['reference'] in p.ARMS[:3]]
            decisions[arm]=('pending' if not complete else 'retain_supported' if all(r['ci95_low']>0 for r in primary)
                else 'remove_supported' if any(r['ci95_high']<0 for r in primary) else 'inconclusive')
        cells.append(dict(pair=pair,dataset=ds,complete=complete,decisions=decisions,rows=groups,historical=refs))
    complete=a_complete==54 and b_complete==972
    if not complete and not allow_partial:raise ValueError(f'Incomplete: Step A {a_complete}/54; Step B {b_complete}/972')
    teacher_ce=[]
    for ds in p.DATASETS:
        path=REPORTS_ROOT/'physio_projection_audit_v1'/ds/'summary.json'
        doc=p.read(path)
        teacher_ce += [dict(dataset=ds,teacher=r['model'],accuracy=r['base_acc_pct'],source=str(path),source_sha256=f.sha(path))
                       for r in doc['haufe'] if r['model'] in p.BLOCKS]
    gates=dict(unit_tests=p.read(p.ROOT/'unit_tests.json') if (p.ROOT/'unit_tests.json').exists() else None,
        zero_kd=p.read(p.ROOT/'parity_gate.json') if (p.ROOT/'parity_gate.json').exists() else None,
        completed_folding_runs=b_complete,
        max_fold_logit_diff=max([r.get('max_fold_logit_diff',0) for r in b_records],default=0),
        total_fold_pred_mismatches=sum(r.get('fold_pred_mismatches',0) for r in b_records))
    result=dict(complete=complete,stepA_completed=a_complete,stepA_expected=54,stepB_completed=b_complete,stepB_expected=972,
        seeds=list(p.SEEDS),subjects=list(range(9)),aggregation='Equal subjects within seed, then equal seeds. Paired deltas average seeds within subject first; unadjusted two-sided t95 CI, df=8.',
        metric='Accuracy (%)',ece_scale='0..1',stepA_summary=a_summary,stepA_records=a_records,teacher_ce_reference=teacher_ce,
        stepB_summary=b_summary,cells=cells,paired_deltas=comparisons,gates=gates,frozen_sha256=f.digest(frozen),
        form2_caveat='Fold-local PCA/CSP coordinates vary; OOF logits use fold-local readouts. Coordinate variation can confound feature-target OOF/in-sample comparisons. Nested OOF head-family selection can also differ from the full-fit family; this is a comparison of honestly selected fitting pipelines, not a fixed-parameter-only change.',
        limitations=['No causal temporal localization claim','Historical references use different fine-tuned teachers/recipes',
                      'Unadjusted multiple comparisons','Form-2 fold coordinate variation','Optional Form-2 residual subspace not run'])
    f.write_json(require_report_output(p.REPORT/'summary.json'),result)
    write_csv('stepA_teacher_summary.csv',a_summary);write_csv('stepB_distill_summary.csv',b_summary)
    write_csv('stepB_paired_deltas.csv',comparisons)
    def number(value):return '' if value is None else f'{value:.2f}'
    lines=['# physio_head_kd_v1','',f'Completion: Step A {a_complete}/54 subject-seed audits; Step B {b_complete}/972 KD runs. Complete={complete}.',
        '',result['aggregation'],'','All feature extraction and targets are external; no teacher fine-tuning. Test data enter final evaluation and marked post-hoc diagnostics only.',
        '', '## Step A: frozen shallow head audit','',
        '| Dataset | Teacher | Head | n/27 | Test Acc % | Test NLL | ECE | Train Acc % | OOF Acc % | OOF NLL | Nuisance R² | Riem within r |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in a_summary:
        lines.append('| '+' | '.join([row['dataset'],row['teacher'],row['variant'],str(row['completed'])]+[
            number(row[k]) for k in ('test_accuracy','test_nll','test_ece','insample_accuracy','oof_accuracy','oof_nll','nuisance_r2','riem_within_correlation')])+' |')
    lines+=['','Fine-tuned Teacher CE references (read-only, separate from frozen teachers):','',
            '| Dataset | Teacher | Teacher CE Acc % |','|---|---|---:|']
    for r in teacher_ce:lines.append(f'| {r["dataset"]} | {r["teacher"]} | {r["accuracy"]:.2f} |')
    lines+=['','Inner in-sample/OOF NLL, ECE, entropy and one-hot collapse fractions are in the Step A CSV/JSON. OOF family/regularization decisions are retained per fold externally.',
        '', '## Step B: six decisive cells','',
        '| Dataset | Pair | Arm | n/27 | Main Acc % | Aux Acc % | Folded Acc % | W cosine | RMS aux/main | Grad cosine | Fold error |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in b_summary:
        lines.append('| '+' | '.join([row['dataset'],row['pair'],row['arm'],str(row['completed'])]+[
            number(row[k]) for k in ('main_accuracy','aux_accuracy','accuracy','weight_cosine','rms_ratio','grad_cosine')]+[
                '' if row['max_fold_logit_diff'] is None else f'{row["max_fold_logit_diff"]:.3g}'])+' |')
    lines+=['','## Paired comparisons: OOF versus in-sample, Form 1 versus Form 2, and falsification controls','',
        '| Dataset / pair | Arm minus reference | Delta pp | t95 CI | W/T/L |','|---|---|---:|---|---|']
    for r in comparisons:
        ci='' if not r['complete'] else f'[{r["ci95_low"]:.2f}, {r["ci95_high"]:.2f}]'
        wtl='' if not r['complete'] else f'{r["wins"]}/{r["ties"]}/{r["losses"]}'
        lines.append(f'| {r["dataset"]} / {r["pair"]} | {r["arm"]} − {r["reference"]} | {number(r["delta"])} | {ci} | {wtl} |')
    lines+=['','## Parity and folding gates','',json.dumps(gates,indent=2),
        '', '## Scientific verdict','',
        'Pending: incomplete cells have no aggregate score or scientific verdict.' if not complete else
        'Decisions below follow the predeclared criterion: a positive lower CI bound against Student CE and both falsification controls supports retention; an upper bound below zero supports removal; otherwise evidence is inconclusive.', '']
    for cell in cells:lines.append(f'- {cell["dataset"]} / {cell["pair"]}: '+json.dumps(cell['decisions']))
    lines+=['',result['form2_caveat'],'','Nuisance correlations, Haufe maps and gradient cosines describe possible mechanisms; they do not establish causality. Random-init and no-FM/no-physiology controls are required to separate architecture, label supervision and pretraining. Historical WCC/Aux-FC/direct KD are performance comparisons, not matched single-module causal controls.',
        '', 'Compute cost is retained per run and as mean seconds in the Step B CSV. Unit tests measure equal native/folded profiler FLOPs. Every runtime folding check requires zero additional inference parameters/hooks and <1e-4 error with zero mismatches.',
        '', 'Design and selection rules: `docs/physio_head_kd_v1.md`. Source/run hashes and all subject/seed differences are in `summary.json`; external target records retain nested fitting and selected-head identities.','']
    path=require_report_output(p.REPORT/'report.md');path.write_text('\n'.join(lines))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--allow-partial',action='store_true')
    args=parser.parse_args();result=report(p.read(p.ROOT/'frozen.json'),args.allow_partial)
    print({k:result[k] for k in ('complete','stepA_completed','stepB_completed')})


if __name__=='__main__':main()
