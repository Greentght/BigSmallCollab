"""Strict complete-arm summaries, matched baseline reuse and paired uncertainty."""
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
from experiments.bidir import ct_attn_ab_protocol as p
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.report_all45_nocam_vs_kd import aggregate, paired, _atomic_text

BASELINES = ('teacher_ce','student_ce','direct_fc_kd_gated','aux_fc_kd_folded','wcc_no_cam_folded')


def _row(subject,seed,path,endpoint,**extra):
    with np.load(Path(path).with_name('predictions.npz'),allow_pickle=False) as z:
        return dict(subject=subject,seed=seed,**p.metrics(z['y'],z[endpoint]),source=p.source_record(path),endpoint=endpoint,**extra)


def summarize(rows):
    score = aggregate(rows,9)
    if score is None:
        return None
    return dict(**score,seed_means={str(seed):{m:float(np.mean([r[m] for r in rows if r['seed']==seed])) for m in score} for seed in p.SEEDS},
                seed_std={m:float(np.std([np.mean([r[m] for r in rows if r['seed']==s]) for s in p.SEEDS],ddof=1)) for m in score})


def report(frozen,allow_partial=False):
    p.verify_frozen(frozen)
    cells,complete_jobs = [],0
    for pair,ds in p.CASES:
        teacher,student = pair.split('_')
        rows = {name:[] for name in BASELINES}
        counts = {arm:0 for arm in p.ARMS}
        for arm in p.ARMS:
            for endpoint in ('main','aux','avg_head') + (('folded',) if arm.startswith('route_a') else ()):
                rows[arm+'_'+endpoint] = []
        for subject in range(9):
            for seed in p.SEEDS:
                refs = frozen['references'][p.ref_key(pair,ds,subject,seed)]
                for label,name in (('teacher_ce',teacher),('student_ce',student)):
                    ref = refs['ce'][name]; p.verify_record(ref)
                    u,y,pred = p.prediction(ref['path'],name)
                    rows[label].append(dict(subject=subject,seed=seed,**p.metrics(y,pred),source=p.source_record(ref['path'])))
                for label,ref in refs['baselines'].items():
                    p.verify_record(ref)
                    rows[label].append(_row(subject,seed,ref['path'],ref['endpoint']))
                for arm in p.ARMS:
                    spec = p.job(pair,ds,arm,subject,seed)
                    if not p.validate_job(frozen,spec):
                        continue
                    counts[arm] += 1; complete_jobs += 1
                    path = p.folder(spec)/'evaluation.json'; doc = p.read(path)
                    for endpoint in ('main','aux','avg_head') + (('folded',) if arm.startswith('route_a') else ()):
                        key = student if endpoint=='main' else student+'_'+endpoint
                        rows[arm+'_'+endpoint].append(_row(subject,seed,path,key,
                            agreement=doc['models'][student]['agree'],wall_seconds=doc['wall_seconds'],
                            architecture=doc['architecture'],temporal_statistics=doc['temporal_statistics']))
        scores = {key:summarize(value) for key,value in rows.items()}
        contrasts,decisions = {},{}
        for route,endpoint in (('a','folded'),('b','main'),('b','avg_head')):
            key = f'route_{route}_real_{endpoint}'
            targets = ('student_ce','wcc_no_cam_folded','direct_fc_kd_gated','aux_fc_kd_folded',
                       f'route_{route}_uniform_{endpoint}',f'route_{route}_shuffled_{endpoint}')
            comparisons = {}
            for target in targets:
                name = key+'_vs_'+target
                contrasts[name] = {m:paired(rows[key],rows[target],9,m) for m in ('accuracy','balanced_accuracy')}
                comparisons[target] = contrasts[name]['accuracy']
            required = [comparisons[name] for name in ('student_ce','wcc_no_cam_folded',f'route_{route}_uniform_{endpoint}',f'route_{route}_shuffled_{endpoint}')]
            decision = 'pending' if any(v is None for v in required) else ('retain' if all(v['ci95'][0]>0 for v in required) else 'remove' if any(v['ci95'][1]<0 for v in required) else 'inconclusive')
            decisions[key] = dict(decision=decision,criterion='Paired accuracy CIs vs CE, no_cam, uniform and shuffled; other baselines contextual')
        diagnostics = {}
        for key,value in rows.items():
            if not key.startswith('route_') or scores[key] is None:
                continue
            first = value[0]['architecture']
            diagnostics[key] = dict(main_aux_agree=float(np.mean([r['agreement'] for r in value])),
                wall_seconds_mean=float(np.mean([r['wall_seconds'] for r in value])),wall_seconds_total=float(sum(r['wall_seconds'] for r in value)),
                extra_parameters=0 if key.endswith('_main') or key.endswith('_folded') else first['avg_head_extra_parameters'],
                extra_inference_flops=0 if key.endswith('_main') or key.endswith('_folded') else first['avg_head_extra_inference_flops'],
                cost_note=first['flop_convention']+'; aux endpoint cost conservatively includes ensemble operations',
                temporal_statistics=None if value[0]['temporal_statistics'] is None else {
                    stat:float(np.mean([r['temporal_statistics'][stat] for r in value]))
                    for stat in ('negative_fraction','positive_fraction','zero_fraction','mean','std','temporal_std_mean','min','max')})
        cells.append(dict(pair=pair,dataset=ds,completed_per_arm=counts,scores=scores,diagnostics=diagnostics,paired_subject_deltas=contrasts,decisions=decisions,rows=rows))
    if not allow_partial:
        if complete_jobs!=486 or not all(p.validate_job(frozen,s) for s in p.parity_jobs()):
            raise ValueError('Final report requires 486 jobs and all six parity gates')
        retained = list(p.ROOT.rglob('*.pt')) + list(p.ROOT.rglob('*.pt.tmp'))
        if retained:
            raise ValueError('Completed attention experiment retains trained states: '+str(retained))
    result = dict(complete_jobs=complete_jobs,total_jobs=486,real_complete_jobs=sum(c['completed_per_arm'][a] for c in cells for a in p.ARMS[:2]),
        allow_partial=allow_partial,updated_unix=time.time(),frozen_sha256=p.frozen_hash(frozen),decision=p.DECISION,cells=cells,
        aggregation='Accuracy and Balanced Accuracy (%) separately: mean over nine subjects within each seed, then equal mean of seeds 666/667/668. Blank until all 27 jobs for an arm. Paired deltas average seeds within subject before t 95% CI; multiplicity unadjusted.',
        inference='A: alpha=.5 literal native folding, zero extra parameters/FLOPs. B Main: head discarded, zero extra parameters/FLOPs. B Avg heads: dynamic head retained; per-job extra costs recorded.',
        teacher='Every completed job: exact ordered predictions equal retained teacher CE, delta=0.00 percentage points.',
        interpretation='Selected litmus cells are based on historical test observations. Controls distinguish teacher information from generic KD regularization; scores alone do not prove cancellation, temporal localization, or peer-specific transfer. Observed concurrent wall time is not controlled efficiency evidence.')
    p.REPORT.mkdir(parents=True,exist_ok=True)
    f.write_json(p.REPORT/'summary.json',result)
    buf = io.StringIO()
    fields = ['pair','dataset','method','completed','expected','accuracy','balanced_accuracy','main_aux_agree','extra_parameters','extra_inference_flops','wall_seconds_mean','A_negative_fraction','A_std','A_temporal_std_mean']
    writer = csv.DictWriter(buf,fieldnames=fields); writer.writeheader()
    lines = ['# Route A / B C × T attention experiment','',f'Completed {complete_jobs}/486; real {result["real_complete_jobs"]}/162. Six zero-KD gates precede training.','',result['aggregation'],'',result['inference'],'',result['teacher'],'',p.DECISION,'',result['interpretation'],'',
             '| Pair / dataset | Endpoint | Jobs | Acc (%) | BAcc (%) | Agree (%) | Extra params | Extra FLOPs/trial |','|---|---|---:|---:|---:|---:|---:|---:|']
    for cell in cells:
        for key,score in cell['scores'].items():
            n = len(cell['rows'][key]); diag = cell['diagnostics'].get(key,{})
            row = dict(pair=cell['pair'],dataset=cell['dataset'],method=key,completed=n,expected=27)
            if score:
                row.update({m:f'{score[m]:.2f}' for m in ('accuracy','balanced_accuracy')})
                for name in ('main_aux_agree','extra_parameters','extra_inference_flops','wall_seconds_mean'):
                    if name in diag:
                        row[name] = f'{diag[name]:.2f}' if name in ('main_aux_agree','wall_seconds_mean') else diag[name]
                stats = diag.get('temporal_statistics')
                if stats:
                    for name in ('negative_fraction','std','temporal_std_mean'):
                        row['A_'+name] = f'{stats[name]:.6f}'
            writer.writerow(row)
            lines.append('| '+cell['pair']+' / '+cell['dataset']+' | '+key+f' | {n}/27 | '+' | '.join(str(row.get(k,'')) for k in ('accuracy','balanced_accuracy','main_aux_agree','extra_parameters','extra_inference_flops'))+' |')
        lines += ['']
    lines += ['## Paired subject accuracy differences','', '| Cell | Contrast | Delta (pp) | 95% CI | positive/zero/negative |','|---|---|---:|---|---|']
    for c in cells:
        for label,both in c['paired_subject_deltas'].items():
            d = both['accuracy']
            if d:
                lines.append(f'| {c["pair"]}/{c["dataset"]} | {label} | {d["mean"]:.2f} | [{d["ci95"][0]:.2f}, {d["ci95"][1]:.2f}] | {d["positive"]}/{d["zero"]}/{d["negative"]} |')
        lines += ['',str(c['decisions']),'']
    lines += ['Full ordered prediction provenance, seed variability, paired BAcc uncertainty, signed A statistics and observed compute costs are in summary.json. All baseline values are read from retained predictions; no baseline jobs are submitted.','']
    _atomic_text(p.REPORT/'summary.csv',buf.getvalue())
    _atomic_text(p.REPORT/'report.md','\n'.join(lines))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-partial',action='store_true')
    args = parser.parse_args()
    result = report(p.read(p.ROOT/'frozen.json'),args.allow_partial)
    print({k:result[k] for k in ('complete_jobs','real_complete_jobs','total_jobs')})


if __name__=='__main__':
    main()
