"""Final-only prediction-audited direct-fc KD comparisons, in real results/."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'

import csv
import json
import time
import numpy as np
from experiments.bidir import aux_fc_kd_folded_protocol as p
from experiments.bidir import fixed_fewshot as f
from experiments.storage import require_report_output

METRICS = ('accuracy', 'balanced_accuracy')
T_CRIT = 2.306004
A4 = 'Aux-FC KD Folded (T=4.0)'
A2 = 'Aux-FC KD Folded (T=2.0)'
T4 = 'WCC-KD no_cam Folded (T=4.0)'
T2 = 'WCC-KD no_cam Folded (T=2.0)'
V1 = 'WCC-KD v1 Folded'
DIAGNOSTICS = ('kd_loss', 'mean_gate', 'grad_cosine', 'kd_to_main_ratio', 'effective_weight')


def require_grid(rows):
    expected = {(s, z) for s in range(9) for z in p.SEEDS}
    if len(rows) != 27 or {(r['subject'], r['seed']) for r in rows} != expected:
        raise ValueError('Complete unique 9-subject x 3-seed grid required')


def aggregate(rows):
    require_grid(rows)
    fields = METRICS + ('teacher_accuracy', 'teacher_balanced_accuracy')
    if all('main_aux_agree' in r for r in rows):
        fields += ('main_aux_agree',)
    per_seed = {str(z): {k:float(np.mean([r[k] for r in rows if r['seed'] == z])) for k in fields} for z in p.SEEDS}
    per_subject = {str(s): {k:float(np.mean([r[k] for r in rows if r['subject'] == s])) for k in fields} for s in range(9)}
    return dict(aggregate={k:float(np.mean([per_seed[str(z)][k] for z in p.SEEDS])) for k in fields},
                per_seed=per_seed, per_subject=per_subject, rows=rows)


def paired(left, right, metric):
    require_grid(left)
    require_grid(right)
    a = {(r['subject'], r['seed']):r[metric] for r in left}
    b = {(r['subject'], r['seed']):r[metric] for r in right}
    deltas = [float(np.mean([a[s,z]-b[s,z] for z in p.SEEDS])) for s in range(9)]
    mean = float(np.mean(deltas))
    se = float(np.std(deltas, ddof=1) / np.sqrt(9))
    ci = [mean - T_CRIT*se, mean + T_CRIT*se]
    return dict(metric=metric, delta=mean, subject_deltas=deltas, df=8, t_crit=T_CRIT,
                ci95=ci, pos=sum(v>0 for v in deltas), zero=sum(v==0 for v in deltas),
                neg=sum(v<0 for v in deltas),
                verdict='improvement' if ci[0]>0 else 'degradation' if ci[1]<0 else 'inconclusive')


def direct_label(arm):
    return {'direct_fc_kd_classic':'Direct fc KD (classic T=4.0)',
            'direct_fc_kd_gated':'Direct fc KD (gated T=4.0)',
            'direct_fc_kd_gated_t2':'Direct fc KD (gated T=2.0)'}[arm]


def comparisons(groups, pair):
    stats = {}
    for aux,wcc in [(A4,T4)] + ([(A2,T2)] if pair=='cbramod_ifnet' else []):
        temp = '2.0' if aux==A2 else '4.0'
        direct = f'Direct fc KD (gated T={temp})'
        contrasts = [(aux,'CE'), (wcc,aux), (wcc+' Standalone s_cam',aux+' Standalone aux_fc')]
        if direct in groups:
            contrasts.append((aux,direct))
        if aux==A4 and 'Direct fc KD (classic T=4.0)' in groups:
            contrasts.append((aux,'Direct fc KD (classic T=4.0)'))
        for left,right in contrasts:
            for metric in METRICS:
                stats[f'{left} vs {right} / {metric}'] = dict(
                    paired(groups[left],groups[right],metric),method=left,reference=right)
        stats[f'{wcc} vs {aux} / main_aux_agree'] = dict(
            paired(groups[wcc],groups[aux],'main_aux_agree'),method=wcc,reference=aux)
    return stats


def load_groups(frozen, pair, ds):
    groups, documents = {}, {}
    teacher, student = pair.split('_')
    for subject in range(9):
        for seed in p.SEEDS:
            refs = frozen['references'][p.ref_key(pair,ds,subject,seed)]
            tref = refs['ce'][teacher]
            _,ty,tp = p.prediction(tref['path'],teacher)
            teacher_metrics = p.metrics(ty,tp)

            def row(label, source, head, auxiliary_head=None):
                _,y,pred = p.prediction(source['path'],head)
                values = dict(subject=subject,seed=seed,**p.metrics(y,pred),
                    **{'teacher_'+k:v for k,v in teacher_metrics.items()},source=source,
                    prediction_head=head,teacher_source=tref)
                if auxiliary_head:
                    main = p.prediction(source['path'],student)[2]
                    aux = p.prediction(source['path'],auxiliary_head)[2]
                    values['main_aux_agree'] = float((main==aux).mean()*100)
                groups.setdefault(label,[]).append(values)

            row('CE',refs['ce'][student],student)
            for key,label in [('cam_control','CE+CAM Folded'),('wcc_v1',V1),
                              ('no_cam_t4',T4),('no_cam_t2',T2)]:
                if key not in refs: continue
                aux = student+'_cam_aux'
                row(label,refs[key],student+('_avg_head' if key=='wcc_v1' else '_reparam'),aux)
                row(label+' Main',refs[key],student,aux)
                row(label+' Standalone s_cam',refs[key],aux,aux)
            for key in ('direct_fc_kd_classic','direct_fc_kd_gated','direct_fc_kd_gated_t2'):
                if key in refs:
                    p.verify_record(refs[key])
                    row(direct_label(key),refs[key],student)
            for arm in p.arms_for(pair):
                spec = p.job(pair,ds,arm,subject,seed)
                doc = p.validate_result(frozen,spec)
                source = p.source_record(p.folder(spec)/'evaluation.json')
                label = A2 if arm.endswith('t2') else A4
                row(label,source,student+'_folded',student+'_aux_fc')
                row(label+' Main',source,student,student+'_aux_fc')
                row(label+' Standalone aux_fc',source,student+'_aux_fc',student+'_aux_fc')
                documents.setdefault(arm,[]).append(doc)
    for values in groups.values(): require_grid(values)
    return groups,documents


def aggregate_diagnostics(documents):
    result = {}
    for epoch in p.DIAGNOSTIC_EPOCHS:
        values = [d for doc in documents for d in doc['diagnostics'] if d['epoch']==epoch]
        if len(values)!=27:
            raise ValueError('Missing calibration batch')
        summary = dict(batches=27)
        for field in DIAGNOSTICS:
            available = [v[field] for v in values if v[field] is not None]
            summary[field] = float(np.mean(available)) if available else None
            summary[field+'_available'] = len(available)
        result[str(epoch)] = summary
    return result


def resource_audit(frozen):
    policy = p.read(p.ROOT/'resource_policy.json')
    if not 1<=policy['host_workers_limit']<=4 or policy['poll_seconds']<10:
        raise ValueError('Host resource policy invalid')
    events = []
    for spec in p.parity_jobs()+p.all_jobs():
        event = p.read(p.folder(spec)/'dispatch.json')
        gpu = event['selected_gpu']
        if (event['spec']!=spec or event['shared_workers_before']>=policy['host_workers_limit']
                or event['host_workers_limit']!=policy['host_workers_limit']
                or (event['controller_nice'],event['worker_nice'])!=(0,10)
                or (event['CPU_threads'],event['interop_threads'],event['dataloader_workers'])!=(1,1,0)
                or any(event['thread_environment'].get(k)!='1' for k in p.THREAD_KEYS)
                or gpu['free_mb']<8111 or not 0<=gpu['utilization_percent']<=100
                or gpu['pending_cuda']!=0 or (gpu['utilization_percent']==100 and gpu['processes']>=3)
                or event['poll_seconds']<10 or event['frozen_sha256']!=f.digest(frozen)
                or event['dispatcher_sha256']!=frozen['code_sha256']['experiments/bidir/queue_aux_fc_kd_folded.py']):
            raise ValueError('Dispatch resource evidence violates fixed policy')
        events.append(event)
    ledger = [json.loads(line) for line in (p.ROOT/'dispatch_events.jsonl').read_text().splitlines()]
    if len(ledger)!=111 or {e['pid'] for e in ledger}!={e['pid'] for e in events}:
        raise ValueError('Unexpected dispatch count or duplicate submission')
    return dict(policy, dispatches=len(events),
        max_observed_host_workers_at_dispatch=max(e['shared_workers_before']+1 for e in events),
        minimum_free_mb=min(e['selected_gpu']['free_mb'] for e in events),
        all_worker_effective_nice_10=True, all_thread_limits_one=True)


def report(frozen=None):
    frozen = p.read(p.ROOT/'frozen.json') if frozen is None else frozen
    p.verify_frozen(frozen, allow_historical=True)
    missing = [s for s in p.parity_jobs()+p.all_jobs() if not p.validate_job(frozen,s)]
    if missing:
        raise ValueError(f'Final report requires 108 jobs and 3 parity checks; missing {len(missing)}')
    references = p.audit_references(p.read(p.historical.ROOT/'frozen.json'),p.read(p.temperature.ROOT/'frozen.json'))
    p.audit_direct_references(references,frozen['protocol'])
    if references != frozen['references']:
        raise ValueError('Retained references changed')
    resources = resource_audit(frozen)
    pairs, rows, checks, parity = {}, [], [], []
    total_seconds = 0.
    for pair,ds in p.CASES:
        groups,documents = load_groups(frozen,pair,ds)
        methods = {name:aggregate(values) for name,values in groups.items()}
        stats = comparisons(groups,pair)
        diagnostics = {arm:aggregate_diagnostics(docs) for arm,docs in documents.items()}
        pairs[pair+'/'+ds] = dict(methods=methods,paired=stats,diagnostics=diagnostics)
        for method,data in methods.items():
            common = dict(pair=pair,dataset=ds,method=method)
            rows.append(dict(record_type='aggregate',**common,**data['aggregate']))
            for seed,values in data['per_seed'].items():
                rows.append(dict(record_type='per_seed',**common,seed=seed,**values))
            for subject,values in data['per_subject'].items():
                rows.append(dict(record_type='per_subject',**common,subject=subject,**values))
            for value in data['rows']:
                rows.append(dict(record_type='per_run',**common,**{k:v for k,v in value.items() if k not in ('source','teacher_source')},
                    source=value['source']['path'],source_sha256=value['source']['evaluation_sha256']))
        for label,stat in stats.items():
            rows.append(dict(record_type='paired',pair=pair,dataset=ds,comparison=label,
                **{k:stat[k] for k in ('method','reference','metric','delta','pos','zero','neg','df','t_crit','verdict')},
                ci95_low=stat['ci95'][0],ci95_high=stat['ci95'][1],
                **{f'subject_{s}':v for s,v in enumerate(stat['subject_deltas'])}))
        for arm,epochs in diagnostics.items():
            for epoch,values in epochs.items():
                rows.append(dict(record_type='diagnostic',pair=pair,dataset=ds,method=arm,epoch=epoch,**values))
        for arm,docs in documents.items():
            for doc in docs:
                total_seconds += doc['wall_seconds']
                checks.append(dict(pair=pair,dataset=ds,arm=arm,subject=doc['subject'],seed=doc['seed'],
                    teacher_delta_vs_ce=doc['verification'][pair.split('_')[0]]['delta_vs_ce'],
                    teacher_differing_predictions=doc['verification'][pair.split('_')[0]]['differing_predictions_vs_ce'],
                    wall_seconds=doc['wall_seconds'],architecture=doc['architecture'],
                    reparameterization=doc['reparameterization'],student_metrics=doc['models'][pair.split('_')[1]]))
    for spec in p.parity_jobs():
        doc = p.validate_result(frozen,spec)
        total_seconds += doc['wall_seconds']
        parity.append(dict(job=spec,verification=doc['verification'],source=p.source_record(p.folder(spec)/'evaluation.json')))
    resources['training_worker_seconds_including_parity'] = total_seconds
    summary = dict(run_id='aux_fc_kd_folded_100_v1',complete_jobs=108,pairs=pairs,resources=resources,
        verification=dict(expected_jobs=108,completed_jobs=108,zero_kd_parity_checks=parity,
            all_teacher_exact_ordered_predictions=True,all_teacher_delta_zero=True,
            all_literal_folding_exact_predictions=True,zero_extra_inference_parameters_and_flops=True,
            all_native_module_types_preserved=True,
            max_abs_folding_logit_diff=max(c['reparameterization']['max_abs_logit_diff'] for c in checks),
            all_zero_kd_teacher_student_exact=True,no_retained_model_weights_or_resume_states=True,jobs_detail=checks),
        aggregation='Accuracy and Balanced Accuracy (%) on 0–100 scale. Equal 9-subject mean within each seed, then equal mean of seeds 666,667,668. Paired deltas average seeds within subject first, n=9.',
        ci=dict(df=8,t_crit=T_CRIT,units='percentage points',multiplicity='unadjusted 95% intervals'),
        decision_rule=frozen['declared_decision'],frozen_path=str(p.ROOT/'frozen.json'),frozen_sha256=f.digest(frozen),
        generated_unix=time.time(),limitations=[
            'Frozen teacher denotes the unchanged native CE training trajectory, not a fixed eval-mode checkpoint. Detached targets are captured before each native CE update.',
            'WCC and Aux-FC share native CE protocol, maximum weight, schedule, temperature, gate rule and alpha. WCC uses temporal-shared window targets; Aux-FC uses flattened trial KD. Teacher signal source, gate values, receiver capacity and probe computation still differ; this is a route comparison, not a fully isolated temporal-coordinate intervention.',
            'Historical WCC v1 Folded uses retained equal-average-head predictions, supported by retained folding controls; no historical model or baseline was rerun.',
            'The auxiliary head has zero hard-label CE; its only data gradient is detached teacher KD. Auxiliary and backbone gradient clipping share the native cap. Each diagnostic is one calibration training batch per run/epoch. Gradient cosine is undefined at zero effective weight. Gradient ratio measures weighted KD vs CE on the first trainable student weight.',
            'These fixed follow-ups were motivated by inspected historical results. Outer-test findings are post-hoc; no test-based arm selection, temporal-localization claim or equivalence claim is made.',
            'Resource accounting uses only observed NVIDIA compute PIDs and own pending CUDA workers. External pre-CUDA reservations are unobservable without inspecting prohibited unrelated processes; the shared resource lock serializes participating dispatchers.'])
    p.REPORT.mkdir(parents=True,exist_ok=True)
    f.write_json(require_report_output(p.REPORT/'summary.json'),summary)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with require_report_output(p.REPORT/'summary.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_markdown(summary)
    f.write_json(p.ROOT/'final_validation.json',dict(complete_jobs=108,parity_complete=3,
        frozen_sha256=f.digest(frozen),verification=summary['verification'],resources=resources,
        reports={name:f.sha(p.REPORT/name) for name in ('report.md','summary.csv','summary.json')}))
    print(json.dumps(dict(complete_jobs=108,parity_complete=3,report=str(p.REPORT/'report.md'))),flush=True)
    return summary


def fmt(value):
    return 'N/A' if value is None else f'{value:.2f}'


def write_markdown(summary):
    lines=['# Matched Aux-FC KD Folded vs WCC-KD no_cam Folded','',
        'All 108/108 fixed jobs and 3/3 zero-KD parity checks completed. Ordered teacher test predictions match CE exactly in every job; teacher delta vs CE = 0.00%. Zero-KD teacher and student main predictions differ from CE on 0 trials. No baseline was retrained.','',
        summary['aggregation'],'',summary['decision_rule'],'',
        'Student loss: CE(native fc/fc1, labels) + w(epoch) × gated T² KL(teacher trial logits || aux_fc). Aux-FC has exactly the native classifier dimensions and ZERO hard-label CE. Maximum KD weight 0.5; warmup 10; ramp 10; 100 epochs. Fixed alpha=0.5 literal folding adds zero inference parameters/FLOPs.','']
    for key,data in summary['pairs'].items():
        lines += ['## '+key,'','| Method | Accuracy (%) | Balanced Accuracy (%) | Teacher Accuracy (%) | Teacher Balanced Accuracy (%) | Main/aux agreement (%) |',
                  '|---|---:|---:|---:|---:|---:|']
        for name,method in data['methods'].items():
            a=method['aggregate']
            lines.append('| '+' | '.join([name]+[fmt(a[k]) for k in METRICS+('teacher_accuracy','teacher_balanced_accuracy')]+[fmt(a.get('main_aux_agree'))])+' |')
        lines += ['','### Paired subject differences','',
            'df=8; t(8)=2.306004; unadjusted 95% CI in percentage points. All deltas are left minus right, seed-averaged within subject first.','',
            '| Contrast / metric | Δ | 95% CI | + / 0 / − | s0…s8 deltas | Evidence |','|---|---:|---|---|---|---|']
        for label,s in data['paired'].items():
            lines.append(f'| {label} | {s["delta"]:+.2f} | [{s["ci95"][0]:+.2f}, {s["ci95"][1]:+.2f}] | {s["pos"]}/{s["zero"]}/{s["neg"]} | '+', '.join(f'{v:+.2f}' for v in s['subject_deltas'])+f' | {s["verdict"]} |')
        lines += ['','### Per-seed breakdown','',
            '| Method | Seed 666 Acc / BAcc | Seed 667 Acc / BAcc | Seed 668 Acc / BAcc |','|---|---:|---:|---:|']
        for name,method in data['methods'].items():
            lines.append('| '+' | '.join([name]+[' / '.join(fmt(method['per_seed'][str(z)][m]) for m in METRICS) for z in p.SEEDS])+' |')
        lines += ['','### Per-subject breakdown','',
            'Each cell is three-seed mean Accuracy / Balanced Accuracy (%).','',
            '| Method | '+' | '.join('s'+str(s) for s in range(9))+' |','|---|'+'---:|'*9]
        for name,method in data['methods'].items():
            lines.append('| '+' | '.join([name]+[' / '.join(fmt(method['per_subject'][str(s)][m]) for m in METRICS) for s in range(9)])+' |')
        lines += ['','### Calibration-batch diagnostics','',
            '| Arm | Epoch | KD loss | Mean gate | Grad cosine | Weighted KD/CE gradient ratio | Effective weight |','|---|---:|---:|---:|---:|---:|---:|']
        for name,epochs in data['diagnostics'].items():
            for epoch,diag in epochs.items():
                lines.append('| '+' | '.join([name,epoch]+['N/A' if diag[k] is None else f'{diag[k]:.6f}' for k in DIAGNOSTICS])+' |')
    r=summary['resources']
    lines += ['','## Verification and resources','',
        f'111 audited dispatches, host GPU worker cap {r["host_workers_limit"]}, maximum observed host workers at launch {r["max_observed_host_workers_at_dispatch"]}. Controller nice 0; every worker effective nice 10. One thread for each numerical backend and PyTorch intra/inter-op; DataLoader workers 0. Poll interval {r["poll_seconds"]:g} s; minimum free GPU memory at launch {r["minimum_free_mb"]} MiB. New worker time including parity: {r["training_worker_seconds_including_parity"]:.1f} s.',
        '', 'Literal folding: all jobs have zero differing predictions, logit error <1e-4, zero extra parameters/FLOPs, native module types preserved and original model untouched. All native CE parameter recipes, broadband source/split hashes, initialization/RNG traces, ordered prediction metrics and completion hashes verified. Temporary resume files removed; no trained weights retained. Per-run checks, exact prediction counts, sources and hashes are in summary.json.',
        '', '## Interpretation limits','']+['- '+v for v in summary['limitations']]
    lines += ['',f'Frozen identity `{summary["frozen_sha256"]}` at `{summary["frozen_path"]}`.']
    require_report_output(p.REPORT/'report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    report()
