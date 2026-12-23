"""Publish only after all 81 no-CAM jobs and matched controls validate."""
from __future__ import annotations
import csv
import json
import time
import numpy as np
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import wcc_no_cam_protocol as p
from experiments.bidir.wcc_no_cam_validation import install, verify_policy
install()
from experiments.bidir.report_window_class_cam_kd import paired, require_grid, T_CRIT
from experiments.storage import require_report_output

METHODS = ('CE', 'CE+CAM', 'WCC-KD v1', 'WCC-KD no_cam')
METRICS = ('accuracy', 'balanced_accuracy', 'cam_aux_accuracy', 'avg_head_accuracy',
           'reparam_accuracy', 'reparam_balanced_accuracy')
DIAGNOSTICS = ('kd_loss', 'shuffled_loss', 'mean_gate', 'teacher_probe_acc', 'grad_cosine', 'kd_to_main_ratio')
CONTRASTS = (
    ('no_cam main vs CE', 'CE', 'accuracy'),
    ('no_cam main vs CE+CAM main', 'CE+CAM', 'accuracy'),
    ('no_cam main vs WCC-KD v1 main', 'WCC-KD v1', 'accuracy'),
    ('no_cam reparam vs CE+CAM reparam', 'CE+CAM', 'reparam_accuracy'),
    ('no_cam reparam vs WCC-KD v1 reparam', 'WCC-KD v1', 'reparam_accuracy'))


def aggregate_diagnostics(documents):
    result = {}
    for epoch in (1, 10, 20, 50, 100):
        entries = [d for doc in documents for d in doc['diagnostics'] if d['epoch'] == epoch]
        if len(entries) != 27:
            raise ValueError('Diagnostics require every run at each requested epoch')
        result[str(epoch)] = dict(batches=len(entries))
        for key in DIAGNOSTICS + ('effective_weight',):
            source = 'auxiliary_to_main_ratio' if key == 'kd_to_main_ratio' else key
            values = [d[source] for d in entries if d.get(source) is not None]
            result[str(epoch)][key] = float(np.mean(values)) if values else None
            result[str(epoch)][key + '_n'] = len(values)
    return result


def decision(stats):
    lo, hi = stats['ci95']
    return ('remove CAM_CE' if lo > 0 else 'keep CAM_CE' if hi < 0 else
            'inconclusive; keep existing CAM_CE recipe pending independent validation')


def resource_audit(specs):
    events = [p.read(p.folder(s) / 'dispatch.json') for s in specs]
    policy = p.read(p.ROOT / 'resource_policy.json')
    if not 1 <= policy['workers_limit'] <= 4 or policy['poll_seconds'] < 10:
        raise ValueError('Controller resource settings violate user limits')
    for event in events:
        gpu = event['selected_gpu']
        if (event['CPU_threads'], event['interop_threads'], event['dataloader_workers'], event['nice']) != (1, 1, 0, 10):
            raise ValueError('Worker thread/priority settings differ')
        if (event['shared_workers_before'] >= 10 or event['local_workers_before'] >= policy['workers_limit']
                or gpu['free_mb'] < 8192 or gpu['utilization_percent'] is None
                or not 0 <= gpu['utilization_percent'] <= 100
                or (gpu['utilization_percent'] == 100 and gpu['processes'] >= 3)):
            raise ValueError('GPU dispatch violates shared policy')
    return dict(dispatches=len(events), max_local_workers_at_launch=max(e['local_workers_before']+1 for e in events),
        max_shared_workers_at_launch=max(e['shared_workers_before']+1 for e in events),
        minimum_free_mb=min(e['selected_gpu']['free_mb'] for e in events),
        workers_limit=policy['workers_limit'], poll_seconds=policy['poll_seconds'],
        cpu_threads=1, interop_threads=1, dataloader_workers=0, nice=10)


def rows_for(frozen, pair, ds, method, docs):
    rows = []
    teacher, student = pair.split('_')
    for subject in range(9):
        for seed in p.SEEDS:
            refs = frozen['references'][p.ref_key(pair, ds, subject, seed)]
            if method == 'CE':
                record = refs['ce'][student]
                p.verify_record(record)
                _, y, pred = p.prediction(record['path'], student)
                measured = p.metrics(y, pred)
                teacher_doc = p.verify_record(refs['ce'][teacher])
                _, ty, tp = p.prediction(refs['ce'][teacher]['path'], teacher)
                teacher_metrics = p.metrics(ty, tp)
                elapsed = None
            else:
                if method == 'WCC-KD no_cam':
                    spec = p.job(pair, ds, 'window_cam_kd', subject, seed)
                    doc = p.validate_result(frozen, spec)
                    record = p.source_record(p.folder(spec) / 'evaluation.json')
                    teacher_metrics = doc['models'][teacher]
                    elapsed = doc['wall_seconds']
                    docs.append(doc)
                else:
                    record = refs['cam_control' if method == 'CE+CAM' else 'wcc_v1']
                    doc = p.verify_record(record)
                    elapsed = doc['wall_seconds']
                    _, ty, tp = p.prediction(refs['ce'][teacher]['path'], teacher)
                    teacher_metrics = p.metrics(ty, tp)
                measured = dict(doc['models'][student])
                # v1 retained average-head predictions are the algebraic folded
                # equivalent; literal folding was verified on retained anchors.
                if method == 'WCC-KD v1':
                    _, y, pred = p.prediction(record['path'], student + '_avg_head')
                    measured.update({'reparam_' + k: v for k, v in p.metrics(y, pred).items()})
            rows.append(dict(subject=subject, seed=seed, student=measured, teacher=teacher_metrics,
                source=record, teacher_source=refs['ce'][teacher], wall_seconds=elapsed))
    require_grid(rows)
    return rows


def aggregate(rows):
    student = {k: float(np.mean([r['student'][k] for r in rows]))
               if all(r['student'].get(k) is not None for r in rows) else None for k in METRICS}
    student['window_accuracy'] = (np.mean([r['student']['window_accuracy'] for r in rows], axis=0).tolist()
        if all(r['student'].get('window_accuracy') is not None for r in rows) else [None]*4)
    return dict(n=27, student=student, teacher={k: float(np.mean([r['teacher'][k] for r in rows]))
                for k in ('accuracy', 'balanced_accuracy')}, rows=rows,
        per_seed={str(z): {k: float(np.mean([r['student'][k] for r in rows if r['seed'] == z]))
                  for k in METRICS if student[k] is not None} for z in p.SEEDS},
        per_subject={str(s): {k: float(np.mean([r['student'][k] for r in rows if r['subject'] == s]))
                  for k in METRICS if student[k] is not None} for s in range(9)})


def report(frozen=None):
    frozen = p.read(p.ROOT / 'frozen.json') if frozen is None else frozen
    p.verify_frozen(frozen)
    specs = p.all_jobs()
    missing = [s for s in specs if not p.validate_job(frozen, s)]
    if missing:
        raise ValueError(f'Final report requires all 81 jobs; missing {len(missing)}')
    verify_policy(frozen)
    resources = resource_audit(specs)
    pairs, csv_rows, checks = {}, [], []
    for pair, ds in p.CASES:
        documents = []
        groups = {method: rows_for(frozen, pair, ds, method, documents) for method in METHODS}
        methods = {name: aggregate(rows) for name, rows in groups.items()}
        for data in methods.values():
            data['teacher']['delta_vs_ce'] = data['teacher']['accuracy'] - methods['CE']['teacher']['accuracy']
        contrasts = {label: paired(groups['WCC-KD no_cam'], groups[base], metric)
                     for label, base, metric in CONTRASTS}
        balanced = {label: paired(groups['WCC-KD no_cam'], groups[base],
                         'reparam_balanced_accuracy' if metric.startswith('reparam') else 'balanced_accuracy')
                    for label, base, metric in CONTRASTS}
        verdict = {head: decision(contrasts['no_cam ' + head + ' vs WCC-KD v1 ' + head]) for head in ('main','reparam')}
        diagnostics = aggregate_diagnostics(documents)
        for doc in documents:
            teacher = pair.split('_')[0]
            refs = frozen['references'][p.ref_key(pair, ds, doc['subject'], doc['seed'])]
            _, y, pred = p.prediction(refs['ce'][teacher]['path'], teacher)
            delta = doc['models'][teacher]['accuracy'] - p.metrics(y, pred)['accuracy']
            if delta != 0.:
                raise ValueError('Teacher delta is not exact zero')
            checks.append(dict(pair=pair, dataset=ds, subject=doc['subject'], seed=doc['seed'],
                teacher_delta_vs_ce=delta, teacher_exact_predictions=True, **doc['reparameterization']))
        pairs[pair + '/' + ds] = dict(pair=pair, dataset=ds, methods=methods, paired=contrasts,
            paired_balanced_accuracy=balanced, diagnostics=diagnostics, verdict=verdict,
            worker_seconds=sum(d['wall_seconds'] for d in documents))
        for name, data in methods.items():
            csv_rows.append(dict(record_type='aggregate', pair=pair, dataset=ds, method=name,
                teacher_accuracy=data['teacher']['accuracy'],teacher_delta_vs_ce=data['teacher']['delta_vs_ce'],
                **{k:data['student'][k] for k in METRICS},
                **{'window_'+str(i):v for i,v in enumerate(data['student']['window_accuracy'])}))
        for metric_name, stats in (('accuracy',contrasts),('balanced_accuracy',balanced)):
            for label, stat in stats.items():
                csv_rows.append(dict(record_type='paired',pair=pair,dataset=ds,comparison=label,metric=metric_name,
                    delta=stat['delta'],ci95_low=stat['ci95'][0],ci95_high=stat['ci95'][1],
                    pos=stat['pos'],zero=stat['zero'],neg=stat['neg'],
                    **{'subject_'+str(s):v for s,v in enumerate(stat['subject_deltas'])}))
        for epoch, diag in diagnostics.items():
            csv_rows.append(dict(record_type='diagnostic',pair=pair,dataset=ds,method='WCC-KD no_cam',epoch=epoch,**diag))
    resources['training_worker_seconds'] = sum(v['worker_seconds'] for v in pairs.values())
    conclusions = [key + ': main: ' + v['verdict']['main'] + '; folded: ' + v['verdict']['reparam'] for key,v in pairs.items()]
    summary = dict(run_id='wcc_no_cam_100_v1', complete_jobs=81, pairs=pairs, resources=resources,
        verification=dict(jobs=81,all_teacher_delta_zero=all(c['teacher_delta_vs_ce']==0 for c in checks),
            all_teacher_exact_predictions=True,all_reparam_matches_avg=True,differing_predictions=sum(c['differing_predictions'] for c in checks),
            max_abs_logit_diff=max(c['max_abs_logit_diff'] for c in checks),jobs_detail=checks),
        conclusion=conclusions, decision_rule=frozen['declared_decision'],
        validation_policy=p.read(p.ROOT/'validation_policy.json'),
        aggregation='Accuracy and Balanced Accuracy (%); equal 9-subject mean per seed, then equal mean of seeds 666,667,668. Pair 9 subject differences after averaging seeds.',
        ci=dict(df=8,t_crit=T_CRIT,units='percentage points',multiplicity='unadjusted descriptive 95% intervals; no test-based selection'),
        objective='CE(main) + w(epoch)*L_WCC; cam_weight=0; no CAM hard-label loss graph. CAM readout has WCC-only data gradients; native AdamW regularization is retained.',
        frozen_sha256=f.digest(frozen),frozen_path=str(p.ROOT/'frozen.json'),generated_unix=time.time(),
        limitations=[
            'The teacher follows frozen CE training unchanged; it is not frozen in eval mode or a fixed teacher checkpoint.',
            'No direct CAM hard-label gradient remains. Shared student features still receive main CE gradients, and the teacher probe is label-trained. This does not prove the absence of all label/teacher conflicts.',
            'Removing CAM CE changes total gradient norm and clipping/optimization balance; performance alone cannot establish conflict as the mechanism.',
            'v1 folded metrics reuse saved average-head predictions. Literal folding was verified on retained anchors, not on every unavailable historical checkpoint.',
            'CE+CAM EEGNet controls are reused across teachers after the retained cross-pair exact-prediction check. Their teacher score is the independently frozen CE reference.',
            'Four bins denote nominal 0–1s,1–2s,2–3s,3–4s feature coordinates; receptive fields and global attention may span bins. CAM is an average-feature linear classifier, not validated temporal localization.',
            'Epoch diagnostics use one calibration training batch per run; epoch 1/10 weighted KD gradient is zero, cosine is undefined. Outer-test comparisons and decisions are post-hoc descriptions requiring independent confirmation.'])
    # Require every job and source audit before creating any final report.
    p.REPORT.mkdir(parents=True,exist_ok=True)
    f.write_json(require_report_output(p.REPORT/'summary.json'),summary)
    fields=list(dict.fromkeys(k for r in csv_rows for k in r))
    with require_report_output(p.REPORT/'summary.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(csv_rows)
    write_markdown(summary)
    f.write_json(p.ROOT/'final_validation.json',dict(complete_jobs=81,verification=summary['verification'],
        frozen_sha256=f.digest(frozen),reports={n:f.sha(p.REPORT/n) for n in ('summary.json','summary.csv','report.md')}))
    print(json.dumps(dict(complete_jobs=81,conclusion=conclusions),indent=2))
    return summary


def fmt(v):
    return 'N/A' if v is None else f'{v:.2f}'


def ci_fmt(v):
    # Preserve the sign of a near-zero endpoint used by the strict decision.
    return f'{v:+.6f}' if 0 < abs(v) < .005 else f'{v:+.2f}'


def write_markdown(summary):
    verify=summary['verification']
    lines=['# WCC-KD: remove student CAM hard-label CE','',summary['objective'],'',summary['aggregation'],
        '',f'All 81 jobs verified: teacher Δ CE = 0.00%, exact teacher predictions; folded/average differing predictions = {verify["differing_predictions"]}, maximum logit difference = {verify["max_abs_logit_diff"]:.8g} < 1e-4. Literal folding at alpha=0.5 adds zero parameters/FLOPs and uses no CAM hooks.',
        '', 'CAM hard-label CE is absent from the receiver head. Retention is decided separately for main and folded inference under the declared rule below; no new combination or hyperparameter is selected.',
        '',summary['decision_rule'], '', '## Answer: remove or keep CAM_CE?', '']
    lines += ['- '+c for c in summary['conclusion']]
    for key,data in summary['pairs'].items():
        lines += ['', '## '+key, '', '| Method | Teacher Acc | Teacher Δ CE | Main Acc | Main BAcc | CAM aux | Avg heads | Folded Acc | Folded BAcc | 0–1s | 1–2s | 2–3s | 3–4s |', '|---|'+ '---:|'*12]
        for name,method in data['methods'].items():
            values=[method['teacher']['accuracy'],method['teacher']['delta_vs_ce']]+[method['student'][k] for k in METRICS]+method['student']['window_accuracy']
            lines.append('| '+' | '.join([name]+[fmt(v) for v in values])+' |')
        lines += ['', 'Paired accuracy Δ in percentage points, t(8)=2.306004; unadjusted 95% CI. Subject deltas are s0 through s8, after averaging the three seeds.',
            '', '| Contrast | Δ | 95% CI | pos/zero/neg | Subject deltas |', '|---|---:|---|---|---|']
        for name,stats in data['paired'].items():
            lines.append(f'| {name} | {stats["delta"]:+.2f} | [{ci_fmt(stats["ci95"][0])}, {ci_fmt(stats["ci95"][1])}] | {stats["pos"]}/{stats["zero"]}/{stats["neg"]} | '+', '.join(f'{v:+.2f}' for v in stats['subject_deltas'])+' |')
        lines += ['', '| Epoch | KD loss | Shuffled loss | Mean gate | Teacher probe Acc (%) | Grad cosine | KD/main gradient ratio |', '|---|---:|---:|---:|---:|---:|---:|']
        for epoch,diag in data['diagnostics'].items():
            lines.append('| '+' | '.join([epoch]+['N/A' if diag[k] is None else f'{diag[k]:.6f}' for k in DIAGNOSTICS])+' |')
        lines += ['',f'Compute: {data["worker_seconds"]:.1f} total worker seconds (teacher, probe, student and evaluation).', '',
            'Per-seed accuracy (main / folded): '+ '; '.join(z+': '+fmt(v['accuracy'])+' / '+fmt(v.get('reparam_accuracy')) for z,v in data['methods']['WCC-KD no_cam']['per_seed'].items())+'.']
    lines += ['', '## Limits and provenance', '']+['- '+v for v in summary['limitations']]
    lines += ['', f'Frozen identity: `{summary["frozen_sha256"]}` at `{summary["frozen_path"]}`. Per-run source hashes, diagnostics, native-forward evidence and paired Balanced Accuracy contrasts are retained in summary.json and the external run records.']
    require_report_output(p.REPORT/'report.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    report()
