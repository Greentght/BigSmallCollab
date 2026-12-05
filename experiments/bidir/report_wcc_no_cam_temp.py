"""Publish the temperature ablation only after every one of 54 jobs validates."""
from __future__ import annotations
import csv
import json
import time
import numpy as np
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import wcc_no_cam_temp_protocol as p
from experiments.bidir.report_wcc_no_cam import (
    aggregate, aggregate_diagnostics, METRICS, DIAGNOSTICS, fmt, ci_fmt)
from experiments.bidir.report_window_class_cam_kd import paired, require_grid, T_CRIT
from experiments.storage import require_report_output

BASELINES = ('CE', 'CE+CAM', 'WCC-KD v1', 'WCC-KD no_cam T=4.0')
METHOD_NAMES = {'no_cam_t1': 'WCC-KD no_cam T=1.0', 'no_cam_t2': 'WCC-KD no_cam T=2.0'}
ORDER = BASELINES + (METHOD_NAMES['no_cam_t2'], METHOD_NAMES['no_cam_t1'])


def comparisons(groups, method):
    stats = {}
    for base in BASELINES:
        for endpoint, metric in [('main', 'accuracy'), ('folded', 'reparam_accuracy')]:
            right_metric = 'accuracy' if base == 'CE' else metric
            # CE has only its native main classifier; compare both new endpoints to it.
            reference = [dict(r, student=dict(r['student'], **{metric: r['student'][right_metric]}))
                         for r in groups[base]]
            label = method + ' ' + endpoint + ' vs ' + base + (' main' if base == 'CE' else ' ' + endpoint)
            stats[label] = dict(paired(groups[method], reference, metric),
                                method=method, endpoint=endpoint, reference=base)
    return stats


def verdict(stats):
    low, high = stats['ci95']
    return dict(mean_at_or_above=stats['delta'] >= 0,
                evidence='improvement' if low > 0 else 'degradation' if high < 0 else 'inconclusive')


def load_groups(frozen):
    previous = p.read(p.HISTORICAL_SUMMARY)['pairs'][p.KEY]['methods']
    groups = {name: previous['WCC-KD no_cam' if name.endswith('T=4.0') else name]['rows']
              for name in BASELINES}
    documents = {}
    for condition, name in METHOD_NAMES.items():
        rows, docs = [], []
        for spec in p.all_jobs():
            if spec['condition'] != condition:
                continue
            doc = p.validate_result(frozen, spec)
            docs.append(doc)
            refs = frozen['references'][p.ref_key(p.PAIR, p.DATASET, spec['subject'], spec['seed'])]
            rows.append(dict(subject=spec['subject'], seed=spec['seed'], student=doc['models']['ifnet'],
                teacher=doc['models']['cbramod'], source=p.source_record(p.folder(spec) / 'evaluation.json'),
                teacher_source=refs['ce']['cbramod'], wall_seconds=doc['wall_seconds']))
        groups[name], documents[name] = rows, docs
    for rows in groups.values():
        require_grid(rows)
    return groups, documents


def resource_audit(specs):
    policy = p.read(p.ROOT / 'resource_policy.json')
    if not 1 <= policy['workers_limit'] <= 4 or policy['poll_seconds'] < 10:
        raise ValueError('Controller violates resource limits')
    events = [p.read(p.folder(spec) / 'dispatch.json') for spec in specs]
    for event in events:
        gpu = event['selected_gpu']
        if ((event['CPU_threads'], event['interop_threads'], event['dataloader_workers'], event['nice']) != (1, 1, 0, 10)
                or event['shared_workers_before'] >= 10 or event['local_workers_before'] >= policy['workers_limit']
                or gpu['free_mb'] < 8192 or gpu['utilization_percent'] is None
                or not 0 <= gpu['utilization_percent'] <= 100 or event['pending_cuda_before_on_selected_gpu'] != 0
                or (gpu['utilization_percent'] == 100 and gpu['processes'] >= 3)
                or any(value != '1' for value in event['thread_environment'].values())
                or event['policy_sha256'] != policy['policy_sha256']):
            raise ValueError('Dispatch resource evidence violates policy')
    return dict(dispatches=len(events), workers_limit=policy['workers_limit'], poll_seconds=policy['poll_seconds'],
        cpu_threads=1, interop_threads=1, dataloader_workers=0, nice=10,
        max_local_workers_at_launch=max(e['local_workers_before'] + 1 for e in events),
        max_shared_workers_at_launch=max(e['shared_workers_before'] + 1 for e in events),
        minimum_free_mb=min(e['selected_gpu']['free_mb'] for e in events), policy_sha256=policy['policy_sha256'])


def report(frozen=None):
    frozen = p.read(p.ROOT / 'frozen.json') if frozen is None else frozen
    p.verify_frozen(frozen)
    specs = p.all_jobs()
    missing = [s for s in specs if not p.validate_job(frozen, s)]
    if missing:
        raise ValueError(f'Final report requires all 54 jobs; missing {len(missing)}')
    # Reaudit historical predictions and summaries before final publication.
    references = p.audit_historical(p.read(p.historical.ROOT / 'frozen.json'))
    if references != frozen['references']:
        raise ValueError('Retained references changed')
    resources = resource_audit(specs)
    groups, documents = load_groups(frozen)
    methods = {name: aggregate(groups[name]) for name in ORDER}
    for name, method in methods.items():
        method['teacher']['delta_vs_ce'] = method['teacher']['accuracy'] - methods['CE']['teacher']['accuracy']
        method['newly_trained'] = name in METHOD_NAMES.values()
        method['cam_weight'] = None if name == 'CE' else 1. if name in ('CE+CAM', 'WCC-KD v1') else 0.
        method['temperature'] = None if name in ('CE', 'CE+CAM') else 4. if name in ('WCC-KD v1', BASELINES[-1]) else next(t for c,t in p.TEMPERATURES.items() if METHOD_NAMES[c] == name)
        method['kd_weight'] = 0. if name in ('CE', 'CE+CAM') else .5
    contrasts, decisions, diagnostics, checks = {}, {}, {}, []
    for condition, name in METHOD_NAMES.items():
        arm_stats = comparisons(groups, name)
        contrasts.update(arm_stats)
        decisions[name] = {label: verdict(stat) for label, stat in arm_stats.items()}
        diagnostics[name] = aggregate_diagnostics(documents[name])
        for doc in documents[name]:
            ref = frozen['references'][p.ref_key(p.PAIR, p.DATASET, doc['subject'], doc['seed'])]['ce']['cbramod']
            _, y, pred = p.prediction(ref['path'], 'cbramod')
            delta = doc['models']['cbramod']['accuracy'] - p.metrics(y, pred)['accuracy']
            if delta != 0.:
                raise ValueError('Teacher delta must be exact zero')
            checks.append(dict(condition=condition, subject=doc['subject'], seed=doc['seed'],
                teacher_delta_vs_ce=delta, teacher_exact_predictions=True, **doc['reparameterization']))
    resources['training_worker_seconds'] = sum(d['wall_seconds'] for docs in documents.values() for d in docs)
    conclusions = []
    for name in (METHOD_NAMES['no_cam_t2'], METHOD_NAMES['no_cam_t1']):
        for endpoint in ('main', 'folded'):
            pieces = []
            for base in ('CE+CAM', 'WCC-KD v1'):
                label = name + ' ' + endpoint + ' vs ' + base + ' ' + endpoint
                stat, result = contrasts[label], decisions[name][label]
                pieces.append(f'{base}: {stat["delta"]:+.2f} pp, '+
                    ('mean reaches/exceeds reference' if result['mean_at_or_above'] else 'mean remains below reference')+
                    f', paired CI {result["evidence"]}')
            conclusions.append(name + ' ' + endpoint + ': ' + '; '.join(pieces))
    summary = dict(run_id='wcc_no_cam_temp_100_v1', complete_jobs=54,
        pairs={p.KEY: dict(pair=p.PAIR, dataset=p.DATASET, methods=methods, paired=contrasts,
            diagnostics=diagnostics, verdict=decisions, worker_seconds=resources['training_worker_seconds'])},
        verification=dict(jobs=54, all_teacher_delta_zero=True, all_teacher_exact_predictions=True,
            all_reparam_matches_avg=True, differing_predictions=sum(c['differing_predictions'] for c in checks),
            max_abs_logit_diff=max(c['max_abs_logit_diff'] for c in checks), jobs_detail=checks),
        resources=resources, conclusion=conclusions, decision_rule=frozen['declared_decision'],
        aggregation='Accuracy (%) on 0–100 scale: equal mean of 9 subjects within seed, then equal mean of seeds 666,667,668. Paired differences average seeds within each subject, n=9.',
        ci=dict(df=8, t_crit=T_CRIT, units='percentage points', multiplicity='unadjusted descriptive 95% intervals; no test-based selection'),
        objective='CE(main) + w(epoch)*WCC(T); cam_weight=0; T=1 or 2 only. kd_weight=.5, warmup=10, ramp=10; teacher native CE trajectory unchanged.',
        frozen_path=str(p.ROOT / 'frozen.json'), frozen_sha256=f.digest(frozen),
        historical_sources={str(p.HISTORICAL_SUMMARY):f.sha(p.HISTORICAL_SUMMARY), str(p.V1_SUMMARY):f.sha(p.V1_SUMMARY)},
        generated_unix=time.time(), limitations=[
            'Only temperature changes. The loss retains its T-squared multiplier and entropy gate computed at T=1. Temperature changes class distributions and effective gradients; improvements alone do not prove sharper supervision is the mechanism.',
            'Teacher follows its independent frozen CE training recipe; it is not a fixed eval-mode checkpoint. Exact ordered teacher predictions and zero accuracy delta are verified for every new job.',
            'CE+CAM is student label supervision without teacher KD. Its independently trained teacher reference is shown only for context.',
            'Historical WCC v1 folded scores reuse saved average-head predictions; literal folding was previously verified on retained anchors. Every new temperature job verifies literal folded logits and predictions.',
            'CAM is a temporal pointwise linear readout plus averaging, equivalent to an average-feature linear classifier. Four nominal bins are not evidence of temporal localization.',
            'Diagnostics use one calibration training batch per epoch/run; epoch 10 KD weight is zero so gradient cosine is undefined. Loss values include T-squared scaling.',
            'This requested follow-up was motivated by inspected historical test results. New outer-test outcomes are post-hoc descriptions, not a temperature-selection validation. Overlapping zero intervals do not establish equivalence.',
            'Report main and folded endpoints separately, with subject/seed stability and compute cost. No stacked modules or automatic new experiments are authorized.'])
    rows = []
    for name, data in methods.items():
        rows.append(dict(record_type='aggregate', pair=p.PAIR, dataset=p.DATASET, method=name,
            cam_weight=data['cam_weight'], temperature=data['temperature'], kd_weight=data['kd_weight'],
            teacher_accuracy=data['teacher']['accuracy'], teacher_delta_vs_ce=data['teacher']['delta_vs_ce'],
            **data['student'], **{'window_'+str(i):v for i,v in enumerate(data['student']['window_accuracy'])}))
        for seed, values in data['per_seed'].items():
            rows.append(dict(record_type='per_seed', method=name, seed=seed, **values))
        for subject, values in data['per_subject'].items():
            rows.append(dict(record_type='per_subject', method=name, subject=subject, **values))
    for label, stat in contrasts.items():
        rows.append(dict(record_type='paired', comparison=label, method=stat['method'], endpoint=stat['endpoint'],
            reference=stat['reference'], delta=stat['delta'], ci95_low=stat['ci95'][0], ci95_high=stat['ci95'][1],
            pos=stat['pos'], zero=stat['zero'], neg=stat['neg'], **{'subject_'+str(i):v for i,v in enumerate(stat['subject_deltas'])}))
    for name, epochs in diagnostics.items():
        for epoch, diag in epochs.items():
            rows.append(dict(record_type='diagnostic', method=name, epoch=epoch, **diag))
    p.REPORT.mkdir(parents=True, exist_ok=True)
    f.write_json(require_report_output(p.REPORT / 'summary.json'), summary)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with require_report_output(p.REPORT / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    write_markdown(summary)
    f.write_json(p.ROOT / 'final_validation.json', dict(complete_jobs=54, verification=summary['verification'],
        frozen_sha256=f.digest(frozen), reports={n:f.sha(p.REPORT / n) for n in ('summary.json','summary.csv','report.md')}))
    print(json.dumps(dict(complete_jobs=54, conclusion=conclusions), indent=2))
    return summary


def write_markdown(summary):
    data = summary['pairs'][p.KEY]
    check = summary['verification']
    lines = ['# No-CAM WCC-KD temperature ablation: CBraMod–IFNet / BNCI2014001', '',
        summary['objective'], '', summary['aggregation'], '', '## Verdict', '']
    lines += ['- ' + line for line in summary['conclusion']]
    lines += ['', summary['decision_rule'], '',
        f'All 54 new jobs verified. Teacher Δ vs CE = 0.00%, exact ordered teacher predictions in all jobs. Folded-vs-average differing predictions = {check["differing_predictions"]}; max_abs_logit_diff = {check["max_abs_logit_diff"]:.8g} < 1e-4. Folded inference adds zero parameters/FLOPs.',
        '', '## Full comparison', '',
        '| Method | CAM weight | T | Teacher Acc | Teacher Δ CE | Main Acc | Main BAcc | CAM aux | Avg heads | Folded Acc | Folded BAcc | 0–1s | 1–2s | 2–3s | 3–4s |',
        '|---|' + '---:|' * 14]
    for name in ORDER:
        method = data['methods'][name]
        values = [method['cam_weight'],method['temperature'],method['teacher']['accuracy'],method['teacher']['delta_vs_ce']]
        values += [method['student'][key] for key in METRICS] + method['student']['window_accuracy']
        lines.append('| ' + ' | '.join([name]+[fmt(v) for v in values])+' |')
    lines += ['', 'CE+CAM has no teacher supervision. All four references are reused directly; no baseline was rerun. Accuracy and Balanced Accuracy are separate metrics. Historical v1 folded = retained equal-average logits.',
        '', '## Subject-paired accuracy differences', '',
        'Δ in percentage points; average three seeds within subject first; t(8)=2.306004, unadjusted 95% CI. Subject deltas are s0 through s8. Both new endpoints compare to the CE main classifier.', '',
        '| Contrast | Δ | 95% CI | pos/zero/neg | Subject deltas |', '|---|---:|---|---|---|']
    for label, stat in data['paired'].items():
        lines.append(f'| {label} | {stat["delta"]:+.2f} | [{ci_fmt(stat["ci95"][0])}, {ci_fmt(stat["ci95"][1])}] | {stat["pos"]}/{stat["zero"]}/{stat["neg"]} | '+', '.join(f'{v:+.2f}' for v in stat['subject_deltas'])+' |')
    lines += ['', '## Calibration-batch diagnostics', '',
        '| Method | Epoch | KD loss | Shuffled loss | Mean gate | Grad cosine | KD/main gradient ratio | Probe Acc (%) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, epochs in data['diagnostics'].items():
        for epoch in ('10','20','50','100'):
            diag = epochs[epoch]
            values = [diag[k] for k in ('kd_loss','shuffled_loss','mean_gate','grad_cosine','kd_to_main_ratio','teacher_probe_acc')]
            lines.append('| '+' | '.join([name,epoch]+['N/A' if v is None else f'{v:.6f}' for v in values])+' |')
    lines += ['', '## Seed stability and compute', '', '| Method | Seed 666 main / folded | Seed 667 main / folded | Seed 668 main / folded |', '|---|---:|---:|---:|']
    for name in ORDER:
        method = data['methods'][name]
        lines.append('| '+' | '.join([name]+[fmt(method['per_seed'][str(z)]['accuracy'])+' / '+fmt(method['per_seed'][str(z)].get('reparam_accuracy')) for z in p.SEEDS])+' |')
    resources = summary['resources']
    lines += ['',f'Total new worker time: {resources["training_worker_seconds"]:.1f} s; maximum local/shared workers at dispatch: {resources["max_local_workers_at_launch"]}/{resources["max_shared_workers_at_launch"]}. One CPU/PyTorch thread, DataLoader workers=0, nice=10; poll={resources["poll_seconds"]:g}s, minimum free GPU memory at launch={resources["minimum_free_mb"]} MiB.',
        '', '## Limits and provenance', ''] + ['- '+line for line in summary['limitations']]
    lines += ['',f'Frozen identity: `{summary["frozen_sha256"]}`; `{summary["frozen_path"]}`. Per-run sources/hashes, complete 27-job grids per arm, diagnostics, per-subject/seed metrics and verification details are retained in summary.json and external run records.']
    require_report_output(p.REPORT / 'report.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    report()
