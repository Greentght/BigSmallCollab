"""Final-only v2 report: all 243 jobs, retained CE/CAM/v1, nine paired subjects."""
from __future__ import annotations
import csv
import json
import time
import numpy as np
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import window_class_cam_kd_v2_protocol as p
from experiments.bidir import window_class_cam_kd_protocol as v1
from experiments.bidir.report_window_class_cam_kd import (
    BASELINES, METRICS, T_CRIT, baseline_rows, mean, value, paired, require_grid, fmt, stat)
from experiments.storage import require_report_output

V1 = 'WCC-KD v1 (window_cam_kd)'
V2 = 'WCC-KD v2 (window_cam_kd)'
LABELS = dict(window_cam_kd=V2, shuffled_window_kd='v2 shuffled', uniform_smooth='v2 uniform')
EPOCHS = (1, 10, 20, 35, 50, 100)
DIAGNOSTICS = ('effective_weight', 'kd_loss', 'shuffled_loss', 'mean_gate',
               'teacher_probe_acc', 'grad_cosine', 'kd_to_main_ratio')
REQUIRED = (BASELINES[1], 'v2 shuffled', 'v2 uniform')


def aggregate_diagnostics(documents):
    output = {}
    for epoch in EPOCHS:
        rows = [d for doc in documents for d in doc['diagnostics'] if d['epoch'] == epoch]
        aliases = {'kd_to_main_ratio': 'auxiliary_to_main_ratio'}
        stats = {}
        for key in DIAGNOSTICS:
            values = [d[aliases.get(key, key)] for d in rows if d.get(aliases.get(key, key)) is not None]
            stats[key] = float(np.mean(values)) if values else None
            stats[key + '_n'] = len(values)
        ratios = [d['auxiliary_to_main_ratio'] for d in rows if d.get('auxiliary_to_main_ratio') is not None]
        stats.update(batches=len(rows), kd_to_main_ratio_max=max(ratios) if ratios else None,
                     kd_to_main_ratio_p95=float(np.percentile(ratios, 95)) if ratios else None)
        output[str(epoch)] = stats
    return output


def row_from_document(doc, path):
    teacher, student = doc['pair'].split('_')
    return dict(subject=doc['subject'], seed=doc['seed'], teacher=doc['models'][teacher],
                student=doc['models'][student], source=p.source_record(path),
                wall_seconds=doc['wall_seconds'], diagnostics=doc['diagnostics'])


def audit_resources(specs):
    policy = p.read(p.ROOT / 'resource_policy.json')
    if policy['workers_limit'] > 4 or policy['poll_seconds'] < 10 or policy['nice'] != 10:
        raise ValueError('Invalid controller resource limits')
    events = [p.read(p.folder(s) / 'dispatch.json') for s in specs]
    for event in events:
        gpu = event['selected_gpu']
        if (event['CPU_threads'] != 1 or event['interop_threads'] != 1 or event['dataloader_workers'] != 0 or
                event['nice'] != 10 or event['shared_workers_before'] >= 10 or event['local_workers_before'] >= 4 or
                gpu['free_mb'] < 8192 or gpu['utilization_percent'] is None or
                (gpu['utilization_percent'] >= 100 and gpu['processes'] >= 3) or
                event['command'][:3] != ['nice', '-n', '10']):
            raise ValueError('Dispatch evidence violates shared resource policy')
    return dict(dispatches=len(events), max_local_workers_at_launch=max(e['local_workers_before'] + 1 for e in events),
                max_shared_workers_at_launch=max(e['shared_workers_before'] + 1 for e in events),
                minimum_selected_free_mb=min(e['selected_gpu']['free_mb'] for e in events),
                CPU_threads=1, interop_threads=1, dataloader_workers=0, nice=10,
                workers_limit=policy['workers_limit'], poll_seconds=policy['poll_seconds'])


def retention_decision(comparisons):
    supported = all(comparisons['vs_' + label]['accuracy']['ci95'][0] > 0 for label in REQUIRED)
    return dict(supported=supported, required=list(REQUIRED),
        decision='retain on this fixed comparison' if supported else 'incremental gain not established; do not retain as a validated improvement')


def report(frozen=None):
    frozen = p.read(p.ROOT / 'frozen.json') if frozen is None else frozen
    p.verify_frozen(frozen, allow_historical=True)
    specs = p.all_jobs()
    missing = [s for s in specs if not p.validate_job(frozen, s)]
    if missing:
        raise ValueError(f'Final report requires all 243 jobs; missing {len(missing)}')
    # Nothing is exported until the complete grid and historical evidence pass.
    parity = p.verify_retained_v1(frozen)
    resources = audit_resources(specs)
    old = v1.read(v1.ROOT / 'frozen.json')
    pairs, csv_rows = {}, []
    total_seconds = 0.
    for pair, ds in p.CASES:
        groups = {label: baseline_rows(frozen, pair, ds, label) for label in BASELINES}
        docs = {label: [] for label in BASELINES}
        groups[V1], docs[V1] = [], []
        for subject in range(9):
            for seed in p.SEEDS:
                spec = v1.job(pair, ds, 'window_cam_kd', subject, seed)
                if not v1.validate_job(old, spec):
                    raise ValueError('Historical v1 job lost its completion identity')
                doc = v1.validate_result(old, spec)
                docs[V1].append(doc)
                groups[V1].append(row_from_document(doc, v1.folder(spec) / 'evaluation.json'))
        for arm, label in LABELS.items():
            groups[label], docs[label] = [], []
            for spec in specs:
                if (spec['pair'], spec['dataset'], spec['arm']) != (pair, ds, arm):
                    continue
                doc = p.validate_result(frozen, spec)
                docs[label].append(doc)
                groups[label].append(row_from_document(doc, p.folder(spec) / 'evaluation.json'))
                total_seconds += doc['wall_seconds']
        methods = {}
        for label, rows in groups.items():
            require_grid(rows)
            student = {metric: mean([value(row, metric) for row in rows]) for metric in METRICS}
            student['window_accuracy'] = [student.pop('window_' + str(i)) for i in range(4)]
            teacher_acc = mean([r['teacher']['accuracy'] for r in rows])
            ce_teacher_acc = mean([r['teacher']['accuracy'] for r in groups['CE']])
            if teacher_acc != ce_teacher_acc:
                raise ValueError('Teacher accuracy differs from frozen CE')
            methods[label] = dict(n=27, student=student,
                teacher=dict(accuracy=teacher_acc, balanced_accuracy=mean([r['teacher']['balanced_accuracy'] for r in rows]),
                             delta_vs_ce=0., exact_ce_predictions=True),
                rows=rows, diagnostics=aggregate_diagnostics(docs[label]),
                per_seed_accuracy={str(seed): mean([r['student']['accuracy'] for r in rows if r['seed'] == seed]) for seed in p.SEEDS},
                training_worker_seconds=sum(r.get('wall_seconds', 0.) for r in rows))
        comparisons = {'vs_' + label: {metric: paired(groups[V2], groups[label], metric) for metric in METRICS}
                       for label in ('CE', BASELINES[1], V1, 'v2 shuffled', 'v2 uniform')}
        decision = retention_decision(comparisons)
        vd, od = methods[V2]['diagnostics'], methods[V1]['diagnostics']
        late = [d for doc in docs[V2] for d in doc['diagnostics'] if d['epoch'] == 100]
        mechanism = dict(late_transfer_zero_all_runs=all(d['effective_weight'] == 0. and d['auxiliary_to_main_ratio'] == 0. for d in late),
            late_runs=len(late), gate_desaturation_claimed=False,
            v1_ratio_epoch20=od['20']['kd_to_main_ratio'], v1_ratio_epoch50=od['50']['kd_to_main_ratio'],
            v1_ratio_epoch100=od['100']['kd_to_main_ratio'], v2_ratio_epoch20=vd['20']['kd_to_main_ratio'],
            v2_ratio_epoch35=vd['35']['kd_to_main_ratio'], v2_ratio_epoch50=vd['50']['kd_to_main_ratio'],
            v2_ratio_epoch100=vd['100']['kd_to_main_ratio'],
            active_window_mean_ratio_within_predicted_0p5_to_1p5=all(.5 <= vd[str(e)]['kd_to_main_ratio'] <= 1.5 for e in (20, 35)),
            interpretation='The schedule shuts off student KD from epoch60. It does not change teacher/probe overfitting or prove an early validation peak. Active-window ratios are measured, not constrained by the schedule.')
        pairs[pair + '/' + ds] = dict(methods=methods, paired=comparisons, verdict=decision, mechanism=mechanism)
        for label, method in methods.items():
            student = method['student']
            csv_rows.append(dict(record_type='aggregate', pair=pair, dataset=ds, method=label,
                teacher_accuracy=method['teacher']['accuracy'], teacher_delta_vs_ce=method['teacher']['delta_vs_ce'],
                **{k: student[k] for k in ('accuracy', 'balanced_accuracy', 'cam_aux_accuracy', 'avg_head_accuracy')},
                **{'window_' + str(i): v for i, v in enumerate(student['window_accuracy'])}))
            for epoch, diagnostic in method['diagnostics'].items():
                if diagnostic['batches']:
                    csv_rows.append(dict(record_type='diagnostic', pair=pair, dataset=ds, method=label, epoch=epoch, **diagnostic))
            for row in method['rows']:
                csv_rows.append(dict(record_type='run', pair=pair, dataset=ds, method=label,
                    subject=row['subject'], seed=row['seed'], accuracy=row['student']['accuracy'],
                    balanced_accuracy=row['student']['balanced_accuracy'],
                    source=row.get('source', row.get('student_source'))['path']))
        for comparison, metrics in comparisons.items():
            for metric, stats in metrics.items():
                row = dict(record_type='paired', pair=pair, dataset=ds, method=V2, comparison=comparison, metric=metric)
                if stats is not None:
                    row.update(delta=stats['delta'], ci95_low=stats['ci95'][0], ci95_high=stats['ci95'][1],
                        pos=stats['pos'], zero=stats['zero'], neg=stats['neg'],
                        **{'subject_' + str(s): d for s, d in enumerate(stats['subject_deltas'])})
                csv_rows.append(row)
    resources['training_worker_seconds'] = total_seconds
    summary = dict(run_id='wcc_cam_kd_v2_100_v1', recipe='v2_decayed', complete_jobs=243,
        reused_v1_parity=parity, pairs=pairs, resources=resources,
        aggregation='Accuracy and Balanced Accuracy (%) on 0–100 scale; equal subject means per seed, then equal seeds 666,667,668; paired inference averages the three seeds within each of nine subjects',
        ci=dict(t_crit=T_CRIT, df=8, units='percentage points', multiplicity='unadjusted; joint predeclared retention requires all three positive lower endpoints'),
        schedule=dict(kd_weight=.25, temperature=4., warmup_epochs=5, ramp_epochs=10, hold_end_epoch=35, decay_end_epoch=60),
        baseline_definition='CE+CAM uses retained cam_only student and independent frozen CE teacher. CE, CAM and v1 were not rerun.',
        diagnostics_definition='One calibration training batch per epoch per run. Effective-weight KD gradient vs main CE at first trainable weight tensor; not a full-model norm and not CAM+KD/main. Missing cosine at zero gradient is null. Epoch35 is unavailable for v1.',
        limitations=['Historical CE/CAM auxiliary, average-head and four-window predictions are unavailable; report null without retraining or substituting the parity subset.',
            'The teacher follows the exact frozen CE trajectory; only its detached probe is additional. Low-entropy gates can remain saturated after KD shuts off.',
            'Calibration probe accuracy is a training-batch metric, not validation generalization. This experiment does not independently establish an early teacher validation peak.',
            'Average head uses argmax of mean main and CAM logits. CAM readout then averaging equals an average-feature linear classifier.',
            'Four feature-coordinate bins have nominal 0–1s,1–2s,2–3s,3–4s labels; receptive fields and global attention can span bins. No validated temporal localization claim.',
            'All outer-test comparisons are final evaluation/post-hoc description. No per-pair tuning or schedule selection was performed.',
            'v2 changes amplitude, start and stop jointly; this tests the combined predeclared fix and cannot isolate which change caused any accuracy difference.'],
        frozen_path=str(p.ROOT / 'frozen.json'), frozen_sha256=f.digest(frozen), generated_unix=time.time())
    p.REPORT.mkdir(parents=True, exist_ok=True)
    f.write_json(require_report_output(p.REPORT / 'summary.json'), summary)
    fields = list(dict.fromkeys(k for row in csv_rows for k in row))
    with require_report_output(p.REPORT / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(csv_rows)
    write_markdown(summary)
    f.write_json(p.ROOT / 'final_validation.json', dict(complete_jobs=243, reused_parity_passed=True,
        frozen_sha256=f.digest(frozen), reports={n: f.sha(p.REPORT / n) for n in ('summary.json', 'summary.csv', 'report.md')}))
    print(json.dumps({key: data['verdict'] for key, data in pairs.items()}, indent=2))
    return summary


def write_markdown(summary):
    lines = ['# WCC-KD v2: fixed windowed decay', '',
        'All 243 jobs completed and passed retained-prediction and identity checks. Frozen CE, matched CE+CAM and WCC-KD v1 were reused. The three-pair v1 zero-KD parity proof was revalidated.', '',
        summary['aggregation'] + '. Paired intervals use t(8)=2.306004; deltas and intervals are percentage points. Counts are pos/zero/neg.', '',
        'One schedule for every pair and arm: weight 0.25, T=4, warmup through epoch5, linear ramp through15, hold through35, cosine decay to zero at60, then pure CE+CAM. All teacher predictions exactly match frozen CE (delta_vs_ce=0.00%).']
    for key, pair in summary['pairs'].items():
        lines += ['', '## ' + key, '',
            '| Method | Teacher Acc | Teacher Δ CE | Main Acc | Main BAcc | CAM aux | Avg heads | 0–1s | 1–2s | 2–3s | 3–4s |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for label, method in pair['methods'].items():
            student = method['student']
            numbers = [method['teacher']['accuracy'], method['teacher']['delta_vs_ce']] + [student[k] for k in
                ('accuracy', 'balanced_accuracy', 'cam_aux_accuracy', 'avg_head_accuracy')] + student['window_accuracy']
            lines.append('| ' + ' | '.join([label] + [fmt(v) for v in numbers]) + ' |')
        lines += ['', '| v2 window_cam_kd comparison | Main Acc Δ [95% CI] (pos/zero/neg) | Main BAcc Δ [95% CI] (pos/zero/neg) |', '|---|---|---|']
        for label, stats in pair['paired'].items():
            lines.append('| ' + ' | '.join([label, stat(stats['accuracy']), stat(stats['balanced_accuracy'])]) + ' |')
        lines += ['', 'Per-subject deltas after averaging seeds (subjects 0..8):', '', '| Comparison | Accuracy deltas (pp) | Balanced Accuracy deltas (pp) |', '|---|---|---|']
        for label, stats in pair['paired'].items():
            lists = [', '.join(f'{v:+.4f}' for v in stats[m]['subject_deltas']) for m in ('accuracy', 'balanced_accuracy')]
            lines.append('| ' + ' | '.join([label] + lists) + ' |')
        lines += ['', '| Method | Epoch | Effective weight | KD loss | Shuffled loss | Mean gate | Probe Acc (%) | Grad cosine | KD/main ratio |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for label, method in pair['methods'].items():
            if label in BASELINES:
                continue
            for epoch, diag in method['diagnostics'].items():
                if epoch == '1':
                    continue
                values = ['N/A' if diag[k] is None else f'{diag[k]:.6f}' for k in DIAGNOSTICS]
                lines.append('| ' + ' | '.join([label, epoch] + values) + ' |')
        m = pair['mechanism']
        lines += ['', f'Verdict: **{pair["verdict"]["decision"]}**. The rule requires a strictly positive lower accuracy CI against CE+CAM, v2 shuffled and v2 uniform.', '',
            f'Gradient diagnostic: v1 epoch20/50/100 means = {m["v1_ratio_epoch20"]:.3f}/{m["v1_ratio_epoch50"]:.3f}/{m["v1_ratio_epoch100"]:.3f}; v2 epoch20/35/50/100 = {m["v2_ratio_epoch20"]:.3f}/{m["v2_ratio_epoch35"]:.3f}/{m["v2_ratio_epoch50"]:.3f}/{m["v2_ratio_epoch100"]:.3f}.', '',
            f'Zero late transfer verified for {m["late_runs"]}/27 epoch100 diagnostics: {m["late_transfer_zero_all_runs"]}. Epoch20 and35 mean ratios both in the predicted 0.5–1.5 range: {m["active_window_mean_ratio_within_predicted_0p5_to_1p5"]}. The schedule guarantees shutoff, not a gradient-ratio cap. Gate saturation/teacher overfitting itself is unchanged; their student KD gradient is zero after shutoff. Raw diagnostics, maxima/p95, seed results and all head/window contrasts are retained in JSON/CSV.']
    lines += ['', '## Interpretation and provenance', '', summary['diagnostics_definition'] + '.', '']
    lines += ['- ' + item for item in summary['limitations']]
    r = summary['resources']
    lines += ['', f'New training cost: {r["training_worker_seconds"]/3600:.2f} worker-hours; maximum local/shared workers at launch {r["max_local_workers_at_launch"]}/{r["max_shared_workers_at_launch"]}; minimum selected free VRAM {r["minimum_selected_free_mb"]} MiB. One CPU thread per worker, loader workers0, nice -n10, polling {r["poll_seconds"]:g}s.', '',
        f'Frozen configuration, native CE identities, v1 sources and prediction hashes: `{summary["frozen_path"]}`. External dispatcher/per-run logs and source records remain under that experiment root. Completed runs retain metrics and predictions and remove temporary resume states.', '']
    require_report_output(p.REPORT / 'report.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    report()
