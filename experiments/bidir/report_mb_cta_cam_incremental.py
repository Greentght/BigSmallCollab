"""Final-only, prediction-validated incremental CAM report; never trains models."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from experiments.bidir import fixed_fewshot as f
from experiments.bidir import mb_cta_cam_incremental as p
from experiments.storage import require_report_output

DIAGNOSTICS = ('real_loss', 'sample_shuffled_loss', 'time_shifted_loss', 'class_temporal_corr',
               'teacher_entropy', 'student_entropy', 'auxiliary_to_main_ratio', 'grad_cosine')
BASELINES = ('CE', 'CE+CAM (cam_only)', 'CE+MB-CTA (native)')
T_CRIT = 2.306004


def paired(left, right, metric='accuracy', role='student'):
    """Independent units are subjects, after equal averaging of the three seeds."""
    differences = []
    for subject in range(9):
        a = np.mean([r[role][metric] for r in left if r['subject'] == subject])
        b = np.mean([r[role][metric] for r in right if r['subject'] == subject])
        delta = float(a - b)
        differences.append(0. if abs(delta) < 1e-10 else delta)
    values = np.asarray(differences)
    mean = float(values.mean())
    if abs(mean) < 1e-10:
        mean = 0.
    margin = T_CRIT * float(values.std(ddof=1)) / math.sqrt(9)
    return dict(delta=mean, ci95=[mean - margin, mean + margin], subject_deltas=differences,
                pos=int(np.sum(values > 0)), zero=int(np.sum(values == 0)), neg=int(np.sum(values < 0)))


def aggregate_diagnostics(documents):
    result = {}
    for epoch in (10, 50, 100):
        probes = [v for d in documents for v in d.get('probes', []) if v['epoch'] == epoch and v['model'] == 'ifnet']
        result[str(epoch)] = {}
        for key in DIAGNOSTICS:
            source = 'cosine' if key == 'grad_cosine' else key
            values = [v[source] for v in probes if v.get(source) is not None]
            result[str(epoch)][key] = float(np.mean(values)) if values else None
        result[str(epoch)]['batches'] = len(probes)
    return result


def collect_reference(frozen, kind):
    records, documents = [], []
    for subject in range(9):
        for seed in p.SEEDS:
            sources = frozen['references'][f'{subject}:{seed}']
            doc = None
            row = dict(subject=subject, seed=seed)
            for role, name in (('teacher', 'cbramod'), ('student', 'ifnet')):
                record = sources['ce'][name] if kind == 'CE' else sources['cam_only' if kind == BASELINES[1] else 'native']
                doc = p.validate_record(record)
                _, y, pred = p.prediction(record['path'], name)
                row[role] = p.metrics(y, pred)
                row[role]['cam_aux_accuracy'] = None
                row[role + '_source'] = record
                if kind != 'CE':
                    # Older few-shot artifacts keep metrics under the architecture names.
                    for metric in ('accuracy', 'balanced_accuracy'):
                        if not np.isclose(row[role][metric], doc['models'][name][metric], rtol=0, atol=1e-10):
                            raise ValueError('Historical reference metric differs from predictions')
                ce_u, ce_y, ce_pred = p.prediction(sources['ce'][name]['path'], name)
                u, _, _ = p.prediction(record['path'], name)
                if not np.array_equal(u, ce_u) or not np.array_equal(y, ce_y):
                    raise ValueError('Reference trial order differs')
                if role == 'teacher' and kind != BASELINES[1] and not np.array_equal(pred, ce_pred):
                    raise ValueError('CE/native reference teacher differs from CE predictions')
            row['wall_seconds'] = None if kind == 'CE' else doc.get('wall_seconds', doc.get('training_wall_seconds'))
            records.append(row)
            if kind == BASELINES[2]: documents.append(doc)
    return records, aggregate_diagnostics(documents)


def report(frozen=None):
    frozen = p.read(p.ROOT / 'frozen.json') if frozen is None else frozen
    parity = p.verify_parity(frozen)
    for relative, expected in frozen['code_sha256'].items():
        if f.sha(f.ROOT / relative) != expected:
            raise ValueError('Training dependency changed since freeze: ' + relative)
    specs = [p.job(arm, subject, seed) for arm in p.ARMS for subject in range(9) for seed in p.SEEDS]
    missing = [str(p.folder(s)) for s in specs if not p.validate_job(frozen, s)]
    if missing:
        raise ValueError(f'Final report requires all 162 jobs; missing {len(missing)}')
    groups, diagnostics = {}, {}
    for name in BASELINES:
        groups[name], diagnostics[name] = collect_reference(frozen, name)
    for arm in p.ARMS:
        rows, documents = [], []
        for spec in (s for s in specs if s['arm'] == arm):
            path = p.folder(spec) / 'evaluation.json'
            doc = p.read(path)
            rows.append(dict(subject=spec['subject'], seed=spec['seed'], teacher=doc['models']['cbramod'],
                             student=doc['models']['ifnet'], source=p.source_record(path), wall_seconds=doc['wall_seconds']))
            documents.append(doc)
        groups[arm], diagnostics[arm] = rows, aggregate_diagnostics(documents)
    results = {}
    for name, rows in groups.items():
        if len(rows) != 27 or len({(r['subject'], r['seed']) for r in rows}) != 27:
            raise ValueError('Missing/duplicate subject-seed source')
        summary = dict(n=27, teacher={}, student={}, paired={}, diagnostics=diagnostics[name])
        for role in ('teacher', 'student'):
            for metric in ('accuracy', 'balanced_accuracy', 'cam_aux_accuracy'):
                values = [r[role].get(metric) for r in rows]
                summary[role][metric] = float(np.mean(values)) if all(v is not None for v in values) else None
        summary['teacher']['delta_vs_ce'] = summary['teacher']['accuracy'] - float(np.mean([r['teacher']['accuracy'] for r in groups['CE']]))
        summary['teacher']['exact_ce_predictions'] = name != BASELINES[1]
        summary['teacher']['paired_vs_ce'] = {metric: paired(rows, groups['CE'], metric, role='teacher')
                                               for metric in ('accuracy', 'balanced_accuracy')}
        for reference in ('CE', BASELINES[1]):
            summary['paired']['vs_' + reference] = {m: paired(rows, groups[reference], m) for m in ('accuracy', 'balanced_accuracy')}
        if name.endswith('_real'):
            family = name.split('_')[0]
            for control in ('uniform', 'shuffled'):
                summary['paired']['real_vs_' + control] = {
                    m: paired(rows, groups[family + '_' + control], m) for m in ('accuracy', 'balanced_accuracy')}
        summary['per_seed_accuracy'] = {str(seed): float(np.mean([r['student']['accuracy'] for r in rows if r['seed'] == seed])) for seed in p.SEEDS}
        walls = [r['wall_seconds'] for r in rows if r['wall_seconds'] is not None]
        summary['training_wall_seconds_sum'] = float(sum(walls)) if walls else None
        summary['training_wall_seconds_mean'] = float(np.mean(walls)) if walls else None
        summary['records'] = rows
        results[name] = summary
    decisions = {}
    for family in ('head', 'native'):
        real = results[family + '_real']
        comparisons = [real['paired'][key]['accuracy'] for key in ('vs_' + BASELINES[1], 'real_vs_uniform', 'real_vs_shuffled')]
        if all(c['ci95'][0] > 0 for c in comparisons):
            decision = 'incremental sample-specific benefit supported by all three marginal paired intervals'
        elif comparisons[0]['ci95'][1] < 0:
            decision = 'harmful relative to CAM; remove this transfer mode'
        elif comparisons[0]['delta'] <= 0:
            decision = 'no observed incremental gain over CAM; retention unsupported'
        else:
            decision = 'positive incremental mean but causal incremental benefit remains inconclusive'
        decisions[family] = decision
    dispatches = [json.loads(line) for line in (p.ROOT / 'dispatch_events.jsonl').read_text().splitlines()]
    sweep_dispatches = [d for d in dispatches if not d['spec']['parity']]
    resource_audit = dict(dispatches=len(sweep_dispatches), workers_limit=4, shared_limit=10,
                          min_poll_seconds=10, nice=10, CPU_threads=1, interop_threads=1, dataloader_workers=0,
                          min_free_mb_observed=min(d['selected_gpu']['free_mb'] for d in sweep_dispatches),
                          max_local_workers_at_launch=max(d.get('local_workers_before', 0) + 1 for d in sweep_dispatches),
                          max_shared_workers_at_launch=max(d.get('shared_workers_before', 0) + 1 for d in sweep_dispatches),
                          gpus=sorted({d['selected_gpu']['gpu'] for d in sweep_dispatches}),
                          training_worker_seconds=sum(results[arm]['training_wall_seconds_sum'] for arm in p.ARMS),
                          first_dispatch_unix=min(d['updated_unix'] for d in sweep_dispatches),
                          final_evaluation_mtime_unix=max((p.folder(spec) / 'evaluation.json').stat().st_mtime for spec in specs))
    if (resource_audit['min_free_mb_observed'] < 8192 or resource_audit['max_local_workers_at_launch'] > 4 or
            resource_audit['max_shared_workers_at_launch'] > 10):
        raise ValueError('Recorded dispatch exceeded resource policy')
    summary = dict(status='complete', completed_jobs=162, expected_jobs=162, pair=p.PAIR, dataset=p.DATASET,
                   epochs=100, seeds=list(p.SEEDS), subjects=list(range(9)), parity=parity,
                   frozen_sha256=f.digest(frozen), parameters=frozen['parameters'], results=results,
                   resource_audit=resource_audit, reporter_sha256=f.sha(Path(__file__)),
                   decisions=decisions, t_crit=T_CRIT,
                   aggregation='Equal mean over subjects within each seed, then equal mean over seeds; paired units are subject seed-means.',
                   confidence='Marginal, unadjusted 95% t intervals; no outer-test tuning; two predeclared transfer modes.',
                   limitations=[
                       'Historical cam_only teacher had its own CAM supervision; its original teacher result is retained and is not a frozen-CE teacher.',
                       'Historical CAM auxiliary test predictions were not retained; cam_aux_accuracy is unavailable for that baseline.',
                       'CE and native-only MB-CTA have no student auxiliary CAM head.',
                       'Epoch diagnostics sample the first calibration training batch per job, not held-out validation or test.',
                       'For uniform/shuffled arms, real_loss means the actual optimized target loss; corruption diagnostics use that target.',
                       'Gradient ratios/cosines compare MB-CTA to main CE on the first backbone matrix; CAM CE is separate.',
                       'Historical native MB-CTA retained no resolved training identity; saved settings, aligned predictions and exact CE teacher predictions are verified, without upgrading its provenance.',
                       'All six new arms retain the same 130-parameter student CAM readout and five detached teacher probes (44,010 parameters); native decomposition adds no parameters.',
                       'Controls preserve the optimization recipe but do not equalize auxiliary gradient magnitude; clipping interactions remain an alternative to a unique temporal-localization explanation.',
                       'One pair/dataset and marginal intervals do not establish generalization or a validated temporal localization mechanism.'])
    p.REPORT.mkdir(parents=True, exist_ok=True)
    f.write_json(require_report_output(p.REPORT / 'summary.json'), summary)
    table_rows = []
    for name, data in results.items():
        row = dict(method=name, teacher_accuracy=data['teacher']['accuracy'], teacher_delta_vs_ce=data['teacher']['delta_vs_ce'],
                   student_accuracy=data['student']['accuracy'], student_balanced_accuracy=data['student']['balanced_accuracy'],
                   cam_aux_accuracy=data['student']['cam_aux_accuracy'], training_seconds=data['training_wall_seconds_sum'])
        for comparison, value in data['paired'].items():
            for metric, stat in value.items():
                prefix = comparison + '_' + metric
                row.update({prefix + '_delta': stat['delta'], prefix + '_ci_low': stat['ci95'][0], prefix + '_ci_high': stat['ci95'][1],
                            prefix + '_pos': stat['pos'], prefix + '_zero': stat['zero'], prefix + '_neg': stat['neg'],
                            prefix + '_subject_deltas': json.dumps(stat['subject_deltas'])})
        for epoch, values in data['diagnostics'].items():
            row.update({f'epoch_{epoch}_{key}': values[key] for key in DIAGNOSTICS})
        table_rows.append(row)
    columns = list(dict.fromkeys(k for row in table_rows for k in row))
    with require_report_output(p.REPORT / 'summary.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader(); writer.writerows(table_rows)
    def fmt(v): return 'N/A' if v is None else f'{v:.2f}'
    def stat(v): return f'{v["delta"]:+.2f} [{v["ci95"][0]:+.2f}, {v["ci95"][1]:+.2f}] ({v["pos"]}/{v["zero"]}/{v["neg"]})'
    lines = ['# CE + CAM + MB-CTA: final incremental experiment', '',
             'All 162 jobs completed (9 subjects × 3 seeds × 6 arms), 100 epochs, 30/70 few-shot, ce_rng_replay.', '',
             'Both zero-transfer parity checks passed: exact retained IFNet cam_only and CBraMod CE prediction arrays, UID order and labels. No baseline was rerun.', '',
             'Accuracy and balanced accuracy are percentages; differences and confidence limits are percentage points. Subject deltas average the three seeds first; t critical = 2.306004 (df=8). Intervals are marginal and unadjusted.', '',
             '| Method | Teacher Acc | Teacher ΔCE | IFNet fc Acc | IFNet fc BA | CAM aux Acc |',
             '|---|---:|---:|---:|---:|---:|']
    for name, d in results.items():
        lines.append(f'| {name} | {fmt(d["teacher"]["accuracy"])} | {fmt(d["teacher"]["delta_vs_ce"])} | {fmt(d["student"]["accuracy"])} | {fmt(d["student"]["balanced_accuracy"])} | {fmt(d["student"]["cam_aux_accuracy"])} |')
    lines += ['', 'All six new arms have exact CE teacher predictions (Δ=0.00). The historical cam_only teacher row retains its actual separate CAM-supervised trajectory; it is not the teacher used in this transfer experiment. Historical auxiliary CAM test predictions are unavailable.', '',
              '| Method | vs CE: Δ [95% CI] (pos/zero/neg) | vs CAM: Δ [95% CI] (pos/zero/neg) |', '|---|---|---|']
    for name, d in results.items():
        lines.append(f'| {name} | {stat(d["paired"]["vs_CE"]["accuracy"])} | {stat(d["paired"]["vs_" + BASELINES[1]]["accuracy"])} |')
    lines += ['', '| Real transfer | vs uniform | vs shuffled |', '|---|---|---|']
    for family in ('head', 'native'):
        d = results[family + '_real']['paired']
        lines.append(f'| {family} | {stat(d["real_vs_uniform"]["accuracy"])} | {stat(d["real_vs_shuffled"]["accuracy"])} |')
    lines += ['', 'Paired subject-level deltas, including balanced accuracy, are stored without presentation rounding in summary.json and summary.csv.', '',
              '| Arm | Epoch | Real loss | Shuffled loss | Shifted loss | Corr | Teacher entropy | Student entropy | Grad ratio | Grad cosine |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, d in results.items():
        if name in BASELINES[:2]: continue
        for epoch, values in d['diagnostics'].items():
            cells = ['N/A' if values[k] is None else f'{values[k]:.6f}' for k in DIAGNOSTICS]
            lines.append('| ' + ' | '.join([name, epoch] + cells) + ' |')
    lines += ['', 'Diagnostics average one calibration training batch per run at each epoch. Uniform/shuffled losses refer to the target actually optimized. Gradient measurements compare weighted transfer against main CE; they are descriptive, not causal proof.', '', '## Decision', '']
    for family, decision in decisions.items():
        d = results[family + '_real']
        lines += [f'{family}: {decision}. Main accuracy {d["student"]["accuracy"]:.2f}%; incremental vs CAM {stat(d["paired"]["vs_" + BASELINES[1]]["accuracy"])}.', '']
    supported = [family for family, decision in decisions.items() if decision.startswith('incremental sample-specific benefit supported')]
    overall = ('Modes meeting the predeclared incremental evidence rule: ' + ', '.join(supported) + '.' if supported else
               'Neither transfer mode demonstrates genuine causal incremental gain over matched CAM under the predeclared rule. The current evidence does not justify retaining MB-CTA on top of CAM as a demonstrated improvement.')
    lines += [overall, '', 'The predeclared retention rule requires a positive lower CI endpoint against CAM and both controls. No additional tuning or test-driven variant was run. A positive auxiliary-label supervision result alone does not show transferred peer knowledge.', '', '## Provenance and limitations', '']
    lines += ['- ' + value for value in summary['limitations']]
    lines += ['', f'New-arm training cost: {resource_audit["training_worker_seconds"] / 3600:.2f} worker-hours (sum of per-worker measured training/evaluation time).',
              f'Dispatch audit: {resource_audit["dispatches"]} launches; maximum local/shared workers at launch {resource_audit["max_local_workers_at_launch"]}/{resource_audit["max_shared_workers_at_launch"]}; minimum selected free VRAM {resource_audit["min_free_mb_observed"]} MiB.',
              '', f'Frozen source and code manifest: `{p.ROOT / "frozen.json"}`.', f'Parity evidence: `{p.ROOT / "parity/verification.json"}`.',
              f'Dispatch events and worker logs: `{p.ROOT}`. Per-run source hashes and predictions are referenced in summary.json.', '',
              'New arms use the same teacher/student models and auxiliary head parameter count. All workers use one numerical CPU thread and nice 10, at most four local workers, a shared ten-worker limit, dynamic utilization-first GPUs and an 8-GiB free-memory guard.', '']
    require_report_output(p.REPORT / 'report.md').write_text('\n'.join(lines))
    print(json.dumps(dict(decisions=decisions, accuracy={k: v['student']['accuracy'] for k, v in results.items()}), indent=2))
    return summary


if __name__ == '__main__':
    report()
