"""Final-only WCC report: 324 validated jobs, frozen baselines, subject-paired CIs."""
from __future__ import annotations
import csv
import json
import math
import time
import numpy as np
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import window_class_cam_kd_protocol as p
from experiments.storage import require_report_output

BASELINES = ('CE', 'CE+CAM (cam_only)')
DIAGNOSTICS = ('kd_loss', 'shuffled_kd_loss', 'mean_gate', 'teacher_probe_acc', 'grad_cosine', 'auxiliary_to_main_ratio')
METRICS = ('accuracy', 'balanced_accuracy', 'cam_aux_accuracy', 'avg_head_accuracy', 'window_0', 'window_1', 'window_2', 'window_3')
T_CRIT = 2.306004


def value(row, key):
    if key.startswith('window_'):
        windows = row['student'].get('window_accuracy')
        return None if windows is None else windows[int(key[-1])]
    return row['student'].get(key)


def require_grid(rows):
    expected = {(s, z) for s in range(9) for z in p.SEEDS}
    if len(rows) != 27 or {(r['subject'], r['seed']) for r in rows} != expected:
        raise ValueError('Exactly one complete nine-subject, three-seed grid required')


def paired(left, right, metric='accuracy'):
    require_grid(left); require_grid(right)
    if any(value(r, metric) is None for r in left + right): return None
    differences = []
    for subject in range(9):
        a = np.mean([value(r, metric) for r in left if r['subject'] == subject])
        b = np.mean([value(r, metric) for r in right if r['subject'] == subject])
        d = float(a - b)
        differences.append(0. if abs(d) < 1e-10 else d)
    values = np.asarray(differences)
    mean = float(values.mean())
    if abs(mean) < 1e-10: mean = 0.
    margin = T_CRIT * float(values.std(ddof=1)) / math.sqrt(9)
    return dict(delta=mean, ci95=[mean - margin, mean + margin], subject_deltas=differences,
                pos=int(np.sum(values > 0)), zero=int(np.sum(values == 0)), neg=int(np.sum(values < 0)))


def aggregate_diagnostics(documents):
    output = {}
    for epoch in (10, 20, 50, 100):
        entries = [v for d in documents for v in d.get('diagnostics', []) if v['epoch'] == epoch]
        output[str(epoch)] = {k: float(np.mean([v[k] for v in entries if v.get(k) is not None]))
                             if any(v.get(k) is not None for v in entries) else None for k in DIAGNOSTICS}
        output[str(epoch)]['batches'] = len(entries)
    return output


def baseline_rows(frozen, pair, ds, kind):
    rows = []
    for subject in range(9):
        for seed in p.SEEDS:
            refs = frozen['references'][p.ref_key(pair, ds, subject, seed)]
            row = dict(subject=subject, seed=seed)
            for i, name in enumerate(pair.split('_')):
                role = 'student' if i else 'teacher'
                # cam_only is a single-model student reference. The independent
                # teacher for this experiment is CE, never its historical CAM peer.
                record = refs['cam_only'] if i and kind == BASELINES[1] else refs['ce'][name]
                p.verify_record(record)
                _, y, pred = p.prediction(record['path'], name)
                row[role] = p.metrics(y, pred)
                row[role + '_source'] = p.source_record(record['path'])
            row['student'].update(cam_aux_accuracy=None, avg_head_accuracy=None, window_accuracy=None)
            rows.append(row)
    return rows


def mean(values):
    return float(np.mean(values)) if all(v is not None for v in values) else None


def audit_resources(specs):
    events = [p.read(p.folder(s) / 'dispatch.json') for s in p.parity_jobs() + specs]
    for event in events:
        selected = event['selected_gpu']
        if (event['CPU_threads'] != 1 or event['interop_threads'] != 1 or event['dataloader_workers'] != 0 or
                event['nice'] != 10 or event['shared_workers_before'] >= 10 or
                event['local_workers_before'] >= (1 if event['spec']['parity'] else 4) or
                selected['free_mb'] < 8192 or selected['utilization_percent'] is None or
                (selected['utilization_percent'] >= 100 and selected['processes'] >= 3)):
            raise ValueError('Dispatch resource evidence violates policy')
    correction = p.ROOT / 'controller_restart.json'
    priority = p.read(correction) if correction.exists() else None
    return dict(effective_priority_audit=priority, dispatches=len(events), max_local_workers_at_launch=max(e['local_workers_before'] + 1 for e in events),
                max_shared_workers_at_launch=max(e['shared_workers_before'] + 1 for e in events),
                minimum_free_mb=min(e['selected_gpu']['free_mb'] for e in events),
                worker_limit=4, cpu_threads=1, interop_threads=1, dataloader_workers=0, nice=10, poll_seconds=10)


def report(frozen=None):
    frozen = p.read(p.ROOT / 'frozen.json') if frozen is None else frozen
    p.verify_frozen(frozen, allow_historical=True)
    parity = p.verify_parity(frozen)
    specs = p.all_jobs()
    missing = [s for s in specs if not p.validate_job(frozen, s)]
    if missing: raise ValueError(f'Final report requires all 324 jobs; missing {len(missing)}')
    resource_audit = audit_resources(specs)
    pairs = {}
    worker_seconds = 0.
    csv_rows = []
    for pair, ds in p.CASES:
        groups, documents = {}, {}
        for baseline in BASELINES:
            groups[baseline] = baseline_rows(frozen, pair, ds, baseline)
            documents[baseline] = []
        for arm in p.ARMS:
            rows, docs = [], []
            for spec in [s for s in specs if s['pair'] == pair and s['arm'] == arm]:
                doc = p.validate_result(frozen, spec)
                teacher, student = pair.split('_')
                rows.append(dict(subject=spec['subject'], seed=spec['seed'], teacher=doc['models'][teacher],
                                 student=doc['models'][student], source=p.source_record(p.folder(spec) / 'evaluation.json'),
                                 wall_seconds=doc['wall_seconds']))
                docs.append(doc)
                worker_seconds += doc['wall_seconds']
            groups[arm], documents[arm] = rows, docs
        results = {}
        for name, rows in groups.items():
            require_grid(rows)
            teacher_acc = mean([r['teacher']['accuracy'] for r in rows])
            student_values = {metric: mean([value(r, metric) for r in rows]) for metric in METRICS}
            results[name] = dict(n=27, teacher=dict(accuracy=teacher_acc,
                balanced_accuracy=mean([r['teacher']['balanced_accuracy'] for r in rows]),
                delta_vs_ce=teacher_acc - mean([r['teacher']['accuracy'] for r in groups['CE']]), exact_ce_predictions=True),
                student={k: v for k, v in student_values.items() if not k.startswith('window_')},
                paired={}, diagnostics=aggregate_diagnostics(documents[name]), rows=rows,
                per_seed_accuracy={str(seed): mean([r['student']['accuracy'] for r in rows if r['seed'] == seed]) for seed in p.SEEDS},
                training_worker_seconds=sum(r.get('wall_seconds', 0.) for r in rows))
            results[name]['student']['window_accuracy'] = [student_values['window_' + str(i)] for i in range(4)]
            for base in BASELINES:
                results[name]['paired']['vs_' + base] = {metric: paired(rows, groups[base], metric) for metric in METRICS}
        for arm in ('window_cam_kd', 'trial_to_window_kd'):
            controls = ('trial_to_window_kd', 'shuffled_window_kd', 'uniform_smooth') if arm == 'window_cam_kd' else ('shuffled_window_kd', 'uniform_smooth')
            for control in controls:
                results[arm]['paired']['vs_' + control] = {metric: paired(groups[arm], groups[control], metric) for metric in METRICS}
        decisions = {}
        for arm in ('window_cam_kd', 'trial_to_window_kd'):
            tests = results[arm]['paired']
            comparisons = ['vs_' + BASELINES[1], 'vs_shuffled_window_kd', 'vs_uniform_smooth']
            supported = all(tests[k]['accuracy']['ci95'][0] > 0 for k in comparisons)
            boundary = {k: {str(i): tests[k]['window_' + str(i)] for i in (0, 3)}
                        for k in ('vs_shuffled_window_kd', 'vs_uniform_smooth')}
            decisions[arm] = dict(causal_increment_over_cam_and_controls_supported=supported,
                decision='retain on this fixed comparison' if supported else 'incremental causal gain not established; do not retain as validated improvement',
                comparisons_required=comparisons, boundary_window_vs_controls=boundary,
                boundary_interpretation={str(i): dict(mean_positive_against_both_controls=all(boundary[k][str(i)]['delta'] > 0 for k in boundary),
                    lower_ci_positive_against_both_controls=all(boundary[k][str(i)]['ci95'][0] > 0 for k in boundary)) for i in (0, 3)},
                boundary_improvement_vs_full_cam_baseline='unavailable: historical matched CAM window predictions were not retained')
        decisions['window_specificity_supported'] = (decisions['window_cam_kd']['causal_increment_over_cam_and_controls_supported'] and
            results['window_cam_kd']['paired']['vs_trial_to_window_kd']['accuracy']['ci95'][0] > 0)
        # The authorized zero-KD run provides one exact CAM anchor, not 27 baseline reruns.
        anchor = p.validate_result(frozen, p.job(pair, ds, 'window_cam_kd', 0, 666, True))['models'][pair.split('_')[1]]
        anchor_windows = anchor['window_accuracy']
        anchor_description = dict(subject=0, seed=666, cam_zero_kd_windows=anchor_windows,
            scope='single parity anchor, descriptive only; not the nine-subject three-seed CAM window baseline',
            arms={arm: dict(window_accuracy=next(r for r in groups[arm] if r['subject']==0 and r['seed']==666)['student']['window_accuracy'],
                delta_vs_cam_anchor=[a-b for a,b in zip(next(r for r in groups[arm] if r['subject']==0 and r['seed']==666)['student']['window_accuracy'], anchor_windows)])
                for arm in p.ARMS})
        pairs[pair + '/' + ds] = dict(pair=pair, dataset=ds, methods=results, decisions=decisions, parity_anchor=anchor_description)
        for name, data in results.items():
            csv_rows.append(dict(record_type='aggregate', pair=pair, dataset=ds, method=name,
                teacher_accuracy=data['teacher']['accuracy'], teacher_delta_vs_ce=data['teacher']['delta_vs_ce'],
                **{k:data['student'][k] for k in ('accuracy','balanced_accuracy','cam_aux_accuracy','avg_head_accuracy')},
                **{'window_'+str(i):v for i,v in enumerate(data['student']['window_accuracy'])}))
            for comparison, metrics in data['paired'].items():
                for metric, stats in metrics.items():
                    row = dict(record_type='paired', pair=pair, dataset=ds, method=name, comparison=comparison, metric=metric)
                    if stats is not None:
                        row.update(delta=stats['delta'], ci95_low=stats['ci95'][0], ci95_high=stats['ci95'][1],
                            pos=stats['pos'],zero=stats['zero'],neg=stats['neg'],
                            **{'subject_'+str(s):d for s,d in enumerate(stats['subject_deltas'])})
                    csv_rows.append(row)
            if name in p.ARMS:
                for epoch, diag in data['diagnostics'].items():
                    csv_rows.append(dict(record_type='diagnostic',pair=pair,dataset=ds,method=name,epoch=epoch,**diag))
    resource_audit['training_worker_seconds'] = worker_seconds
    summary = dict(run_id='wcc_cam_kd_100_v1', complete_jobs=324, parity=parity, pairs=pairs,
                   aggregation='Accuracy/Balanced Accuracy (%) on 0–100 scale; equal subject means within seed, equal seeds 666,667,668; paired inference uses 9 subject deltas after seed averaging',
                   ci=dict(t_crit=T_CRIT, df=8, units='percentage points', multiplicity='unadjusted descriptive 95% t-CIs; predeclared joint retention requires all three contrasts positive'),
                   baseline_definition='CE+CAM row combines the retained single-model cam_only student with the independently retained frozen CE teacher; the historical CAM-supervised teacher is not relabeled as CE',
                   average_head_definition='argmax of (main logits + auxiliary CAM logits)/2',
                   windows='adaptive average pooling to 4 feature-coordinate bins labelled nominal 0–1s,1–2s,2–3s,3–4s; receptive fields/global attention may span bins',
                   diagnostics_definition='one calibration training batch per run per epoch; gradient cosine/ratio compare effective-weight KD to main CE, not total CAM+KD; epoch 10 weight is zero and cosine null',
                   limitations=['Historical CE/CAM auxiliary, average-head and window predictions are unavailable. Those aggregate fields are null, never inferred from another recipe or the parity subset.',
                      'The full matched CAM boundary-window gain cannot be established from retained baselines. Controls permit arm-to-arm boundary comparisons; the single s0/666 parity anchor is descriptive only.',
                      'Outer test results are final evaluation and post-hoc description; no parameters selected from these results.',
                      'Confidence gating uses teacher T=1 entropy; transfer temperature is 4. Low entropy is not proof of correctness or calibrated uncertainty.',
                      'CAM is a pointwise linear readout averaged over time, equivalent to a linear average-feature classifier. Bin accuracy alone does not validate temporal localization.'],
                   resources=resource_audit, frozen_sha256=f.digest(frozen), frozen_path=str(p.ROOT/'frozen.json'), generated_unix=time.time())
    # No final report directory is created until all jobs and evidence pass.
    p.REPORT.mkdir(parents=True, exist_ok=True)
    f.write_json(require_report_output(p.REPORT/'summary.json'), summary)
    fields = list(dict.fromkeys(k for row in csv_rows for k in row))
    with require_report_output(p.REPORT/'summary.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(csv_rows)
    write_markdown(summary)
    f.write_json(p.ROOT/'final_validation.json',dict(complete_jobs=324,parity_passed=True,frozen_sha256=f.digest(frozen),
        reports={name:f.sha(p.REPORT/name) for name in ('summary.json','summary.csv','report.md')}))
    print(json.dumps({key: data['decisions'] for key,data in pairs.items()},indent=2))
    return summary


def fmt(number):
    return 'N/A' if number is None else f'{number:.2f}'


def stat(values):
    if values is None: return 'N/A'
    return f'{values["delta"]:+.2f} [{values["ci95"][0]:+.2f}, {values["ci95"][1]:+.2f}] ({values["pos"]}/{values["zero"]}/{values["neg"]})'


def write_markdown(summary):
    lines = ['# WCC-KD minimal decisive validation', '', 'All 324 full jobs and three 100-epoch zero-KD parity jobs completed. No CE/CAM baselines were rerun.', '',
        summary['aggregation']+'. Paired Δ and confidence intervals are percentage points, t(8)=2.306004. Counts are positive/zero/negative subject deltas. Intervals are unadjusted.', '',
        summary['baseline_definition']+'. All experimental teacher predictions exactly equal their frozen CE records (Δ=0.00%).', '',
        '| Parity pair | Teacher vs CE | Student vs matched CAM |', '|---|---|---|']
    for row in summary['parity']['rows']:
        c=list(row['comparisons'].values())
        lines.append(f'| {row["pair"]}/{row["dataset"]} | {c[0]["differing_predictions"]} differing | {c[1]["differing_predictions"]} differing |')
    for key, pair in summary['pairs'].items():
        lines += ['', '## '+key, '', '| Method | Teacher Acc | Teacher Δ CE | Main Acc | Main BAcc | CAM aux | Average heads | 0–1s | 1–2s | 2–3s | 3–4s |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for name, data in pair['methods'].items():
            student=data['student']
            numbers=[data['teacher']['accuracy'],data['teacher']['delta_vs_ce']]+[student[k] for k in ('accuracy','balanced_accuracy','cam_aux_accuracy','avg_head_accuracy')]+student['window_accuracy']
            lines.append('| '+' | '.join([name]+[fmt(v) for v in numbers])+' |')
        lines += ['', '| Method | Comparison | Main accuracy Δ [95% CI] (pos/zero/neg) | Balanced accuracy Δ [95% CI] (pos/zero/neg) |', '|---|---|---|---|']
        for name, data in pair['methods'].items():
            if name not in p.ARMS: continue
            for comparison, vals in data['paired'].items():
                lines.append('| '+' | '.join([name,comparison,stat(vals['accuracy']),stat(vals['balanced_accuracy'])])+' |')
        lines += ['', '| Arm | Epoch | KD loss | Shuffled loss | Mean gate | Probe Acc (%) | Grad cosine | KD/main grad ratio |', '|---|---:|---:|---:|---:|---:|---:|---:|']
        for name, data in pair['methods'].items():
            if name not in p.ARMS: continue
            for epoch, diag in data['diagnostics'].items():
                lines.append('| '+' | '.join([name,epoch]+['N/A' if diag[k] is None else f'{diag[k]:.6f}' for k in DIAGNOSTICS])+' |')
        lines += ['', 'Boundary window comparisons (full 27 runs per arm):', '', '| Arm | Control | 0–1s Δ [95% CI] (pos/zero/neg) | 3–4s Δ [95% CI] (pos/zero/neg) |', '|---|---|---|---|']
        for arm in ('window_cam_kd','trial_to_window_kd'):
            for control in ('shuffled_window_kd','uniform_smooth'):
                vals=pair['methods'][arm]['paired']['vs_'+control]
                lines.append('| '+' | '.join([arm,control,stat(vals['window_0']),stat(vals['window_3'])])+' |')
        for arm in ('window_cam_kd','trial_to_window_kd'):
            decision=pair['decisions'][arm]
            lines += ['', f'{arm}: {decision["decision"]}.']
            for index, interpretation in decision['boundary_interpretation'].items():
                label = '0–1s' if index == '0' else '3–4s'
                positive = interpretation['mean_positive_against_both_controls']
                supported = interpretation['lower_ci_positive_against_both_controls']
                lines.append(f'{label} boundary vs both controls: positive mean differences {positive}; positive lower 95% CI endpoints {supported}. Comparison with the full CAM boundary baseline remains unavailable.')
        lines += ['', 'Window-specific benefit beyond trial broadcast: '+('supported' if pair['decisions']['window_specificity_supported'] else 'not established')+'.', '',
                  'Boundary improvement over the full matched CE+CAM cohort is unavailable because its window predictions were not retained. No substitute baseline was trained.', '',
                  'Parity anchor s0/666 only: CAM window accuracies '+', '.join(fmt(v) for v in pair['parity_anchor']['cam_zero_kd_windows'])+'%. This single run is descriptive and excluded from aggregate baseline windows.']
        for arm, data in pair['parity_anchor']['arms'].items():
            lines.append(f'- {arm} anchor window deltas: '+', '.join(f'{v:+.2f}' for v in data['delta_vs_cam_anchor'])+' pp.')
    lines += ['', '## Interpretation and limits', '', 'A gain is retained only if the lower paired 95% CI is positive against student CE+CAM, shuffled targets and uniform smoothing. Window-specific knowledge additionally requires superiority to trial broadcast. Any failed or uncertain contrast prevents a causal-gain claim.', '']
    lines += ['- '+item for item in summary['limitations']]
    lines += ['', summary['windows']+'.', '', summary['diagnostics_definition']+'.', '',
              f'Training cost: {summary["resources"]["training_worker_seconds"]/3600:.2f} worker-hours across full runs; maximum local/shared workers at launch {summary["resources"]["max_local_workers_at_launch"]}/{summary["resources"]["max_shared_workers_at_launch"]}; minimum selected free VRAM {summary["resources"]["minimum_free_mb"]} MiB. One CPU thread, no loader workers, nice -n 10 launch command and 10-second polling.', '',
              f'Frozen code, native recipes, input/split identities, pretrained weight hashes and source predictions: `{summary["frozen_path"]}`. Per-run sources, seed stability, all nine subject deltas, auxiliary/window contrasts and diagnostics are in summary.json and summary.csv. Dispatch logs and temporary resume states are external; completed jobs retain no trained weights.', '']
    if summary['resources'].get('effective_priority_audit'):
        lines += ['Execution priority note: all workers used the requested nice -n 10 command; the already-niced controller caused observed effective worker nice 19. The attempted dispatcher-only pause was ineffective; training workers were left intact. This reduces scheduling priority and does not alter optimizer, batch/update or RNG identities.', '']
    require_report_output(p.REPORT/'report.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    report()
