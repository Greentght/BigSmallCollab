"""Report generator for CBraMod + TASTEFUL two-level alignment pilot."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from scipy import stats

from experiments.bidir import fixed_fewshot as f
from experiments.bidir import tasteful_pilot_protocol as p
from experiments.storage import require_report_output


def _seed_subject_mean(rows: dict[tuple[int, int], float]) -> float:
    by_seed = [np.mean([rows[(s, z)] for s in p.SUBJECTS]) for z in p.SEEDS]
    return float(np.mean(by_seed))


def _paired_stats(a_rows: dict[tuple[int, int], float], b_rows: dict[tuple[int, int], float]) -> dict:
    diffs = np.array([
        np.mean([a_rows[(s, z)] - b_rows[(s, z)] for z in p.SEEDS])
        for s in p.SUBJECTS
    ], dtype=np.float64)
    mean = float(diffs.mean())
    sd = float(diffs.std(ddof=1))
    se = sd / math.sqrt(len(diffs))
    t_crit = float(stats.t.ppf(0.975, df=len(diffs) - 1))
    lo, hi = mean - t_crit * se, mean + t_crit * se
    pos = int((diffs > 1e-9).sum())
    neg = int((diffs < -1e-9).sum())
    zero = len(diffs) - pos - neg
    return dict(delta=mean, ci_low=lo, ci_high=hi, pos=pos, zero=zero, neg=neg, sd=sd)


def _baseline_rows(frozen: dict, pair: str, dataset: str) -> dict[str, dict[str, dict[tuple[int, int], float]]]:
    student = pair.split('_')[1]
    out: dict[str, dict[str, dict[tuple[int, int], float]]] = {
        'teacher_ce': dict(accuracy={}, balanced_accuracy={}),
        'student_ce': dict(accuracy={}, balanced_accuracy={}),
        'direct_fc_kd_gated': dict(accuracy={}, balanced_accuracy={}),
        'aux_fc_kd_folded': dict(accuracy={}, balanced_accuracy={}),
        'wcc_no_cam_folded': dict(accuracy={}, balanced_accuracy={}),
    }
    for s in p.SUBJECTS:
        for z in p.SEEDS:
            ref_entry = frozen['references'][p.ref_key(pair, dataset, s, z)]
            for role, name in (('teacher_ce', 'cbramod'), ('student_ce', student)):
                _, y, pred = p.prediction(ref_entry['ce'][name]['path'], name)
                m = p.metrics(y, pred)
                out[role]['accuracy'][(s, z)] = m['accuracy']
                out[role]['balanced_accuracy'][(s, z)] = m['balanced_accuracy']
            for arm in ('direct_fc_kd_gated', 'aux_fc_kd_folded', 'wcc_no_cam_folded'):
                rec = ref_entry['baselines'][arm]
                _, y, pred = p.prediction(rec['path'], rec['endpoint'])
                m = p.metrics(y, pred)
                out[arm]['accuracy'][(s, z)] = m['accuracy']
                out[arm]['balanced_accuracy'][(s, z)] = m['balanced_accuracy']
    return out


def report(frozen: dict, allow_partial: bool = False) -> dict:
    p.REPORT.mkdir(parents=True, exist_ok=True)

    # Stage 1 aggregation
    s1_docs = {}
    for spec in p.all_stage1_jobs():
        if p.validate_job(frozen, spec):
            s1_docs[(spec['subject'], spec['seed'])] = p.read(p.folder(spec) / 'evaluation.json')

    stage1_complete = len(s1_docs) == len(p.all_stage1_jobs())
    stage1_summary = {}
    if stage1_complete:
        for key in ('cbramod', 't1_tasteful', 't2_frozen_tasteful'):
            acc_map = {k: doc['models'][key]['accuracy'] for k, doc in s1_docs.items()}
            bacc_map = {k: doc['models'][key]['balanced_accuracy'] for k, doc in s1_docs.items()}
            row = dict(
                accuracy=_seed_subject_mean(acc_map),
                balanced_accuracy=_seed_subject_mean(bacc_map),
            )
            if key != 'cbramod':
                skey = 't1_test' if key == 't1_tasteful' else 't2_test'
                ckey = 't1_cal' if key == 't1_tasteful' else 't2_cal'
                row['cal_core_roi'] = float(np.mean([doc['saliency'][ckey]['core_motor_roi_mass'] for doc in s1_docs.values()]))
                row['cal_broad_roi'] = float(np.mean([doc['saliency'][ckey]['broad_motor_roi_mass'] for doc in s1_docs.values()]))
                row['test_core_roi'] = float(np.mean([doc['saliency'][skey]['core_motor_roi_mass'] for doc in s1_docs.values()]))
                row['test_broad_roi'] = float(np.mean([doc['saliency'][skey]['broad_motor_roi_mass'] for doc in s1_docs.values()]))
                row['cal_ch_ent_ratio'] = float(np.mean([doc['saliency'][ckey]['channel_entropy_ratio'] for doc in s1_docs.values()]))
                row['cal_t_ent_ratio'] = float(np.mean([doc['saliency'][ckey]['time_entropy_ratio'] for doc in s1_docs.values()]))
                row['mean_win_weights'] = [
                    float(np.mean([doc['saliency'][ckey]['mean_window_weights'][w] for doc in s1_docs.values()]))
                    for w in range(4)
                ]
                mean_ch = np.mean([doc['saliency'][ckey]['mean_channel_weights'] for doc in s1_docs.values()], axis=0)
                row['top5_channels'] = [p.BNCI14001_CHANNELS[int(i)] for i in np.argsort(-mean_ch)[:5]]
                row['mean_cal_gate'] = float(np.mean([doc['mean_cal_gate']['t1' if key == 't1_tasteful' else 't2'] for doc in s1_docs.values()]))
            stage1_summary[key] = row

    # Stage 2 aggregation
    stage2_docs = {}
    complete_jobs = 0
    for spec in p.all_stage2_jobs():
        if p.validate_job(frozen, spec):
            complete_jobs += 1
            stage2_docs[(spec['pair'], spec['dataset'], spec['arm'], spec['subject'], spec['seed'])] = p.read(
                p.folder(spec) / 'evaluation.json'
            )

    if not allow_partial and (not stage1_complete or complete_jobs != len(p.all_stage2_jobs())):
        raise RuntimeError(f'Incomplete pilot: stage1={len(s1_docs)}/27 stage2={complete_jobs}/{len(p.all_stage2_jobs())}')

    cells_out = {}
    csv_rows = []
    md = [
        '# CBraMod + TASTEFUL Two-Level Alignment Pilot (`tasteful_two_level_pilot_v1`)',
        '',
        f'Stage 1 completed: {len(s1_docs)}/{len(p.all_stage1_jobs())}. '
        f'Stage 2 completed: {complete_jobs}/{len(p.all_stage2_jobs())}.',
        '',
        'Metrics: equal mean over 9 subjects within each seed, then equal mean over seeds 666/667/668. '
        'Paired subject deltas average the 3 seeds per subject before unadjusted two-sided 95% t-CI. '
        'All auxiliary alignment heads are discarded at eval (0 extra inference parameters, 0 extra FLOPs).',
        '',
    ]

    md.append('## Stage 1: CBraMod Teacher + Detached TASTEFUL Audit (BNCI2014001, 22ch)')
    md.append('')
    if stage1_complete:
        md.append('| Teacher / Probe | Acc (%) | BAcc (%) | Cal Core ROI (C3/Cz/C4) | Cal Broad ROI (10ch) | Ch Ent Ratio | Time Ent Ratio | Mean Win Weights [0..3] | Top-5 Channels |')
        md.append('|---|---:|---:|---:|---:|---:|---:|---|---|')
        for label, key in (
            ('CBraMod Teacher CE (FT)', 'cbramod'),
            ('T1: FT CBraMod + TASTEFUL', 't1_tasteful'),
            ('T2_diag: Frozen Pretrained CBraMod + TASTEFUL', 't2_frozen_tasteful'),
        ):
            r = stage1_summary[key]
            if key == 'cbramod':
                md.append(f'| {label} | {r["accuracy"]:.2f} | {r["balanced_accuracy"]:.2f} | — | — | — | — | — | — |')
            else:
                ww = ', '.join(f'{v:.3f}' for v in r['mean_win_weights'])
                t5 = ', '.join(r['top5_channels'])
                md.append(
                    f'| {label} | {r["accuracy"]:.2f} | {r["balanced_accuracy"]:.2f} | '
                    f'{r["cal_core_roi"]:.3f} | {r["cal_broad_roi"]:.3f} | '
                    f'{r["cal_ch_ent_ratio"]:.3f} | {r["cal_t_ent_ratio"]:.3f} | [{ww}] | {t5} |'
                )
    else:
        md.append('_Stage 1 still running._')
    md.append('')

    md.append('## Stage 2: Student Two-Level Alignment Results (BNCI2014001)')
    md.append('')
    md.append('| Cell | Method | Jobs | Acc (%) | BAcc (%) | Δ vs Student CE (95% CI) | W/T/L | Cal Sp-Spearman | Test Sp-Spearman | Test Core ROI | Test Sp-KL | Test Tm-KL | Test Cos (Real/Shuf) |')
    md.append('|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---|')

    delta_md = [
        '## Paired Subject Contrasts (Accuracy %, 95% t-CI)',
        '',
        '| Cell | Contrast | Delta (pp) | 95% CI | W/T/L | Verdict |',
        '|---|---|---:|---|---|---|',
    ]

    for pair, ds in p.CASES:
        student = pair.split('_')[1]
        base = _baseline_rows(frozen, pair, ds)
        cell_key = f'{pair}/{ds}'
        cells_out[cell_key] = dict(baselines={}, arms={}, contrasts={})

        for bname, label in (
            ('teacher_ce', 'Teacher CE (CBraMod)'),
            ('student_ce', 'Student CE'),
            ('direct_fc_kd_gated', 'Direct fc KD'),
            ('aux_fc_kd_folded', 'Aux-FC Folded'),
            ('wcc_no_cam_folded', 'WCC no_cam Folded'),
        ):
            acc = _seed_subject_mean(base[bname]['accuracy'])
            bacc = _seed_subject_mean(base[bname]['balanced_accuracy'])
            cells_out[cell_key]['baselines'][bname] = dict(accuracy=acc, balanced_accuracy=bacc)
            delta_str, wtl = '—', '—'
            if bname not in ('teacher_ce', 'student_ce'):
                st = _paired_stats(base[bname]['accuracy'], base['student_ce']['accuracy'])
                delta_str = f'{st["delta"]:+.2f} [{st["ci_low"]:+.2f}, {st["ci_high"]:+.2f}]'
                wtl = f'{st["pos"]}/{st["zero"]}/{st["neg"]}'
            md.append(f'| {cell_key} | {label} | 27/27 | {acc:.2f} | {bacc:.2f} | {delta_str} | {wtl} | — | — | — | — | — | — |')
            csv_rows.append(dict(
                cell=cell_key, method=bname, jobs=27,
                accuracy=round(acc, 4), balanced_accuracy=round(bacc, 4),
                delta_vs_ce='' if bname in ('teacher_ce', 'student_ce') else round(_paired_stats(base[bname]['accuracy'], base['student_ce']['accuracy'])['delta'], 4),
            ))

        arm_acc_maps = {}
        for arm in p.ARMS:
            docs = {
                (s, z): stage2_docs[(pair, ds, arm, s, z)]
                for s in p.SUBJECTS for z in p.SEEDS
                if (pair, ds, arm, s, z) in stage2_docs
            }
            n_done = len(docs)
            if n_done < 27:
                md.append(f'| {cell_key} | `{arm}` | {n_done}/27 | | | | | | | | | | |')
                continue
            acc_map = {k: doc['models'][student]['accuracy'] for k, doc in docs.items()}
            bacc_map = {k: doc['models'][student]['balanced_accuracy'] for k, doc in docs.items()}
            arm_acc_maps[arm] = acc_map
            acc = _seed_subject_mean(acc_map)
            bacc = _seed_subject_mean(bacc_map)
            st_ce = _paired_stats(acc_map, base['student_ce']['accuracy'])

            cal_sp = float(np.mean([doc['alignment_eval']['calibration']['space_spearman'] for doc in docs.values()]))
            tst_sp = float(np.mean([doc['alignment_eval']['test_posthoc']['space_spearman'] for doc in docs.values()]))
            tst_roi = float(np.mean([doc['alignment_eval']['test_posthoc']['saliency']['core_motor_roi_mass'] for doc in docs.values()]))
            tst_skl = float(np.mean([doc['alignment_eval']['test_posthoc']['space_kl'] for doc in docs.values()]))
            tst_tkl = float(np.mean([doc['alignment_eval']['test_posthoc']['time_kl'] for doc in docs.values()]))
            tst_cos_r = float(np.mean([doc['alignment_eval']['test_posthoc']['feat_cos_real'] for doc in docs.values()]))
            tst_cos_s = float(np.mean([doc['alignment_eval']['test_posthoc']['feat_cos_shuffled'] for doc in docs.values()]))

            cells_out[cell_key]['arms'][arm] = dict(
                jobs=n_done, accuracy=acc, balanced_accuracy=bacc,
                vs_student_ce=st_ce,
                cal_space_spearman=cal_sp, test_space_spearman=tst_sp,
                test_core_roi=tst_roi, test_space_kl=tst_skl, test_time_kl=tst_tkl,
                test_feat_cos_real=tst_cos_r, test_feat_cos_shuffled=tst_cos_s,
            )
            md.append(
                f'| {cell_key} | `{arm}` | 27/27 | {acc:.2f} | {bacc:.2f} | '
                f'{st_ce["delta"]:+.2f} [{st_ce["ci_low"]:+.2f}, {st_ce["ci_high"]:+.2f}] | '
                f'{st_ce["pos"]}/{st_ce["zero"]}/{st_ce["neg"]} | '
                f'{cal_sp:.3f} | {tst_sp:.3f} | {tst_roi:.3f} | {tst_skl:.3f} | {tst_tkl:.3f} | '
                f'{tst_cos_r:.3f} / {tst_cos_s:.3f} |'
            )
            csv_rows.append(dict(
                cell=cell_key, method=arm, jobs=n_done,
                accuracy=round(acc, 4), balanced_accuracy=round(bacc, 4),
                delta_vs_ce=round(st_ce['delta'], 4),
                ci_low=round(st_ce['ci_low'], 4), ci_high=round(st_ce['ci_high'], 4),
                cal_space_spearman=round(cal_sp, 4), test_space_spearman=round(tst_sp, 4),
                test_core_roi=round(tst_roi, 4), test_space_kl=round(tst_skl, 4),
                test_time_kl=round(tst_tkl, 4), test_feat_cos_real=round(tst_cos_r, 4),
            ))

        # Key paired contrasts
        contrast_pairs = [
            ('l1_l2_real', 'student_ce', base['student_ce']['accuracy']),
            ('l1_l2_real', 'wcc_no_cam_folded', base['wcc_no_cam_folded']['accuracy']),
            ('l1_l2_real', 'l1_l2_shuffled', arm_acc_maps.get('l1_l2_shuffled')),
            ('l2_attn_real', 'student_ce', base['student_ce']['accuracy']),
            ('l2_attn_real', 'l2_attn_uniform', arm_acc_maps.get('l2_attn_uniform')),
            ('l1_feat_real', 'student_ce', base['student_ce']['accuracy']),
            ('l1_feat_real', 'l1_l2_shuffled', arm_acc_maps.get('l1_l2_shuffled')),
        ]
        for lhs, rhs_name, rhs_map in contrast_pairs:
            if lhs in arm_acc_maps and rhs_map is not None:
                st = _paired_stats(arm_acc_maps[lhs], rhs_map)
                verdict = 'gain (CI>0)' if st['ci_low'] > 0 else ('degrade (CI<0)' if st['ci_high'] < 0 else 'inconclusive')
                cells_out[cell_key]['contrasts'][f'{lhs}_vs_{rhs_name}'] = dict(**st, verdict=verdict)
                delta_md.append(
                    f'| {cell_key} | `{lhs}` vs `{rhs_name}` | {st["delta"]:+.2f} | '
                    f'[{st["ci_low"]:+.2f}, {st["ci_high"]:+.2f}] | {st["pos"]}/{st["zero"]}/{st["neg"]} | {verdict} |'
                )

    md.append('')
    md.extend(delta_md)
    md.append('')

    summary = dict(
        stage1_complete_jobs=len(s1_docs),
        stage1_total_jobs=len(p.all_stage1_jobs()),
        stage2_complete_jobs=complete_jobs,
        stage2_total_jobs=len(p.all_stage2_jobs()),
        stage1=stage1_summary,
        cells=cells_out,
        decision_rule=p.DECISION,
    )

    md_path = require_report_output(p.REPORT / 'report.md')
    json_path = require_report_output(p.REPORT / 'summary.json')
    csv_path = require_report_output(p.REPORT / 'summary.csv')
    md_path.write_text('\n'.join(md) + '\n')
    f.write_json(json_path, summary)
    fieldnames = [
        'cell', 'method', 'jobs', 'accuracy', 'balanced_accuracy',
        'delta_vs_ce', 'ci_low', 'ci_high',
        'cal_space_spearman', 'test_space_spearman', 'test_core_roi',
        'test_space_kl', 'test_time_kl', 'test_feat_cos_real',
    ]
    with csv_path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in csv_rows:
            writer.writerow(row)
    return summary


if __name__ == '__main__':
    frozen = p.read(p.ROOT / 'frozen.json')
    p.verify_frozen(frozen)
    report(frozen, allow_partial=True)
