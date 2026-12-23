"""Report 3 small CNNs x 5 broadband datasets causal CAM verification matrix."""
from __future__ import annotations

import csv
import json
from collections import defaultdict

import numpy as np
from scipy import stats

from experiments.bidir import cam_small_all5_protocol as p
from experiments.bidir import fixed_fewshot as fixed


def paired_stats(a_by_subj: dict[int, list[float]], b_by_subj: dict[int, list[float]]):
    subjs = sorted(set(a_by_subj) & set(b_by_subj))
    a_vals = [float(np.mean(a_by_subj[s])) for s in subjs]
    b_vals = [float(np.mean(b_by_subj[s])) for s in subjs]
    diffs = np.asarray(a_vals) - np.asarray(b_vals)
    n = len(diffs)
    mean_d = float(diffs.mean())
    if n > 1 and diffs.std(ddof=1) > 0:
        se = float(diffs.std(ddof=1) / np.sqrt(n))
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci_lo, ci_hi = mean_d - t_crit * se, mean_d + t_crit * se
    else:
        ci_lo = ci_hi = mean_d
    nz = diffs[np.abs(diffs) > 1e-12]
    if len(nz) > 0:
        try:
            _, p_w = stats.wilcoxon(nz)
            p_w = float(p_w)
        except ValueError:
            p_w = 1.0
    else:
        p_w = 1.0
    return dict(
        subjects=n,
        mean_delta_pp=round(mean_d, 4),
        ci95_low_pp=round(ci_lo, 4),
        ci95_high_pp=round(ci_hi, 4),
        pos=int((diffs > 1e-12).sum()),
        neg=int((diffs < -1e-12).sum()),
        p_wilcoxon=round(p_w, 6),
    )


def agg(records, cond: str, key: str):
    by_seed = defaultdict(list)
    for rec in records:
        val = rec['metrics'][cond].get(key)
        if val is None:
            return None
        by_seed[int(rec['job']['seed'])].append(float(val))
    return float(np.mean([np.mean(by_seed[s]) for s in (666, 667, 668)]))


def main():
    artifact, report = p.roots()
    manifest = json.loads((artifact / 'manifest.json').read_text())
    params = manifest['frozen']['parameters']
    seeds = manifest['frozen']['protocol']['seeds']

    loaded = defaultdict(list)
    for job in manifest['jobs']:
        if not p.complete(job, smoke=False):
            continue
        doc = json.loads((p.folder(job, smoke=False) / 'evaluation.json').read_text())
        loaded[(job['model'], job['dataset'])].append(doc)

    rows = []
    paired_rows = []
    for model_key in ('ifnet', 'eegnet', 'adfcnn'):
        for ds in params['datasets']:
            ds_name = ds['name']
            expected = int(ds['subjects']) * len(seeds)
            recs = loaded[(model_key, ds_name)]
            done = (len(recs) == expected)
            row = dict(
                model=fixed.NAMES[model_key],
                dataset=ds_name,
                completed=len(recs),
                expected=expected,
                complete=done,
                ce_acc=round(agg(recs, 'ce_matched', 'main_accuracy'), 2) if done else None,
                ce_ba=round(agg(recs, 'ce_matched', 'main_balanced_accuracy'), 2) if done else None,
                ce_ece=round(agg(recs, 'ce_matched', 'main_ece'), 4) if done else None,
                dual_acc=round(agg(recs, 'dual_flatten_ce', 'main_accuracy'), 2) if done else None,
                dual_ece=round(agg(recs, 'dual_flatten_ce', 'main_ece'), 4) if done else None,
                cam_main_acc=round(agg(recs, 'cam_ce', 'main_accuracy'), 2) if done else None,
                cam_main_ba=round(agg(recs, 'cam_ce', 'main_balanced_accuracy'), 2) if done else None,
                cam_main_ece=round(agg(recs, 'cam_ce', 'main_ece'), 4) if done else None,
                cam_aux_acc=round(agg(recs, 'cam_ce', 'aux_accuracy'), 2) if done else None,
                cam_avg_acc=round(agg(recs, 'cam_ce', 'avg_accuracy'), 2) if done else None,
                cam_avg_ece=round(agg(recs, 'cam_ce', 'avg_ece'), 4) if done else None,
                cam_temp_agree=round(agg(recs, 'cam_ce', 'cam_temporal_agreement'), 2) if done else None,
            )
            if done:
                subj_ce = defaultdict(list)
                subj_dual = defaultdict(list)
                subj_cam = defaultdict(list)
                subj_cam_aux = defaultdict(list)
                subj_cam_avg = defaultdict(list)
                for rec in recs:
                    sj = int(rec['job']['subject'])
                    subj_ce[sj].append(float(rec['metrics']['ce_matched']['main_accuracy']))
                    subj_dual[sj].append(float(rec['metrics']['dual_flatten_ce']['main_accuracy']))
                    subj_cam[sj].append(float(rec['metrics']['cam_ce']['main_accuracy']))
                    subj_cam_aux[sj].append(float(rec['metrics']['cam_ce']['aux_accuracy']))
                    subj_cam_avg[sj].append(float(rec['metrics']['cam_ce']['avg_accuracy']))
                s_cam_ce = paired_stats(subj_cam, subj_ce)
                s_cam_dual = paired_stats(subj_cam, subj_dual)
                s_avg_ce = paired_stats(subj_cam_avg, subj_ce)
                row['cam_minus_ce_pp'] = round(s_cam_ce['mean_delta_pp'], 2)
                row['cam_minus_ce_pw'] = s_cam_ce['p_wilcoxon']
                row['cam_minus_dual_pp'] = round(s_cam_dual['mean_delta_pp'], 2)
                row['cam_minus_dual_pw'] = s_cam_dual['p_wilcoxon']
                row['avg_minus_ce_pp'] = round(s_avg_ce['mean_delta_pp'], 2)
                for label, a_m, b_m in [
                    ('cam_main - ce', subj_cam, subj_ce),
                    ('cam_main - dual_flatten', subj_cam, subj_dual),
                    ('cam_aux - ce', subj_cam_aux, subj_ce),
                    ('cam_avg - ce', subj_cam_avg, subj_ce),
                    ('dual_flatten - ce', subj_dual, subj_ce),
                ]:
                    paired_rows.append(dict(
                        model=fixed.NAMES[model_key],
                        dataset=ds_name,
                        comparison=label,
                        **paired_stats(a_m, b_m),
                    ))
            else:
                row['cam_minus_ce_pp'] = None
                row['cam_minus_ce_pw'] = None
                row['cam_minus_dual_pp'] = None
                row['cam_minus_dual_pw'] = None
                row['avg_minus_ce_pp'] = None
            rows.append(row)

    summary = dict(
        run_id=p.RUN_ID,
        aggregation='equal subject mean within seed, then equal seed mean over 666/667/668',
        completed_jobs=sum(r['completed'] for r in rows),
        expected_jobs=sum(r['expected'] for r in rows),
        all_complete=all(r['complete'] for r in rows),
        matrix=rows,
        paired=paired_rows,
    )
    fixed.write_json(report / 'summary.json', summary)
    with (report / 'matrix_summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if paired_rows:
        with (report / 'paired_deltas.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(paired_rows[0]))
            writer.writeheader()
            writer.writerows(paired_rows)

    print(f"Stage 1B Progress: {summary['completed_jobs']}/{summary['expected_jobs']} complete={summary['all_complete']}")
    print(f"{'Model':8s} {'Dataset':14s} {'Done':7s} | {'CE':>6s} {'DualF':>6s} {'CAM_m':>6s} {'CAM_a':>6s} {'ProbAv':>6s} | {'CAM-CE':>7s} {'CAM-DF':>7s} | {'ECE CE->CAM':>13s}")
    for r in rows:
        done_str = f"{r['completed']:2d}/{r['expected']:2d}"
        if not r['complete']:
            print(f"{r['model']:8s} {r['dataset']:14s} {done_str:7s} | pending")
            continue
        print(
            f"{r['model']:8s} {r['dataset']:14s} {done_str:7s} | "
            f"{r['ce_acc']:6.2f} {r['dual_acc']:6.2f} {r['cam_main_acc']:6.2f} {r['cam_aux_acc']:6.2f} {r['cam_avg_acc']:6.2f} | "
            f"{r['cam_minus_ce_pp']:+7.2f} {r['cam_minus_dual_pp']:+7.2f} | "
            f"{r['ce_ece']:.3f}->{r['cam_main_ece']:.3f}"
        )


if __name__ == '__main__':
    main()
