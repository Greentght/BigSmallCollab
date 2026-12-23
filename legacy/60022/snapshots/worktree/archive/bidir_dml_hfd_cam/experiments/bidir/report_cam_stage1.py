"""Summarize Stage 1 CAM mechanism verification results with paired subject-level statistics."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from experiments.bidir import cam_stage1_protocol as p
from experiments.bidir import fixed_fewshot as fixed


def paired_summary(a_by_subj: dict[int, list[float]], b_by_subj: dict[int, list[float]]):
    """Compute subject-level paired stats of (a - b) after averaging 3 seeds per subject."""
    subjs = sorted(set(a_by_subj) & set(b_by_subj))
    diffs = np.asarray([np.mean(a_by_subj[s]) - np.mean(b_by_subj[s]) for s in subjs], dtype=np.float64)
    n = len(diffs)
    mean_diff = float(diffs.mean())
    if n > 1 and diffs.std(ddof=1) > 0:
        se = float(diffs.std(ddof=1) / np.sqrt(n))
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci_lo, ci_hi = mean_diff - t_crit * se, mean_diff + t_crit * se
        _, p_t = stats.ttest_rel([np.mean(a_by_subj[s]) for s in subjs],
                                 [np.mean(b_by_subj[s]) for s in subjs])
        p_t = float(p_t)
    else:
        ci_lo = ci_hi = mean_diff
        p_t = 1.0
    nonzero = diffs[np.abs(diffs) > 1e-12]
    if len(nonzero) > 0:
        try:
            _, p_w = stats.wilcoxon(nonzero)
            p_w = float(p_w)
        except ValueError:
            p_w = 1.0
    else:
        p_w = 1.0
    return dict(
        subjects=n,
        mean_delta_pp=round(mean_diff, 4),
        ci95_low_pp=round(ci_lo, 4),
        ci95_high_pp=round(ci_hi, 4),
        positive_subjects=int((diffs > 1e-12).sum()),
        negative_subjects=int((diffs < -1e-12).sum()),
        p_ttest=round(p_t, 6),
        p_wilcoxon=round(p_w, 6),
    )


def aggregate_seed_subject(records, key: str):
    """Equal subject mean within each seed, then equal seed mean over 666/667/668."""
    by_seed = defaultdict(list)
    for rec in records:
        val = rec['metrics'].get(key)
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
        loaded[(job['group'], job['condition'])].append(doc)

    group_rows = []
    paired_rows = []
    for group in params['groups']:
        gname = group['name']
        expected = int(group['subjects']) * len(seeds)
        subj_maps = {}
        for cond in group['conditions']:
            recs = loaded[(gname, cond)]
            complete = (len(recs) == expected)
            row = dict(
                group=gname,
                hypothesis=group['hypothesis'],
                dataset=group['dataset'],
                model=group['model'],
                condition=cond,
                completed=len(recs),
                expected=expected,
                complete=complete,
                main_acc=round(aggregate_seed_subject(recs, 'main_accuracy'), 4) if complete else None,
                main_ba=round(aggregate_seed_subject(recs, 'main_balanced_accuracy'), 4) if complete else None,
                main_ece=round(aggregate_seed_subject(recs, 'main_ece'), 4) if complete else None,
                aux_acc=round(aggregate_seed_subject(recs, 'aux_accuracy'), 4) if complete and cond != 'ce_matched' else None,
                aux_ba=round(aggregate_seed_subject(recs, 'aux_balanced_accuracy'), 4) if complete and cond != 'ce_matched' else None,
                aux_ece=round(aggregate_seed_subject(recs, 'aux_ece'), 4) if complete and cond != 'ce_matched' else None,
                avg_acc=round(aggregate_seed_subject(recs, 'avg_accuracy'), 4) if complete and cond != 'ce_matched' else None,
                avg_ece=round(aggregate_seed_subject(recs, 'avg_ece'), 4) if complete and cond != 'ce_matched' else None,
                main_aux_agree=round(aggregate_seed_subject(recs, 'main_aux_agreement'), 4) if complete and cond != 'ce_matched' else None,
                cam_temp_agree=round(aggregate_seed_subject(recs, 'cam_temporal_agreement'), 4) if complete and aggregate_seed_subject(recs, 'cam_temporal_agreement') is not None else None,
            )
            group_rows.append(row)
            if complete:
                by_subj = defaultdict(list)
                for rec in recs:
                    by_subj[int(rec['job']['subject'])].append(float(rec['metrics']['main_accuracy']))
                subj_maps[cond] = by_subj
                if cond != 'ce_matched':
                    aux_by_subj = defaultdict(list)
                    for rec in recs:
                        aux_by_subj[int(rec['job']['subject'])].append(float(rec['metrics']['aux_accuracy']))
                    subj_maps[f'{cond}__aux_head'] = aux_by_subj

        # Compute pre-registered paired comparisons when both sides are complete.
        pairs_to_compare = []
        if group['hypothesis'] == 'H1':
            pairs_to_compare = [
                ('cam_spatial_mean', 'ce_matched'),
                ('cam_spatial_preserve', 'ce_matched'),
                ('cam_spatial_preserve', 'cam_spatial_mean'),
                ('cam_spatial_preserve__aux_head', 'ce_matched'),
            ]
        elif group['hypothesis'] == 'H2':
            pairs_to_compare = [
                ('dual_flatten_ce', 'ce_matched'),
                ('cam_ce', 'ce_matched'),
                ('cam_ce', 'dual_flatten_ce'),
                ('cam_ce__aux_head', 'ce_matched'),
                ('cam_ce__aux_head', 'cam_ce'),
            ]
        else:
            pairs_to_compare = [
                ('cam_ce', 'ce_matched'),
                ('cam_ce__aux_head', 'ce_matched'),
            ]
        for a, b in pairs_to_compare:
            if a in subj_maps and b in subj_maps:
                stat = paired_summary(subj_maps[a], subj_maps[b])
                paired_rows.append(dict(
                    group=gname,
                    hypothesis=group['hypothesis'],
                    dataset=group['dataset'],
                    model=group['model'],
                    method_a=a,
                    method_b=b,
                    **stat,
                ))

    summary = dict(
        run_id=p.RUN_ID,
        aggregation='equal subject mean within seed, then equal seed mean over 666/667/668',
        total_completed=sum(r['completed'] for r in group_rows),
        total_expected=sum(r['expected'] for r in group_rows),
        all_complete=all(r['complete'] for r in group_rows),
        groups=group_rows,
        paired_comparisons=paired_rows,
    )
    fixed.write_json(report / 'summary.json', summary)
    with (report / 'group_summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(group_rows[0]))
        writer.writeheader()
        writer.writerows(group_rows)
    if paired_rows:
        with (report / 'paired_deltas.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(paired_rows[0]))
            writer.writeheader()
            writer.writerows(paired_rows)

    print(f"Stage 1 Progress: {summary['total_completed']}/{summary['total_expected']} complete={summary['all_complete']}")
    for r in group_rows:
        print(
            f"  {r['group']:18s} {r['condition']:20s} [{r['completed']:2d}/{r['expected']:2d}] "
            f"main={r['main_acc']} (ECE={r['main_ece']}) aux={r['aux_acc']} avg={r['avg_acc']} temp_agree={r['cam_temp_agree']}"
        )
    if paired_rows:
        print('\nPaired Comparisons (subject-level seed-averaged delta, pp):')
        for pr in paired_rows:
            print(
                f"  {pr['group']:18s} {pr['method_a']} - {pr['method_b']}: "
                f"{pr['mean_delta_pp']:+.2f} pp [{pr['ci95_low_pp']:+.2f}, {pr['ci95_high_pp']:+.2f}] "
                f"({pr['positive_subjects']}+/{pr['negative_subjects']}-, p_w={pr['p_wilcoxon']:.4f})"
            )


if __name__ == '__main__':
    main()
