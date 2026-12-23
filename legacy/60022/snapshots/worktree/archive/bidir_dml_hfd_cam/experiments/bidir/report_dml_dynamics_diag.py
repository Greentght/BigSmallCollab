"""Aggregate step-0 dynamics: subject means within seed, then equal seed means (inner validation only)."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.bidir import dml_dynamics_diag_protocol as p

ROLES = ('big', 'small')
PROBE_KEYS = ('ratio_kl_weighted_to_ce', 'ratio_ds_weighted_to_ce', 'ratio_kl_raw_to_ce',
              'cos_ce_kl', 'cos_ce_ds', 'cos_ds_kl', 'norm_main_ce', 'norm_total_backbone')


def seed_mean(values):
    """values: {(subject, seed): x}; mean over subjects within each seed, then over seeds."""
    by_seed = defaultdict(list)
    for (_, seed), v in values.items():
        if v is not None and np.isfinite(v): by_seed[seed].append(v)
    return float(np.mean([np.mean(v) for v in by_seed.values()])) if by_seed else None


def main():
    cfg = p.settings(); root, report = p.roots(cfg)
    manifest = json.loads((report/'manifest.json').read_text())
    runs, counts = {}, defaultdict(int)
    for s in manifest['jobs']:
        if not p.complete(root, s): continue
        doc = json.loads((p.folder(root, s)/'training.json').read_text())
        runs[s['pair'], s['dataset'], s['condition'], s['subject'], s['seed']] = doc['dynamics']
        counts[s['pair'], s['dataset'], s['condition']] += 1
    curves, summary, paired = [], [], []
    for case in cfg['cases']:
        expected = case['subjects'] * len(cfg['seeds'])
        for condition in p.CONDITIONS:
            key = (case['pair'], case['dataset'], condition)
            cohort = {(u, z): d for (a, b, c, u, z), d in runs.items() if (a, b, c) == key}
            if not cohort: continue
            for r, role in enumerate(ROLES):
                acc_curve = []
                for e in range(100):
                    row = dict(pair=case['pair'], dataset=case['dataset'], condition=condition, role=role, epoch=e+1,
                               runs=len(cohort), complete=len(cohort) == expected)
                    pick = lambda f: seed_mean({k: f(d[e]) for k, d in cohort.items()})
                    row.update(val_accuracy=pick(lambda x: x['validation'][r]['accuracy']),
                               val_nll=pick(lambda x: x['validation'][r]['nll']),
                               val_entropy=pick(lambda x: x['validation'][r]['entropy']),
                               train_accuracy=pick(lambda x: x['train'][r]['accuracy']),
                               train_entropy=pick(lambda x: x['train'][r]['entropy']),
                               preclip_norm_mean=pick(lambda x: x['preclip_grad_norm'][r]['mean']),
                               clipped_fraction=pick(lambda x: x['preclip_grad_norm'][r]['clipped_fraction']),
                               val_small_right_big_wrong=pick(lambda x: x['validation_quadrants']['small_right_big_wrong']),
                               val_big_right_small_wrong=pick(lambda x: x['validation_quadrants']['big_right_small_wrong']))
                    for k in PROBE_KEYS:
                        row['probe_'+k] = pick(lambda x: x['gradient_probe'][r][k] if x['gradient_probe'] else None)
                    curves.append(row); acc_curve.append(row['val_accuracy'])
                acc = np.asarray(acc_curve, dtype=float)
                per_run_peak = [int(np.argmax([d[e]['validation'][r]['accuracy'] for e in range(100)]) + 1) for d in cohort.values()]
                probes = [row for row in curves[-100:] if row['probe_cos_ce_kl'] is not None]
                summary.append(dict(pair=case['pair'], dataset=case['dataset'], condition=condition, role=role,
                    runs=len(cohort), expected=expected, final_val_accuracy=float(acc[-1]),
                    peak_val_accuracy=float(np.nanmax(acc)), peak_epoch=int(np.nanargmax(acc) + 1),
                    drop_peak_to_final=float(np.nanmax(acc) - acc[-1]), median_per_run_peak_epoch=float(np.median(per_run_peak)),
                    mean_val_accuracy_epochs_1_20=float(np.nanmean(acc[:20])),
                    share_probe_epochs_cos_ce_kl_negative=(float(np.mean([r_['probe_cos_ce_kl'] < 0 for r_ in probes])) if probes else None)))
        # Paired final-epoch deltas against the dml_ds reference, per subject (seed mean within subject).
        for condition in ('big_ce_joint', 'big_ds_joint'):
            for r, role in enumerate(ROLES):
                deltas = []
                for u in range(case['subjects']):
                    pairs = [(runs.get((case['pair'], case['dataset'], condition, u, z)), runs.get((case['pair'], case['dataset'], 'dml_ds', u, z)))
                             for z in cfg['seeds']]
                    if all(a is not None and b is not None for a, b in pairs):
                        deltas.append(np.mean([a[-1]['validation'][r]['accuracy'] - b[-1]['validation'][r]['accuracy'] for a, b in pairs]))
                if deltas:
                    paired.append(dict(pair=case['pair'], dataset=case['dataset'], condition=condition, reference='dml_ds', role=role,
                                       subjects=len(deltas), mean_delta_pp=float(np.mean(deltas)),
                                       positive_subjects=int(sum(d > 0 for d in deltas)), negative_subjects=int(sum(d < 0 for d in deltas))))
    report.mkdir(parents=True, exist_ok=True)
    if curves:
        with (report/'dynamics_curves.csv').open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(curves[0])); writer.writeheader(); writer.writerows(curves)
    p.write_json(report/'summary.json', dict(evaluation='inner_validation_20pct_of_calibration', outer_test_evaluated=False,
        aggregation='subject mean within seed, then equal seed mean', completed=len(runs), total=len(manifest['jobs']),
        cohorts={f'{a}:{b}:{c}': n for (a, b, c), n in counts.items()}, summary=summary, paired=paired))
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        for case in cfg['cases']:
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            for condition in p.CONDITIONS:
                for r, role in enumerate(ROLES):
                    rows = [x for x in curves if (x['pair'], x['dataset'], x['condition'], x['role']) == (case['pair'], case['dataset'], condition, role)]
                    if not rows: continue
                    style = '-' if role == 'big' else '--'
                    axes[0].plot([x['epoch'] for x in rows], [x['val_accuracy'] for x in rows], style, label=f'{condition}/{role}')
                    probe = [x for x in rows if x['probe_cos_ce_kl'] is not None]
                    axes[1].plot([x['epoch'] for x in probe], [x['probe_cos_ce_kl'] for x in probe], style + 'o', ms=3, label=f'{condition}/{role}')
                    axes[2].plot([x['epoch'] for x in probe], [x['probe_ratio_kl_weighted_to_ce'] for x in probe], style + 'o', ms=3, label=f'{condition}/{role}')
            axes[0].set_title('inner-val accuracy (%)'); axes[1].set_title('cos(g_CE, g_KL) backbone'); axes[1].axhline(0, color='k', lw=.5)
            axes[2].set_title('|w g_KL| / |g_CE| backbone'); axes[2].set_yscale('log')
            for a in axes: a.set_xlabel('epoch')
            axes[0].legend(fontsize=7); fig.suptitle(f"{case['pair']} {case['dataset']}"); fig.tight_layout()
            fig.savefig(report/f"curves_{case['pair']}_{case['dataset']}.png", dpi=110); plt.close(fig)
    except ImportError:
        pass


if __name__ == '__main__': main()
