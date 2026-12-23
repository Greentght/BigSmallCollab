"""Teacher-gate pilot report: test accuracy, paired deltas over subjects (seed means), trigger epochs."""
from __future__ import annotations

import csv
import json
from collections import defaultdict

import numpy as np

from experiments.bidir import teacher_gate_protocol as p

ROLES = ('big', 'small')


def main():
    cfg = p.settings(); root, report = p.roots(cfg)
    manifest = json.loads((report/'manifest.json').read_text())
    frozen = json.loads((root/'frozen.json').read_text())
    acc, bal, trig = {}, {}, defaultdict(list)
    for s in manifest['jobs']:
        if not p.complete(root, s): continue
        d = json.loads((p.folder(root, s)/'evaluation.json').read_text()); names = s['pair'].split('_')
        acc[s['pair'], s['condition'], s['subject'], s['seed']] = [d['models'][n]['accuracy'] for n in names]
        bal[s['pair'], s['condition'], s['subject'], s['seed']] = [d['models'][n]['balanced_accuracy'] for n in names]
        if s['mode'] in ('converge_gate', 'converge_freeze'): trig[s['pair'], s['condition']].append(d['teacher_trigger_epoch'])
    published = {}
    for c in cfg['cases']:
        for u in range(c['subjects']):
            for z in cfg['seeds']:
                ref = frozen['references'][f"{c['pair']}:{c['dataset']}:{u}:{z}"]['published']
                for method in ('none', 'dml_ds'):
                    published[c['pair'], 'published_' + method, u, z] = [ref[method][r]['accuracy'] for r in ROLES]
    table = {**published, **acc}
    conditions = list(p.CONDITIONS) + ['published_none', 'published_dml_ds']
    rows, paired = [], []
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None
    for c in cfg['cases']:
        expected = c['subjects'] * len(cfg['seeds'])
        for condition in conditions:
            cohort = {(u, z): table[c['pair'], condition, u, z] for u in range(c['subjects']) for z in cfg['seeds']
                      if (c['pair'], condition, u, z) in table}
            if not cohort: continue
            for r, role in enumerate(ROLES):
                by_seed = defaultdict(list)
                for (u, z), v in cohort.items(): by_seed[z].append(v[r])
                rows.append(dict(pair=c['pair'], dataset=c['dataset'], condition=condition, role=role, runs=len(cohort),
                                 complete=len(cohort) == expected,
                                 accuracy=float(np.mean([np.mean(v) for v in by_seed.values()])),
                                 trigger_epoch_median=(float(np.median([t for t in trig[c['pair'], condition] if t is not None]))
                                                       if any(t is not None for t in trig.get((c['pair'], condition), [])) else None),
                                 never_triggered=sum(t is None for t in trig.get((c['pair'], condition), []))))
        for condition in p.CONDITIONS:
            for reference in ('published_none', 'dml_ds', 'big_ce_joint'):
                if condition == reference: continue
                for r, role in enumerate(ROLES):
                    deltas = []
                    for u in range(c['subjects']):
                        keys = [((c['pair'], condition, u, z), (c['pair'], reference, u, z)) for z in cfg['seeds']]
                        if all(a in table and b in table for a, b in keys):
                            deltas.append(np.mean([table[a][r] - table[b][r] for a, b in keys]))
                    if len(deltas) != c['subjects']: continue
                    pv = None
                    if wilcoxon is not None and any(abs(x) > 1e-9 for x in deltas):
                        try: pv = float(wilcoxon(deltas).pvalue)
                        except ValueError: pv = None
                    paired.append(dict(pair=c['pair'], dataset=c['dataset'], condition=condition, reference=reference, role=role,
                                       mean_delta_pp=float(np.mean(deltas)), positive_subjects=int(sum(x > 0 for x in deltas)),
                                       negative_subjects=int(sum(x < 0 for x in deltas)), wilcoxon_p=pv))
    # Sanity: in-pipeline DML-DS against the published DML-DS test accuracy of the same unit.
    agreement = {}
    for c in cfg['cases']:
        diffs = [abs(acc[c['pair'], 'dml_ds', u, z][r] - published[c['pair'], 'published_dml_ds', u, z][r])
                 for u in range(c['subjects']) for z in cfg['seeds'] for r in range(2) if (c['pair'], 'dml_ds', u, z) in acc]
        if diffs: agreement[c['pair']] = dict(units=len(diffs), exact=int(sum(d < 1e-9 for d in diffs)), max_abs_pp=float(max(diffs)))
    report.mkdir(parents=True, exist_ok=True)
    if rows:
        with (report/'test_accuracy.csv').open('w', newline='', encoding='utf-8-sig') as stream:
            w = csv.DictWriter(stream, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if paired:
        with (report/'paired_deltas.csv').open('w', newline='', encoding='utf-8-sig') as stream:
            w = csv.DictWriter(stream, fieldnames=list(paired[0])); w.writeheader(); w.writerows(paired)
    p.write_json(report/'summary.json', dict(metric='accuracy_percent', evaluation='outer_test_70pct_once_at_terminal_epoch',
        aggregation='subject mean within seed, then equal seed mean; paired over subjects using seed means',
        completed=len(acc), total=len(manifest['jobs']), accuracy=rows, paired=paired,
        dml_ds_reproduction_agreement=agreement))


if __name__ == '__main__': main()
