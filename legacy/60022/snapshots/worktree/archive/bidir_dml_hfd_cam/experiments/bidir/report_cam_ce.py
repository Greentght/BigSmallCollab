"""Audit CAM predictions against frozen parameters and matched retained CE trials."""
from __future__ import annotations

import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from experiments.bidir import cam_ce_protocol as p
from experiments.bidir import fixed_fewshot as fixed
from experiments.storage import require_report_output


def metrics(y, pred):
    return dict(accuracy=float(np.mean(pred == y) * 100),
                balanced_accuracy=mean(float(np.mean(pred[y == c] == c)) for c in np.unique(y)) * 100)


def collect(manifest):
    rows = []
    for job in manifest['jobs']:
        if not p.complete(job): continue
        out = p.folder(job)
        doc = json.loads((out / 'evaluation.json').read_text())
        if doc['identity']['parameter_sha256'] != job['parameter_sha256'] or doc['evaluation_scope'] != 'test':
            raise ValueError('CAM result is not a matched final-epoch test evaluation')
        with np.load(out / 'predictions.npz', allow_pickle=False) as pred:
            y = pred['y']; uids = pred['uids'].astype(str)
            for role, model in zip(('teacher', 'student'), job['pair'].split('_')):
                ref = manifest['frozen']['references'][p.reference_key(job['dataset'], model, job['subject'], job['seed'])]
                source = Path(ref['path'])
                if (fixed.sha(source) != ref['evaluation_sha256'] or
                        fixed.sha(source.with_name('predictions.npz')) != ref['predictions_sha256']):
                    raise ValueError('Retained CE reference changed')
                with np.load(source.with_name('predictions.npz'), allow_pickle=False) as ce:
                    if not np.array_equal(y, ce['y']) or not np.array_equal(uids, ce['uids'].astype(str)):
                        raise ValueError('CE and CAM test trial labels or order differ')
                    key = model if model in ce.files else 'big' if role == 'teacher' else 'small'
                    baseline = metrics(y, ce[key])
                value = metrics(y, pred[model])
                for metric in value:
                    if abs(value[metric] - doc['models'][model][metric]) > 1e-8:
                        raise ValueError('Saved CAM metric differs from its retained predictions')
                rows.append(dict(dataset=job['dataset'], pair=job['pair'], role=role, model=model,
                    subject=job['subject'], seed=job['seed'], method='cam_ce', epochs=100,
                    accuracy=value['accuracy'], balanced_accuracy=value['balanced_accuracy'],
                    ce_accuracy=baseline['accuracy'], ce_balanced_accuracy=baseline['balanced_accuracy'],
                    accuracy_delta=value['accuracy'] - baseline['accuracy'],
                    balanced_accuracy_delta=value['balanced_accuracy'] - baseline['balanced_accuracy'],
                    ce_comparison=ref['comparison'], parameter_sha256=job['parameter_sha256'],
                    protocol_sha256=job['protocol_sha256'], source=str(out / 'evaluation.json'),
                    ce_source=str(source)))
    return rows


def report():
    artifact, root = p.roots()
    manifest = json.loads((artifact / 'manifest.json').read_text())
    rows = collect(manifest)
    if rows:
        path = require_report_output(root / 'subject_seed_results.csv')
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    summaries = []
    for pair, dataset, subjects in p.CASES:
        for role in ('teacher', 'student'):
            group = [r for r in rows if (r['pair'], r['dataset'], r['role']) == (pair, dataset, role)]
            required = {(s, z) for s in range(subjects) for z in manifest['frozen']['protocol']['seeds']}
            actual = {(r['subject'], r['seed']) for r in group}
            if len(group) != len(actual): raise ValueError('Duplicate CAM subject/seed results')
            item = dict(dataset=dataset, pair=pair, role=role, completed=len(group), expected=len(required),
                        complete=actual == required, metric_unit='percent')
            for field in ('accuracy', 'balanced_accuracy', 'ce_accuracy', 'ce_balanced_accuracy',
                          'accuracy_delta', 'balanced_accuracy_delta'):
                item[field] = (mean(mean(r[field] for r in group if r['seed'] == z)
                                    for z in manifest['frozen']['protocol']['seeds'])
                               if item['complete'] else None)
            item['ce_comparison'] = group[0]['ce_comparison'] if group else None
            summaries.append(item)
    fixed.write_json(require_report_output(root / 'summary.json'), dict(
        aggregation='equal subject mean within seed, then equal seed mean over 666/667/668',
        cohort_complete=all(s['complete'] for s in summaries), results=summaries,
        parameters=str(p.PARAMETERS), shared_protocol=str(fixed.PROTOCOL)))
    print(json.dumps(dict(completed_model_records=len(rows), expected_model_records=264,
                          report=str(root)), ensure_ascii=False))


if __name__ == '__main__':
    report()
