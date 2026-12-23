"""Prediction-derived report for the WCC literal-folding control."""
from __future__ import annotations

from experiments.bidir import wcc_reparam_control_protocol as p
from experiments.storage import require_report_output


def report(frozen):
    p.verify_frozen(frozen)
    rows = []
    for spec in p.all_jobs():
        if not p.validate_job(frozen, spec):
            raise ValueError('Incomplete WCC reparameterization control: ' + str(spec))
        result = p.validate_result(frozen, spec)
        teacher, student = spec['pair'].split('_')
        model = result['models'][student]
        rows.append(dict(
            job=spec,
            teacher_accuracy=result['models'][teacher]['accuracy'],
            student_accuracy=model['accuracy'],
            cam_aux_accuracy=model['cam_aux_accuracy'],
            averaged_head_accuracy=model['avg_head_accuracy'],
            reparameterized_accuracy=model['reparam_accuracy'],
            reparameterized_balanced_accuracy=model['reparam_balanced_accuracy'],
            max_abs_logit_diff=result['reparameterization']['max_abs_logit_diff'],
            differing_predictions=result['reparameterization']['differing_predictions'],
            reference_source=p.source_record(p.folder(spec) / 'evaluation.json'),
        ))
    parity = [row for row in rows if row['job']['parity']]
    anchors = [row for row in rows if not row['job']['parity']]
    summary = dict(
        experiment='WCC literal native-classifier folding control',
        frozen_sha256=p.f.digest(frozen),
        total_jobs=len(rows),
        parity_jobs=len(parity),
        anchor_jobs=len(anchors),
        seed_set=list(p.SEEDS),
        all_folds_validated=True,
        rows=rows,
    )
    path = require_report_output(p.REPORT / 'summary.json')
    p.f.write_json(path, summary)
    return summary
