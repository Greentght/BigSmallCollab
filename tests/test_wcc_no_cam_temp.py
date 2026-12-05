"""Temperature scope, protocol routing, and final-only publication gates."""
from copy import deepcopy
import json
import pytest
from experiments.bidir import wcc_no_cam_temp_protocol as p
from experiments.bidir import report_wcc_no_cam_temp as report
from experiments.bidir.run_wcc_no_cam_temp import protocol_route


def test_exact_scope_and_single_variable():
    jobs = p.all_jobs()
    assert len(jobs) == 54 and len({json.dumps(j, sort_keys=True) for j in jobs}) == 54
    assert {j['arm'] for j in jobs} == {'window_cam_kd'}
    assert all(sum(j['condition'] == c for j in jobs) == 27 for c in p.TEMPERATURES)
    old = dict(parameters=p.f.parameter_yaml(p.historical.PARAMETERS))
    parameters = p.f.parameter_yaml(p.PARAMETERS)
    p.assert_temperature_only(parameters, old)
    changed = deepcopy(parameters)
    changed[p.DATASET][p.PAIR]['no_cam_t1']['student']['batch_size'] = 32
    with pytest.raises(ValueError, match='Only temperature'):
        p.assert_temperature_only(changed, old)
    with pytest.raises(ValueError, match='Only the 54'):
        p.job(p.PAIR, p.DATASET, 'window_cam_kd', 0, 666, condition='no_cam_t4')


def test_protocol_route_restores_original_even_on_failure():
    import experiments.bidir as package
    original = package.wcc_no_cam_protocol
    with pytest.raises(RuntimeError, match='deliberate'):
        with protocol_route('no_cam_t2'):
            from experiments.bidir import wcc_no_cam_protocol as active
            spec = active.job(p.PAIR, p.DATASET, 'window_cam_kd', 0, 666, False)
            assert spec['condition'] == 'no_cam_t2'
            assert active.ROOT == p.ROOT
            raise RuntimeError('deliberate')
    assert package.wcc_no_cam_protocol is original


def synthetic_groups():
    groups, documents = {}, {}
    for index, name in enumerate(report.ORDER):
        rows, docs = [], []
        for subject in range(9):
            for seed in p.SEEDS:
                main = 65. + index + subject
                folded = None if name == 'CE' else 75. - index + subject
                measured = dict(accuracy=main, balanced_accuracy=main, cam_aux_accuracy=main,
                    avg_head_accuracy=folded, reparam_accuracy=folded, reparam_balanced_accuracy=folded,
                    window_accuracy=[60.,61.,62.,63.])
                rows.append(dict(subject=subject, seed=seed, student=measured, teacher=dict(accuracy=100.,balanced_accuracy=100.)))
                if name in report.METHOD_NAMES.values():
                    docs.append(dict(subject=subject,seed=seed,models=dict(cbramod=dict(accuracy=100.)), wall_seconds=2.,
                        reparameterization=dict(max_abs_logit_diff=1e-6,differing_predictions=0),
                        diagnostics=[dict(epoch=e,kd_loss=1.,shuffled_loss=2.,mean_gate=.8,
                            teacher_probe_acc=90.,grad_cosine=None if e<=10 else -.1,
                            auxiliary_to_main_ratio=0. if e<=10 else .3,effective_weight=0. if e<=10 else .5)
                            for e in (1,10,20,50,100)]))
        groups[name] = rows
        if docs:
            documents[name] = docs
    return groups, documents


def test_matched_endpoints_and_ce_folded_contrast():
    groups, _ = synthetic_groups()
    method = report.METHOD_NAMES['no_cam_t1']
    contrasts = report.comparisons(groups, method)
    assert len(contrasts) == 8
    assert contrasts[method+' main vs CE main']['subject_deltas'] == [5.]*9
    assert contrasts[method+' folded vs CE main']['delta'] == 5.
    assert contrasts[method+' folded vs CE+CAM folded']['delta'] == -4.
    assert report.verdict(contrasts[method+' main vs CE main'])['evidence'] == 'improvement'
    assert report.verdict(contrasts[method+' folded vs CE+CAM folded'])['evidence'] == 'degradation'


def test_final_report_has_all_arms_contrasts_diagnostics_and_verification(tmp_path, monkeypatch):
    output, external = tmp_path/'reports', tmp_path/'external'
    external.mkdir()
    monkeypatch.setattr(p, 'ROOT', external)
    monkeypatch.setattr(p, 'REPORT', output)
    monkeypatch.setattr(p, 'verify_frozen', lambda frozen: None)
    monkeypatch.setattr(p, 'validate_job', lambda frozen, spec: True)
    monkeypatch.setattr(p, 'audit_historical', lambda old: {})
    monkeypatch.setattr(report, 'load_groups', lambda frozen: synthetic_groups())
    monkeypatch.setattr(report, 'require_report_output', lambda path: path)
    monkeypatch.setattr(report, 'resource_audit', lambda specs: dict(dispatches=54,max_local_workers_at_launch=4,
        max_shared_workers_at_launch=6,poll_seconds=10,minimum_free_mb=8192))
    monkeypatch.setattr(p, 'prediction', lambda path, name: ([],[0],[0]))
    monkeypatch.setattr(p, 'metrics', lambda y, pred: dict(accuracy=100.))
    references = {p.ref_key(p.PAIR,p.DATASET,s,z):dict(ce=dict(cbramod=dict(path='synthetic')))
                  for s in range(9) for z in p.SEEDS}
    monkeypatch.setattr(p, 'audit_historical', lambda old: references)
    result = report.report(dict(references=references,declared_decision=p.DECISION))
    assert result['complete_jobs'] == 54
    assert result['resources']['training_worker_seconds'] == 108.
    assert result['verification']['differing_predictions'] == 0
    data = result['pairs'][p.KEY]
    assert len(data['methods']) == 6 and len(data['paired']) == 16
    assert all(len(stats['subject_deltas']) == 9 for stats in data['paired'].values())
    assert all(diag['20']['batches'] == 27 for diag in data['diagnostics'].values())
    assert all(diag['10']['grad_cosine'] is None for diag in data['diagnostics'].values())
    assert {x.name for x in output.iterdir()} == {'summary.json','summary.csv','report.md'}
    assert json.loads((external/'final_validation.json').read_text())['complete_jobs'] == 54
    assert 't(8)=2.306004' in (output/'report.md').read_text()
    assert 'degradation' in (output/'report.md').read_text()


def test_incomplete_queue_cannot_publish(tmp_path, monkeypatch):
    monkeypatch.setattr(p, 'REPORT', tmp_path/'unpublished')
    monkeypatch.setattr(p, 'verify_frozen', lambda frozen: None)
    monkeypatch.setattr(p, 'validate_job', lambda frozen, spec: spec != p.all_jobs()[-1])
    with pytest.raises(ValueError, match='missing 1'):
        report.report({})
    assert not p.REPORT.exists()
