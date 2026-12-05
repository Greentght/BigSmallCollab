"""Exercise complete report publication and endpoint-specific ablation decisions."""
import json
import numpy as np
import pytest
from experiments.bidir import wcc_no_cam_protocol as p
from experiments.bidir import report_wcc_no_cam as report


def test_complete_report_exports_all_pairs_windows_diagnostics_and_contrasts(tmp_path, monkeypatch):
    output = tmp_path / 'reports'
    external = tmp_path / 'artifacts'
    external.mkdir()
    (external / 'validation_policy.json').write_text('{}')
    monkeypatch.setattr(p, 'REPORT', output)
    monkeypatch.setattr(p, 'ROOT', external)
    monkeypatch.setattr(p, 'verify_frozen', lambda frozen: None)
    monkeypatch.setattr(p, 'validate_job', lambda frozen, spec: True)
    monkeypatch.setattr(p, 'prediction', lambda path, model: (np.arange(2).astype(str), np.array([0, 1]), np.array([0, 1])))
    monkeypatch.setattr(report, 'require_report_output', lambda path: path)
    monkeypatch.setattr(report, 'verify_policy', lambda frozen: None)
    monkeypatch.setattr(report, 'resource_audit', lambda specs: dict(dispatches=len(specs)))
    references = {}
    for spec in p.all_jobs():
        teacher = spec['pair'].split('_')[0]
        references[p.ref_key(spec['pair'], spec['dataset'], spec['subject'], spec['seed'])] = dict(ce={teacher:dict(path='synthetic')})

    def rows_for(frozen, pair, ds, method, docs):
        rows = []
        main = dict(zip(report.METHODS, (60., 61., 62., 65.)))[method]
        # Opposite folded outcome ensures inference endpoints stay separate.
        folded = dict(zip(report.METHODS, (None, 64., 66., 63.)))[method]
        teacher, student = pair.split('_')
        for s in range(9):
            for z in p.SEEDS:
                measured = dict(accuracy=main, balanced_accuracy=main, cam_aux_accuracy=main,
                    avg_head_accuracy=folded, reparam_accuracy=folded, reparam_balanced_accuracy=folded,
                    window_accuracy=[55., 60., 65., 70.])
                rows.append(dict(subject=s,seed=z,student=measured,teacher=dict(accuracy=100.,balanced_accuracy=100.)))
                if method == 'WCC-KD no_cam':
                    docs.append(dict(subject=s, seed=z, models={teacher:dict(accuracy=100.),student:measured},
                        wall_seconds=2., reparameterization=dict(max_abs_logit_diff=1e-6,differing_predictions=0),
                        diagnostics=[dict(epoch=e, kd_loss=1.,shuffled_loss=2.,mean_gate=.9,teacher_probe_acc=95.,
                            grad_cosine=None if e<=10 else -.1,auxiliary_to_main_ratio=0. if e<=10 else .4,
                            effective_weight=0. if e<=10 else .5) for e in (1,10,20,50,100)]))
        return rows

    monkeypatch.setattr(report,'rows_for',rows_for)
    result = report.report(dict(references=references,declared_decision='fixed synthetic rule'))
    assert result['complete_jobs'] == 81
    assert result['verification']['all_teacher_delta_zero']
    assert result['verification']['differing_predictions'] == 0
    assert result['resources']['training_worker_seconds'] == 162.
    assert {x.name for x in output.iterdir()} == {'summary.json','summary.csv','report.md'}
    assert json.loads((output/'summary.json').read_text())['verification']['jobs'] == 81
    assert json.loads((external/'final_validation.json').read_text())['complete_jobs'] == 81
    for pair in result['pairs'].values():
        assert pair['verdict'] == dict(main='remove CAM_CE', reparam='keep CAM_CE')
        assert len(pair['paired']) == 5
        assert pair['paired']['no_cam main vs CE']['subject_deltas'] == [5.]*9
        assert pair['methods']['WCC-KD no_cam']['student']['window_accuracy'] == [55.,60.,65.,70.]
        assert pair['diagnostics']['10']['grad_cosine'] is None
        assert pair['diagnostics']['20']['batches'] == 27
        assert pair['diagnostics']['20']['kd_to_main_ratio'] == pytest.approx(.4)
    markdown=(output/'report.md').read_text()
    assert 't(8)=2.306004' in markdown
    assert 'Subject deltas' in markdown and '0–1s' in markdown


def test_isolated_rng_requires_retained_hash_without_fabricated_replay_evidence():
    from experiments.bidir.wcc_no_cam_validation import validate_initial_trace
    recipe=dict(implementation='model_isolated_streams_v1', model_seed_offset=0)
    ref=dict(parameters=dict(randomness=recipe),identity=dict(initial_hashes=dict(mirepnet='known-hash')))
    trace=dict(source_protocol=recipe,runtime='isolated_reference_stream',initial_model_sha256='known-hash')
    validate_initial_trace(trace,'mirepnet',ref)
    assert 'native_forward_parity' not in trace
    with pytest.raises(ValueError,match='initialization hash'):
        validate_initial_trace(dict(trace,initial_model_sha256='wrong'),'mirepnet',ref)


def test_pair_replay_requires_actual_exact_native_forward_evidence():
    from experiments.bidir.wcc_no_cam_validation import validate_initial_trace
    recipe=dict(implementation='legacy_pair_global_stream_v1')
    ref=dict(parameters=dict(randomness=recipe))
    trace=dict(source_protocol=recipe,runtime='independent_replay_of_retained_pair_rng')
    with pytest.raises(ValueError,match='Native forward parity'):
        validate_initial_trace(trace,'eegnet',ref)
    trace['native_forward_parity']=[dict(batch=32,exact_logits=False)]
    with pytest.raises(ValueError,match='Native forward parity'):
        validate_initial_trace(trace,'eegnet',ref)
    trace['native_forward_parity'][0]['exact_logits']=True
    validate_initial_trace(trace,'eegnet',ref)


def test_near_zero_ci_endpoint_preserves_its_decision_sign():
    from experiments.bidir.report_wcc_no_cam import ci_fmt
    assert ci_fmt(-.0038837686752231093)=='-0.003884'
    assert ci_fmt(.0038837686752231093)=='+0.003884'
    assert ci_fmt(0.)=='+0.00'
    assert ci_fmt(-1.79)=='-1.79'
