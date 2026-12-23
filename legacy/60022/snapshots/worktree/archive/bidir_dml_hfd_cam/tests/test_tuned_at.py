import copy
import json

import numpy as np
import pytest
import torch

from collab.cross_domain_features import AttentionDirection
from experiments.bidir.tuned_at_protocol import settings,ramp,runtime_config,check_baseline,sha,complete,folder
from experiments.bidir.report_tuned_at import aggregate,comparison_fill,verify_metrics


def test_authorized_five_settings_are_141_three_seed_fewshot_runs():
    cfg=settings()
    assert sum(c['subjects'] for c in cfg['cases'])*len(cfg['seeds'])==141
    assert cfg['calibration_fraction']==.3 and cfg['test_fraction']==.7
    assert cfg['epochs']==100 and cfg['seeds']==[666,667,668]
    assert [ramp(e,cfg) for e in (1,5,6,10,100)]==[0,0,.2,1,1]


def test_at_detaches_peer_maps_and_exercises_own_gradients():
    own=[torch.randn(2,4,2,8,requires_grad=True) for _ in range(3)]
    peer=[torch.randn(2,6,1,6,requires_grad=True) for _ in range(3)]
    loss,_=AttentionDirection()(own,peer)
    grad=torch.autograd.grad(loss,own+peer,allow_unused=True)
    assert all(g is not None and torch.isfinite(g).all() for g in grad[:3])
    assert all(g is None for g in grad[3:])
    assert sum(g.abs().sum() for g in grad[:3])>0


def test_runtime_keeps_student_recipe_and_fixes_teacher_optimizer():
    cfg=settings();case=cfg['cases'][0];resolved=runtime_config(cfg,dict(pair=case['pair'],**case['base']))
    assert resolved['student_training']==cfg['student_training']
    assert resolved['teacher_training']['cbramod']['lr']==case['base']['teacher_lr']
    assert resolved['teacher_training']['cbramod']['weight_decay']==case['base']['teacher_weight_decay']


def test_matched_baseline_identity_rejects_any_changed_initializer_or_input(tmp_path):
    fields=('source_manifest_sha256','outer_calibration_uid_sha256','outer_test_uid_sha256',
            'initial_model_sha256','initial_head_sha256','big_training','small_training','batch_size',
            'directional_loss_parameters','independent_model_and_head_rng','train_uid_sha256',
            'evaluation_uid_sha256','preprocessing')
    identity={k:'fixed_'+k for k in fields}
    p=tmp_path/'evaluation.json';p.write_text(json.dumps(dict(identity=identity,epochs=100,evaluation_scope='test',method='dml_ds')))
    pred=p.with_name('predictions.npz');pred.write_bytes(b'actual predictions')
    spec=dict(baseline=dict(evaluation=str(p),evaluation_sha256=sha(p),predictions_sha256=sha(pred)))
    check_baseline(identity,spec,False)
    for field in fields:
        changed=copy.deepcopy(identity);changed[field]='changed'
        with pytest.raises(ValueError,match='differs'):check_baseline(changed,spec,False)


def test_prediction_report_is_recomputed_and_requires_a_complete_cohort(tmp_path):
    p=tmp_path/'evaluation.json';pred=p.with_name('predictions.npz')
    np.savez_compressed(pred,uids=['a','b','c','d'],y=[0,0,1,1],ifnet=[0,1,1,1])
    doc=dict(predictions_sha256=sha(pred),models=dict(ifnet=dict(accuracy=75.,balanced_accuracy=75.)))
    verify_metrics(p,doc)
    doc['models']['ifnet']['accuracy']=80
    with pytest.raises(ValueError,match='actual predictions'):verify_metrics(p,doc)
    rows=[dict(subject=s,seed=z,accuracy=10*s+z) for s in range(2) for z in (666,667,668)]
    assert aggregate(rows,2,[666,667,668],'accuracy')==672
    assert aggregate(rows[:-1],2,[666,667,668],'accuracy') is None
    assert comparison_fill(70,60,65)=='FFC7CE'
    assert comparison_fill(65,60,65)=='C6EFCE'
    assert comparison_fill(65,70,60)=='FFF2CC'
    assert comparison_fill(60,60,60) is None


def test_completion_survives_pruned_checkpoints_and_checks_exact_job(tmp_path):
    spec=dict(id='abc');p=folder(tmp_path,spec);p.mkdir(parents=True)
    pred=p/'predictions.npz';pred.write_bytes(b'predictions')
    result=p/'evaluation.json';result.write_text(json.dumps(dict(job=spec,epochs=100,method='dml_ds_at',
        evaluation_scope='test',identity=dict(smoke=False))))
    (p/'completion.json').write_text(json.dumps(dict(job_id='abc',evaluation_sha256=sha(result),predictions_sha256=sha(pred))))
    assert complete(tmp_path,spec)
    doc=json.loads(result.read_text());doc['epochs']=20;result.write_text(json.dumps(doc))
    (p/'completion.json').write_text(json.dumps(dict(job_id='abc',evaluation_sha256=sha(result),predictions_sha256=sha(pred))))
    with pytest.raises(ValueError,match='protocol'):complete(tmp_path,spec)
