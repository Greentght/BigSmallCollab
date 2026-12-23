import copy

import pytest
import torch

from collab.dcm import mutual_losses
from experiments.bidir import repair_eight_protocol as p
from experiments.bidir.final_dml_config import load
from experiments.bidir.repair_eight_losses import losses,linear_ramp,attention


def candidate():
    return p.defaults(load()['BNCI2014001']['CBraMod-IFNet']['dml_ds'],'dml_ds')


def test_default_loss_is_exactly_the_original_directional_loss_and_peer_is_detached():
    torch.manual_seed(666);outputs=[[torch.randn(4,2,dtype=torch.float64,requires_grad=True) for _ in range(3)] for side in range(2)];y=torch.tensor([0,1,0,1]);params=candidate()
    actual=losses(outputs,y,params,1)
    for i in range(2):
        expected=mutual_losses(outputs,y,'dml_ds',params['temperature'],params['alpha_teacher' if i==0 else 'alpha_student'],params['lambda_teacher_from_student' if i==0 else 'lambda_student_from_teacher'])[i]
        torch.testing.assert_close(actual[i],expected,rtol=0,atol=0)
        assert torch.autograd.grad(actual[i],outputs[1-i][0],retain_graph=True,allow_unused=True)[0] is None


def test_nonuniform_aux_weights_change_own_gradients_without_coupling_peer_gradients():
    torch.manual_seed(667);outputs=[[torch.randn(3,2,requires_grad=True) for _ in range(3)] for _ in range(2)];y=torch.tensor([0,1,0]);params=candidate()
    uniform=losses(outputs,y,params,1)[1];params['student_aux_weights']=[1,4];weighted=losses(outputs,y,params,1)[1]
    assert not torch.equal(torch.autograd.grad(uniform,outputs[1][1],retain_graph=True)[0],torch.autograd.grad(weighted,outputs[1][1],retain_graph=True)[0])
    assert torch.autograd.grad(weighted,outputs[0][0],allow_unused=True)[0] is None


def test_schedule_boundaries_and_delayed_peer_gradient():
    assert [linear_ramp(e,20,10) for e in [1,20,21,30,100]]==[0,0,.1,1,1]
    with pytest.raises(ValueError):linear_ramp(1,0,0)


def test_weighted_attention_ignores_first_layer_and_detaches_targets():
    own=[torch.randn(2,3,1,8,requires_grad=True) for _ in range(3)];peer=[torch.randn(2,4,1,8,requires_grad=True) for _ in range(3)]
    value,_=attention(own,peer,[0,1,2]);grad=torch.autograd.grad(value,own+peer,allow_unused=True)
    assert not grad[0].count_nonzero() and grad[1].count_nonzero() and grad[2].count_nonzero()
    assert all(g is None for g in grad[3:])


def test_manifests_have_only_two_authorized_methods_and_complete_three_seed_cohorts():
    c=p.settings();document=load();f=dict(recipes={x['pair']+':'+x['dataset']:document[x['dataset']][p.label(x['pair'])] for x in c['cases']})
    d=p.make_jobs(c,f,'D');assert len(d)==525 and {s['method'] for s in d}=={'dml_ds'}
    selection=dict(selected={x['pair']+':'+x['dataset']:dict(profile='D0',parameters=next(s['parameters'] for s in d if s['pair']==x['pair'] and s['dataset']==x['dataset'] and s['profile']=='D0')) for x in c['cases'] if 'D' in x['stages']})
    b=p.make_jobs(c,f,'B',selection);assert len(b)==525 and {s['method'] for s in b}=={'dml_ds_at'}
    final=p.final_jobs(c,f,selection,dict(selected={x['pair']+':'+x['dataset']:dict(profile='B0',parameters=next(s['parameters'] for s in b if s['pair']==x['pair'] and s['dataset']==x['dataset'] and s['profile']=='B0')) for x in c['cases'] if 'B' in x['stages']}))
    assert len(final)==237 and {s['method'] for s in final}=={'dml_ds','dml_ds_at'}
    for s in d+b:
        assert s['epochs']==100 and s['seed'] in [666,667,668]
        assert s['parameters']['alpha_student']>0 and s['parameters']['lambda_student_from_teacher']>0 and s['parameters']['lambda_teacher_from_student']>0
    a=next(x for x in c['cases'] if x['pair']=='cbramod_ifnet' and x['dataset']=='BNCI2014001')
    bad=copy.deepcopy(d[0]['parameters']);bad['method']='ds_only'
    with pytest.raises(ValueError,match='No CE'):p.job(c,f,a,0,666,'D','D0',bad)


def test_final_recipe_can_express_repaired_objectives_but_requires_matched_at_base():
    from experiments.bidir.final_dml_config import validate,runtime
    d=load();methods=d['BNCI2014001']['CBraMod-IFNet']
    for method in ('dml_ds','dml_ds_at'):
        methods[method]=p.defaults(methods[method],method)
        methods[method]['student_aux_weights']=[1,4]
        methods[method]['student_head_lr_multiplier']=.3
    at=methods['dml_ds_at'];at['at_weight_teacher_from_student']=.1;at['at_layer_weights']=[0,1,2];at['at_warmup_epochs']=20
    validate(d)
    cfg,spec=runtime(at,'cbramod_ifnet',0,666)
    assert cfg['at_weight']==1 and cfg['at_weight_teacher_from_student']==.1 and cfg['at_layer_weights']==[0,1,2]
    assert spec['student_aux_weights']==[1,4] and cfg['student_head_lr_multiplier']==.3
    at['student_aux_weights']=[1,1]
    with pytest.raises(ValueError,match='match the final repaired'):validate(d)


def test_publish_cannot_accept_incomplete_training():
    from experiments.bidir.repair_eight_publish import publish
    with pytest.raises(ValueError,match='All final matched methods'):publish(p.settings(),{},[],{}, {})


def test_verified_at_references_survive_multiple_manifest_refreshes(tmp_path,monkeypatch):
    import json
    from experiments.bidir import final_dml_config as final
    monkeypatch.setattr(final,'completion',lambda _:False)
    path=tmp_path/'evaluation.json';path.write_text('{}');pred=tmp_path/'predictions.npz';pred.write_bytes(b'predictions')
    params={'parameter':1};context=dict(baseline=dict(evaluation_sha256='base'),reference_evaluation=str(path))
    prior=dict(parameters=params,context=context)
    marker=path.with_name('canonical_completion.json')
    marker.write_text(json.dumps(dict(parameter_sha256=final.digest(params),evaluation_sha256=final.sha(path),predictions_sha256=final.sha(pred))))
    assert final.retained_reference(prior,params,'base')==str(path)
    context.update(reference_evaluation_sha256=final.sha(path),reference_predictions_sha256=final.sha(pred));marker.unlink()
    assert final.retained_reference(prior,params,'base')==str(path)
    assert final.retained_reference(prior,{'parameter':2},'base') is None
    pred.write_bytes(b'changed')
    with pytest.raises(ValueError,match='prediction reference changed'):final.retained_reference(prior,params,'base')


def test_validation_progress_recomputes_predictions_without_relabelling_them_as_test(tmp_path):
    import json
    import numpy as np
    from experiments.bidir.report_repair_eight import evaluation
    path=tmp_path/'evaluation.json';pred=tmp_path/'predictions.npz'
    np.savez_compressed(pred,uids=['a','b','c','d'],y=[0,0,0,1],cbramod=[0,0,1,1],ifnet=[0,0,1,1])
    path.write_text(json.dumps(dict(epochs=100,evaluation_scope='validation',identity=dict(smoke=False),method='dml_ds',job=dict(pair='cbramod_ifnet'),predictions_sha256=p.sha(pred),models=dict(ifnet=dict(accuracy=99.)))))
    r=evaluation(path,'validation');assert r['metrics']['ifnet']['accuracy']==75 and r['evaluation_scope']=='validation'
    assert float(r['metrics']['ifnet']['balanced_accuracy'])==pytest.approx(100*5/6)
    with pytest.raises(ValueError):evaluation(path,'test')
