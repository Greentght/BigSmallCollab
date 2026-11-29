import copy
import json

import pytest
import torch

from collab.dcm import mutual_losses
from experiments.bidir.param_batch1_protocol import (
    complete,digest,folder,job,select,settings,sha,write_json)
from experiments.bidir.run_nine_tuning import directional_losses


def test_eight_full_method_profiles_cover_seven_parameters():
    cfg=settings();assert sum(c['subjects']*3 for c in cfg['cases'])==249
    assert len(cfg['profiles'])==8
    for name in ('alpha','weight','weight_big','temperature','student_lr','student_wd_scale','batch_size'):
        assert len({p[name] for p in cfg['profiles'].values()})>=3
    for p in cfg['profiles'].values():assert min(p['alpha'],p['weight'],p['weight_big'])>0


def test_symmetric_directional_losses_equal_existing_dml_ds():
    torch.manual_seed(666)
    outputs=[[torch.randn(4,3,requires_grad=True) for _ in range(3)] for _ in range(2)]
    y=torch.tensor([0,1,2,0])
    expected=mutual_losses(outputs,y,'dml_ds',2.,.5,.25)
    actual=directional_losses(outputs,y,2.,(.5,.5),(.25,.25))
    assert all(torch.equal(a,b) for a,b in zip(actual,expected))


@pytest.mark.parametrize('temperature',[1.,2.,4.])
def test_independent_coefficients_and_peer_detachment(temperature):
    torch.manual_seed(668)
    outputs=[[torch.randn(5,4,requires_grad=True) for _ in range(3)] for _ in range(2)]
    y=torch.tensor([0,1,2,3,0]);alphas=(.5,.1);weights=(.5,.025)
    losses=directional_losses(outputs,y,temperature,alphas,weights)
    for i in range(2):
        expected=mutual_losses(outputs,y,'dml_ds',temperature,alphas[i],weights[i])[i]
        assert torch.equal(losses[i],expected)
        peer=torch.autograd.grad(losses[i],outputs[1-i],retain_graph=True,allow_unused=True)
        assert all(g is None for g in peer)
        own=torch.autograd.grad(losses[i],outputs[i],retain_graph=True)
        assert all(torch.isfinite(g).all() and g.abs().sum()>0 for g in own)


def retain(root,spec,score=50.,scope='validation'):
    out=folder(root,spec);out.mkdir(parents=True)
    (out/'predictions.npz').write_bytes(b'predictions retained without model weights')
    write_json(out/'evaluation.json',{'job':spec,'epochs':100,'evaluation_scope':scope,'method':'dml_ds',
        'models':{'ifnet':{'balanced_accuracy':score}},'outer_test_score':100-score})
    write_json(out/'completion.json',{'job_id':spec['id'],'evaluation_sha256':sha(out/'evaluation.json'),
                                   'predictions_sha256':sha(out/'predictions.npz')})


def test_selection_uses_only_validation_and_final_has_no_new_controls(tmp_path):
    cfg=settings();cfg['cases']=[dict(cfg['cases'][0],subjects=1)];jobs=[]
    for index,profile in enumerate(cfg['profiles']):
        for seed in cfg['seeds']:
            spec=job(cfg,'frozen',cfg['cases'][0],0,seed,profile);jobs.append(spec);retain(tmp_path,spec,50+index)
    final=select(cfg,tmp_path,jobs,'frozen')
    assert len(final['jobs'])==3 and all(s['profile']=='P7' for s in final['jobs'])
    assert final['selection_hash']==digest(final['selection'])
    assert not (folder(tmp_path,jobs[0])/'training_state.pt').exists()
    p=folder(tmp_path,jobs[0])/'evaluation.json';r=json.loads(p.read_text());r['evaluation_scope']='test';write_json(p,r)
    write_json(p.with_name('completion.json'),{'job_id':jobs[0]['id'],'evaluation_sha256':sha(p),
                                            'predictions_sha256':sha(p.with_name('predictions.npz'))})
    with pytest.raises(ValueError):select(cfg,tmp_path,jobs,'frozen')


def test_incomplete_candidates_cannot_select_or_retrain_pruned_completed_unit(tmp_path):
    cfg=settings();spec=job(cfg,'frozen',cfg['cases'][0],0,666,'P0')
    retain(tmp_path,spec);assert complete(tmp_path,spec)
    with pytest.raises(ValueError):select(cfg,tmp_path,[spec],'frozen')
    (folder(tmp_path,spec)/'predictions.npz').write_bytes(b'changed')
    with pytest.raises(ValueError):complete(tmp_path,spec)
