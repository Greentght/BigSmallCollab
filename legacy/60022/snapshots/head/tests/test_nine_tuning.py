import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.bidir.nine_tuning_protocol import choose, complete, digest, folder, job, settings, sha, write_json
from experiments.bidir.run_nine_tuning import inner_split
from experiments.bidir.run_mirepnet_fewshot_8_30 import ModelRNG
from experiments.bidir.diagnose_ifnet_nine import audit
from experiments.bidir import queue_nine_tuning


def test_scope_and_only_complete_method_candidates():
    cfg=settings()
    assert sum(c['subjects']*len(cfg['seeds']) for c in cfg['cases'])==249
    assert len(cfg['profiles'])*249==1992
    candidates=[p for p,v in cfg['profiles'].items() if v['selectable']]
    assert all(cfg['profiles'][p]['alpha']>0 and cfg['profiles'][p]['lambda']>0 for p in candidates)
    assert choose(cfg,dict.fromkeys(candidates,50.))=='BASE'
    with pytest.raises(ValueError):choose(cfg,{'BASE':99.})


def test_inner_validation_never_uses_outer_test():
    cfg=settings()
    outer={'x_cal_raw':np.arange(40*3*1000).reshape(40,3,1000),'y_cal':np.arange(40)%2,
           'trial_uid_cal':np.array([f'cal{i}' for i in range(40)]),
           'x_test_raw':np.zeros((60,3,1000)),'y_test':np.arange(60)%2,
           'trial_uid_test':np.array([f'test{i}' for i in range(60)])}
    result=inner_split(outer,666,cfg,'search')
    assert len(result['y_cal'])==32 and len(result['y_test'])==8
    assert not (set(result['trial_uid_cal'])|set(result['trial_uid_test']))&set(outer['trial_uid_test'])
    assert inner_split(outer,666,cfg,'final') is outer


def test_independent_model_rng_ignores_head_and_peer_global_draws():
    a=ModelRNG(666,torch.device('cpu'));b=ModelRNG(666,torch.device('cpu'))
    model=torch.nn.Dropout(.5).train()
    with a.use():first=model(torch.ones(32))
    torch.randn(1000)  # Auxiliary-head initialization / a peer must not shift model dropout.
    with b.use():second=model(torch.ones(32))
    assert torch.equal(first,second)
    with a.use():third=model(torch.ones(32))
    b.load(a.save())
    with a.use():fourth=model(torch.ones(32))
    with b.use():resumed=model(torch.ones(32))
    assert torch.equal(fourth,resumed)


@pytest.mark.parametrize('channels,classes',[(3,2),(22,4),(13,2),(16,2)])
def test_two_bands_are_independent_and_both_receive_supervision(channels,classes):
    result=audit(channels,classes)
    assert result['radix']==2
    assert result['gradients']['ds1']['temporal_band_gradient_norms']==[None,None]
    assert all(v>0 for v in result['gradients']['ds2']['temporal_band_gradient_norms'])


def test_completed_reader_needs_only_retained_metrics_predictions_and_identity(tmp_path):
    cfg=settings();spec=job(cfg,'frozen',cfg['cases'][0],0,666,'BASE')
    out=folder(tmp_path,spec);out.mkdir(parents=True)
    (out/'predictions.npz').write_bytes(b'retained predictions')
    write_json(out/'evaluation.json',{'job':spec,'epochs':100,'evaluation_scope':'validation'})
    write_json(out/'completion.json',{'job_id':spec['id'],'evaluation_sha256':sha(out/'evaluation.json'),
                                     'predictions_sha256':sha(out/'predictions.npz')})
    assert complete(tmp_path,spec) and not (out/'training_state.pt').exists()
    (out/'predictions.npz').write_bytes(b'corrupt')
    with pytest.raises(ValueError):complete(tmp_path,spec)


def test_selection_locks_only_validation_and_rejects_test_scope(tmp_path,monkeypatch):
    cfg=settings();cfg['cases']=[dict(cfg['cases'][0],subjects=1)]
    write_json(tmp_path/'frozen.json',{})
    specs=[]
    for i,(name,p) in enumerate(cfg['profiles'].items()):
        if not p['selectable']:continue
        for seed in cfg['seeds']:
            spec=job(cfg,'frozen',cfg['cases'][0],0,seed,name);specs.append(spec)
            out=folder(tmp_path,spec);out.mkdir(parents=True)
            write_json(out/'evaluation.json',{'evaluation_scope':'validation','outer_test_accuracy':100-i,
                'models':{'ifnet':{'balanced_accuracy':50+i}}})
    monkeypatch.setattr(queue_nine_tuning,'complete',lambda root,spec:True)
    result=queue_nine_tuning.select(cfg,tmp_path,specs)
    assert next(iter(result['selection']['selected'].values()))=='BOTH_LOW'
    assert result['selection_hash']==digest(result['selection'])
    assert {s['profile'] for s in result['jobs']}=={'CE','BASE','BOTH_LOW'}
    p=folder(tmp_path,specs[0])/'evaluation.json';r=json.loads(p.read_text());r['evaluation_scope']='test';write_json(p,r)
    with pytest.raises(ValueError):queue_nine_tuning.select(cfg,tmp_path,specs)
