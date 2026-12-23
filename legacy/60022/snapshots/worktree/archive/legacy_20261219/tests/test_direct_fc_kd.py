"""Loss/gradient math, fixed scope, host budget, and final-report gates."""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'

from copy import deepcopy
import json
import math
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from collab.direct_fc_kd import DirectFCKDLoss, effective_kd_weight, student_objective, gradient_probe
from experiments.bidir import direct_fc_kd_protocol as p
from experiments.bidir import queue_direct_fc_kd as queue
from experiments.bidir import report_direct_fc_kd as report

torch.set_num_threads(1)
if torch.get_num_interop_threads()!=1:
    torch.set_num_interop_threads(1)


@pytest.mark.parametrize('temperature',[1.,2.,4.])
@pytest.mark.parametrize('gated',[False,True])
def test_exact_loss_math_and_temperature_squared(temperature,gated):
    student=torch.tensor([[1.,-.4,2.],[-1.,1.1,.2],[.3,.8,.1]],dtype=torch.float64,requires_grad=True)
    teacher=torch.tensor([[4.,-2.,1.],[.1,.2,.3],[-3.,4.,.2]],dtype=torch.float64,requires_grad=True)
    actual,diag=DirectFCKDLoss(temperature,gated)(student,teacher)
    target=(teacher.detach()/temperature).softmax(1)
    log_student=(student/temperature).log_softmax(1)
    unscaled=(target*(target.log()-log_student)).sum(1)
    p1=teacher.detach().softmax(1)
    gate=(1+(p1*p1.log()).sum(1)/math.log(3)).clamp(0,1) if gated else torch.ones(3,dtype=torch.float64)
    expected=(unscaled*gate).sum()/(gate.sum()+1e-8) if gated else unscaled.mean()
    torch.testing.assert_close(actual,expected*temperature**2,rtol=1e-12,atol=1e-12)
    assert diag['mean_gate']==pytest.approx(float(gate.mean()))
    actual.backward()
    assert teacher.grad is None
    assert torch.isfinite(student.grad).all() and student.grad.norm()>0


def test_gate_uses_temperature_one_and_matches_wcc_trial_broadcast():
    from collab.window_class_cam_kd import WindowClassCAMKDLoss
    teacher=torch.tensor([[8.,0.],[.2,.1],[0.,0.]],requires_grad=True)
    student=torch.tensor([[.1,.3],[-.3,.6],[1.,0.]],requires_grad=True)
    a,da=DirectFCKDLoss(2.,True)(student,teacher)
    b,db=DirectFCKDLoss(4.,True)(student,teacher)
    assert da['mean_gate']==db['mean_gate']
    expected,_=WindowClassCAMKDLoss(2.,target_mode='trial_to_window_kd')(
        None,student.unsqueeze(-1),teacher_logits=teacher)
    torch.testing.assert_close(a,expected)
    assert not torch.isclose(a,b)
    zero,_=DirectFCKDLoss(4.,True)(student,torch.zeros_like(teacher))
    assert zero==0
    grad=torch.autograd.grad(zero,student)[0]
    assert torch.count_nonzero(grad)==0


def test_zero_weight_is_exact_ce_graph_and_update():
    torch.manual_seed(12)
    a=torch.nn.Linear(3,2)
    b=deepcopy(a)
    x=torch.randn(5,3)
    y=torch.tensor([0,1,0,1,1])
    oa=torch.optim.AdamW(a.parameters(),lr=.001)
    ob=torch.optim.AdamW(b.parameters(),lr=.001)
    for _ in range(3):
        oa.zero_grad(set_to_none=True)
        ob.zero_grad(set_to_none=True)
        z=a(x)
        main=F.cross_entropy(z,y)
        kd,_=DirectFCKDLoss()(z,torch.randn_like(z,requires_grad=True))
        loss=student_objective(main,kd,0.)
        assert loss is main
        diag=gradient_probe(main,kd*0,a)
        assert diag['grad_cosine'] is None and diag['kd_to_main_ratio']==0
        loss.backward()
        F.cross_entropy(b(x),y).backward()
        for av,bv in zip(a.parameters(),b.parameters()):
            torch.testing.assert_close(av.grad,bv.grad,rtol=0,atol=0)
        oa.step()
        ob.step()
    for av,bv in zip(a.parameters(),b.parameters()):
        torch.testing.assert_close(av,bv,rtol=0,atol=0)


def test_gradient_diagnostic_is_weighted_and_does_not_accumulate():
    model=torch.nn.Linear(2,2)
    z=model(torch.tensor([[1.,2.],[3.,1.]]))
    main=F.cross_entropy(z,torch.tensor([0,1]))
    kd,_=DirectFCKDLoss()(z,torch.tensor([[4.,0.],[4.,0.]]))
    full=gradient_probe(main,kd,model)
    half=gradient_probe(main,.5*kd,model)
    assert half['kd_to_main_ratio']==pytest.approx(full['kd_to_main_ratio']*.5)
    assert half['grad_cosine']==pytest.approx(full['grad_cosine'])
    assert all(v.grad is None for v in model.parameters())


def test_warmup_ramp_and_fixed_matrix():
    assert [effective_kd_weight(e) for e in (1,10,11,15,20,100)]==[0.,0.,.05,.25,.5,.5]
    assert effective_kd_weight(100,0.)==0.
    jobs=p.all_jobs()
    assert len(jobs)==189 and len({json.dumps(s,sort_keys=True) for s in jobs})==189
    assert len(p.parity_jobs())==3
    for pair,ds in p.CASES:
        for arm in p.arms_for(pair):
            assert sum(s['pair']==pair and s['arm']==arm for s in jobs)==27
    old=dict(parameters=p.f.parameter_yaml(p.historical.PARAMETERS))
    params=p.f.parameter_yaml(p.PARAMETERS)
    p.assert_parameters(params,old)
    changed=deepcopy(params)
    changed['BNCI2014001']['cbramod_ifnet']['direct_fc_kd_classic']['student']['batch_size']=32
    with pytest.raises(ValueError,match='declared'):
        p.assert_parameters(changed,old)
    with pytest.raises(ValueError,match='fixed'):
        p.job('cbramod_eegnet','BNCI2014004','direct_fc_kd_gated_t2',0,666)
    with pytest.raises(ValueError,match='fixed'):
        p.job('cbramod_ifnet','BNCI2014001','direct_fc_kd_classic',1,666,True)


def test_observed_host_budget_and_pending_cuda_guards():
    records=[dict(gpu=0,pids=[10],free_mb=9000,utilization_percent=80),
             dict(gpu=1,pids=[11,12,13],free_mb=20000,utilization_percent=100),
             dict(gpu=2,pids=[],free_mb=20000,utilization_percent=0)]
    shared,choices=queue.allocation(records,{},4)
    assert shared==4 and not choices
    records[1]['pids']=[11]
    shared,choices=queue.allocation(records,{99:dict(gpu=2)},4)
    assert shared==3 and [r['gpu'] for r in choices]==[0,1]
    shared,choices=queue.allocation(records,{10:dict(gpu=0)},4)
    assert shared==2 and choices[0]['gpu']==2
    records[2]['free_mb']=8000
    assert 2 not in [r['gpu'] for r in queue.allocation(records,{},4)[1]]


def synthetic_rows(offset=0.):
    return [dict(subject=s,seed=z,accuracy=60+s+(z-666)+offset,
                 balanced_accuracy=50+s+2*(z-666)+offset,
                 teacher_accuracy=80+s,teacher_balanced_accuracy=78+s)
            for s in range(9) for z in p.SEEDS]


def test_subject_pairing_equal_seed_aggregation_and_all_requested_contrasts():
    rows=synthetic_rows()
    a=report.aggregate(rows)
    assert a['aggregate']['accuracy']==65
    assert a['aggregate']['balanced_accuracy']==56
    assert a['per_seed']['666']['accuracy']==64
    assert a['per_subject']['0']['accuracy']==61
    shifted=synthetic_rows(2.)
    stat=report.paired(shifted,list(reversed(rows)),'accuracy')
    assert stat['delta']==2 and stat['subject_deltas']==[2.]*9
    assert stat['ci95']==[2.,2.] and stat['df']==8 and stat['t_crit']==2.306004
    assert (stat['pos'],stat['zero'],stat['neg'])==(9,0,0)
    varied=deepcopy(rows)
    for row in varied:
        row['accuracy']+=row['subject']-4
    stat=report.paired(varied,rows,'accuracy')
    assert stat['delta']==0 and stat['ci95'][0]<0<stat['ci95'][1]
    assert (stat['pos'],stat['zero'],stat['neg'])==(4,1,4)
    assert stat['verdict']=='inconclusive'
    groups={name:shifted for name in ('CE',report.T4,report.T2,report.V1,*p.ARMS)}
    assert sum(len(report.comparisons(groups,pair)) for pair,ds in p.CASES)==42
    with pytest.raises(ValueError,match='unique'):
        report.aggregate(rows[:-1]+[rows[0]])
    with pytest.raises(ValueError,match='unique'):
        report.aggregate(rows[:-1])


def test_no_final_report_for_incomplete_matrix(tmp_path,monkeypatch):
    monkeypatch.setattr(p,'REPORT',tmp_path/'unpublished')
    monkeypatch.setattr(p, 'verify_frozen', lambda frozen, **kwargs: None)
    monkeypatch.setattr(p,'validate_job',lambda frozen,spec:spec!=p.all_jobs()[-1])
    with pytest.raises(ValueError,match='missing 1'):
        report.report({})
    assert not p.REPORT.exists()
