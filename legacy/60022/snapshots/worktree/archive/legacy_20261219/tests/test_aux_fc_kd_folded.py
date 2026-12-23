"""Native feature/folding, loss, RNG, gradient, scope and reporting contracts."""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'

from copy import deepcopy
import json
import math
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from collab.aux_fc_kd_folded import (AuxFC, fold_aux_fc, DirectFCKDLoss,
    effective_kd_weight, student_objective, gradient_probe)
from models.ifnet.ifnet import IFNet
from models.eegnet.residual_eegnet import ResidualEEGNet
from experiments.bidir import aux_fc_kd_folded_protocol as p
from experiments.bidir import queue_aux_fc_kd_folded as queue
from experiments.bidir import report_aux_fc_kd_folded as report

torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)


def build(architecture):
    if architecture == 'ifnet':
        return IFNet(4, 128, 2, embed_dim=8, kernel_size=15, patch_size=16)
    return ResidualEEGNet(in_channels=4, samples=128, num_classes=2, kernLength=16)


@pytest.mark.parametrize('architecture', ['ifnet','eegnet'])
def test_literal_native_folding_and_flops(architecture):
    torch.manual_seed(33)
    model = build(architecture).eval()
    head = getattr(model, 'fc' if architecture=='ifnet' else 'fc1')
    # Stress effective norm projection on IFNet rather than an already-small head.
    with torch.no_grad():
        head.weight.mul_(100)
    auxiliary = AuxFC(model, architecture, 666+910007)
    assert auxiliary.aux_fc.weight.shape == head.weight.shape
    assert type(auxiliary.aux_fc) is torch.nn.Linear
    x = torch.randn(3,4,128)
    state = deepcopy(model.state_dict())
    folded = fold_aux_fc(model, auxiliary, architecture)
    assert all(torch.equal(v,state[k]) for k,v in model.state_dict().items())
    if architecture=='ifnet':
        assert head.max_norm == .5 and folded.fc.max_norm == float('inf')
    assert list(model.state_dict()) == list(folded.state_dict())
    assert [type(m) for m in model.modules()] == [type(m) for m in folded.modules()]
    assert sum(v.numel() for v in model.parameters()) == sum(v.numel() for v in folded.parameters())
    assert not any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks for m in folded.modules())
    with torch.no_grad():
        main = model(x)
        aux = auxiliary.take(len(x))
        expected = (main+aux)/2
        actual = folded(x)
    assert float((actual-expected).abs().max()) < 1e-5
    assert torch.equal(actual.argmax(1),expected.argmax(1))
    auxiliary.close()
    def flops(m):
        with torch.no_grad(), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True) as prof:
            m(x)
        return sum(e.flops for e in prof.key_averages())
    assert flops(model) > 0
    assert flops(model) == flops(folded)


@pytest.mark.parametrize('architecture', ['ifnet','eegnet'])
def test_exact_native_flattened_input_rng_and_zero_kd_update(architecture):
    torch.manual_seed(52)
    model = build(architecture).train()
    baseline = deepcopy(model)
    before = torch.get_rng_state().clone()
    auxiliary = AuxFC(model,architecture,666+910007)
    assert torch.equal(before,torch.get_rng_state())
    a2 = AuxFC(baseline,architecture,666+910007)
    assert torch.equal(auxiliary.aux_fc.weight,a2.aux_fc.weight)
    a2.close()
    opt = torch.optim.AdamW(list(model.parameters())+list(auxiliary.parameters()),lr=.001)
    ref_opt = torch.optim.AdamW(baseline.parameters(),lr=.001)
    x,y = torch.randn(4,4,128),torch.tensor([0,1,0,1])
    aux_initial = deepcopy(auxiliary.state_dict())
    for _ in range(3):
        opt.zero_grad(set_to_none=True); ref_opt.zero_grad(set_to_none=True)
        rng = torch.get_rng_state().clone()
        feature,z = model(x,return_features=True)
        aux_z = auxiliary.take(len(x))
        torch.testing.assert_close(aux_z,auxiliary.aux_fc(feature),rtol=0,atol=0)
        after = torch.get_rng_state().clone()
        torch.set_rng_state(rng)
        ref_z = baseline(x)
        assert torch.equal(after,torch.get_rng_state())
        torch.testing.assert_close(z,ref_z,rtol=0,atol=0)
        main = F.cross_entropy(z,y)
        kd,_ = DirectFCKDLoss(4,True)(aux_z,torch.randn_like(aux_z))
        diag = gradient_probe(main,kd*0,model)
        assert diag['grad_cosine'] is None and diag['kd_to_main_ratio']==0
        loss = student_objective(main,kd,0)
        assert loss is main
        loss.backward(); F.cross_entropy(ref_z,y).backward()
        assert all(v.grad is None for v in auxiliary.parameters())
        torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(auxiliary.parameters()),1.)
        torch.nn.utils.clip_grad_norm_(baseline.parameters(),1.)
        opt.step(); ref_opt.step()
    for k,v in model.state_dict().items():
        torch.testing.assert_close(v,baseline.state_dict()[k],rtol=0,atol=0)
    assert all(torch.equal(v,aux_initial[k]) for k,v in auxiliary.state_dict().items())
    auxiliary.close()


@pytest.mark.parametrize('temperature',[2.,4.])
def test_gated_kd_exact_math_teacher_detach_and_no_aux_labels(temperature):
    student=torch.tensor([[1.,-.4,2.],[-1.,1.1,.2],[.3,.8,.1]],dtype=torch.float64,requires_grad=True)
    teacher=torch.tensor([[4.,-2.,1.],[.1,.2,.3],[-3.,4.,.2]],dtype=torch.float64,requires_grad=True)
    actual,diag=DirectFCKDLoss(temperature,True)(student,teacher)
    target=(teacher.detach()/temperature).softmax(1)
    per_trial=(target*(target.log()-(student/temperature).log_softmax(1))).sum(1)*temperature**2
    p1=teacher.detach().softmax(1)
    gate=(1+(p1*p1.log()).sum(1)/math.log(3)).clamp(0,1)
    expected=(per_trial*gate).sum()/(gate.sum()+1e-8)
    torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
    assert diag['mean_gate']==pytest.approx(float(gate.mean()))
    actual.backward()
    assert teacher.grad is None and student.grad.norm()>0
    model=build('eegnet').train()
    auxiliary=AuxFC(model,'eegnet',910673)
    z=model(torch.randn(4,4,128)); az=auxiliary.take(4)
    labels=torch.tensor([0,1,0,1])
    kd,_=DirectFCKDLoss(temperature,True)(az,torch.tensor([[4.,0.]]*4,requires_grad=True))
    ce=F.cross_entropy(z,labels)
    main_param=model.fc1.weight
    assert torch.autograd.grad(kd,main_param,allow_unused=True,retain_graph=True)[0] is None
    assert torch.autograd.grad(ce,auxiliary.aux_fc.weight,allow_unused=True,retain_graph=True)[0] is None
    grad=gradient_probe(ce,.5*kd,model)
    half=gradient_probe(ce,.25*kd,model)
    assert half['kd_to_main_ratio']==pytest.approx(grad['kd_to_main_ratio']*.5)
    assert all(v.grad is None for v in model.parameters())
    student_objective(ce,kd,.5).backward()
    assert main_param.grad is not None and auxiliary.aux_fc.weight.grad is not None
    auxiliary.close()


def test_uniform_teacher_gate_and_frozen_matrix():
    z=torch.randn(4,2,requires_grad=True)
    loss,diag=DirectFCKDLoss(4.,True)(z,torch.zeros_like(z))
    assert loss==0 and diag['mean_gate']==0
    assert torch.count_nonzero(torch.autograd.grad(loss,z)[0])==0
    assert [effective_kd_weight(e) for e in (1,10,11,15,20,100)]==[0,0,.05,.25,.5,.5]
    jobs=p.all_jobs()
    assert len(jobs)==108 and len({json.dumps(s,sort_keys=True) for s in jobs})==108
    assert len(p.parity_jobs())==3
    for pair,ds in p.CASES:
        for arm in p.arms_for(pair):
            assert sum(s['pair']==pair and s['arm']==arm for s in jobs)==27
    params=p.f.parameter_yaml(p.PARAMETERS)
    p.assert_parameters(params,dict(parameters=p.f.parameter_yaml(p.historical.PARAMETERS)))
    changed=deepcopy(params)
    changed['BNCI2014001']['cbramod_ifnet']['aux_fc_kd_folded_t4']['module']['aux_ce_weight']=1
    with pytest.raises(ValueError):
        p.assert_parameters(changed,dict(parameters=p.f.parameter_yaml(p.historical.PARAMETERS)))
    with pytest.raises(ValueError): p.job('mirepnet_eegnet','BNCI2014004','aux_fc_kd_folded_t2',0,666)


def test_dispatch_host_budget_reservations_and_final_grid(tmp_path,monkeypatch):
    records=[dict(gpu=0,pids=[10],free_mb=9000,utilization_percent=80),
             dict(gpu=1,pids=[11,12,13],free_mb=20000,utilization_percent=100),
             dict(gpu=2,pids=[],free_mb=20000,utilization_percent=0)]
    assert queue.allocation(records,{},4)==(4,[])
    records[1]['pids']=[11]
    shared,choices=queue.allocation(records,{99:dict(gpu=2)},4)
    assert shared==3 and [r['gpu'] for r in choices]==[0,1]
    rows=[dict(subject=s,seed=z,accuracy=60+s+z-666,balanced_accuracy=50+s,
               teacher_accuracy=80,teacher_balanced_accuracy=80,main_aux_agree=70+s)
          for s in range(9) for z in p.SEEDS]
    a=report.aggregate(rows)
    assert a['aggregate']['accuracy']==65 and a['aggregate']['main_aux_agree']==74
    shifted=[dict(r,accuracy=r['accuracy']+2) for r in rows]
    stat=report.paired(shifted,list(reversed(rows)),'accuracy')
    assert stat['delta']==2 and stat['ci95']==[2,2] and stat['subject_deltas']==[2]*9
    assert stat['df']==8 and stat['t_crit']==2.306004
    with pytest.raises(ValueError): report.aggregate(rows[:-1]+[rows[0]])
    groups={name:rows for name in ('CE',report.A4,report.A2,report.T4,report.T2,
        report.A4+' Standalone aux_fc',report.A2+' Standalone aux_fc',
        report.T4+' Standalone s_cam',report.T2+' Standalone s_cam',
        'Direct fc KD (gated T=4.0)','Direct fc KD (gated T=2.0)','Direct fc KD (classic T=4.0)')}
    assert sum(len(report.comparisons(groups,pair)) for pair,ds in p.CASES)==42
    monkeypatch.setattr(p,'REPORT',tmp_path/'unpublished')
    monkeypatch.setattr(p, 'verify_frozen', lambda frozen, **kwargs: None)
    monkeypatch.setattr(p,'validate_job',lambda frozen,spec:spec!=p.all_jobs()[-1])
    with pytest.raises(ValueError,match='missing 1'): report.report({})
    assert not p.REPORT.exists()
