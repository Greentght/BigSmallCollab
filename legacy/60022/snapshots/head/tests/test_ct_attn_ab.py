"""Native folding, independent loss oracle, RNG parity, scheduler and grid gates."""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key]='1'
import copy
import math
from pathlib import Path
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from collab.ct_attn_kd import CTAttentionReceiver, CTAttentionKDLoss, fold_factorized
from collab.window_class_cam_kd import DetachedSpatialCAMProbe
from collab.direct_fc_kd import student_objective, effective_kd_weight
from experiments.bidir.ce_rng_replay import adapter
from experiments.bidir.queue_all45_nocam_vs_kd import allocation
from experiments.bidir import ct_attn_ab_protocol as p
from experiments.bidir.report_ct_attn_ab import summarize

torch.set_num_threads(1)
if torch.get_num_interop_threads()!=1:
    torch.set_num_interop_threads(1)


def small(name,classes=2):
    return adapter(name,'BNCI2014001',3,torch.device('cpu')).build(classes)


def inputs(name):
    return torch.randn(4,6 if name=='ifnet' else 3,1000)


@pytest.mark.parametrize('architecture',('ifnet','eegnet'))
@pytest.mark.parametrize('classes',(2,4))
def test_factorized_literal_folding(architecture,classes):
    torch.manual_seed(19)
    model = small(architecture,classes).eval()
    rng = torch.get_rng_state().clone()
    head = CTAttentionReceiver(model,architecture,'a',910673)
    assert torch.equal(rng,torch.get_rng_state())
    assert torch.equal(head.A,torch.ones_like(head.A))
    with torch.no_grad():
        head.A.copy_(torch.randn_like(head.A))  # signed, nonconstant temporal weights
        x = inputs(architecture)
        model(x)  # materialize constrained backbone
        main = model(x); aux,win = head.take(len(x))
        state = {k:v.clone() for k,v in model.state_dict().items()}
        merged = fold_factorized(model,head,architecture)
        actual = merged(x)
        expected = .5*main+.5*aux
        assert float((actual-expected).abs().max())<1e-5
        assert torch.equal(actual.argmax(1),expected.argmax(1))
        assert all(torch.equal(v,model.state_dict()[k]) for k,v in state.items())
        assert sum(v.numel() for v in merged.parameters())==sum(v.numel() for v in model.parameters())
        assert [type(m) for m in model.modules()]==[type(m) for m in merged.modules()]
        assert [(k,v.shape) for k,v in model.state_dict().items()]==[(k,v.shape) for k,v in merged.state_dict().items()]
        assert all(not m._forward_hooks and not m._forward_pre_hooks for m in merged.modules())
        if architecture=='ifnet':
            assert merged.fc.max_norm==float('inf')
        assert win.shape==(4,classes,4)
        assert 0<head.temporal_statistics()['negative_fraction']<1
    head.close()


@pytest.mark.parametrize('architecture',('ifnet','eegnet'))
def test_folded_flops_equal_native(architecture):
    model = small(architecture).eval(); head = CTAttentionReceiver(model,architecture,'a',33)
    x = inputs(architecture)
    with torch.no_grad():
        model(x)
    merged = fold_factorized(model,head,architecture); head.close()
    def count(m):
        with torch.no_grad(),torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as prof:
            m(x)
        return sum(e.flops for e in prof.key_averages())
    native=count(model)
    assert native>0 and count(merged)==native


@pytest.mark.parametrize('route',('a','b'))
@pytest.mark.parametrize('mode',('real','uniform','shuffled'))
@pytest.mark.parametrize('classes',(2,4))
def test_joint_and_wcc_against_independent_oracle(route,mode,classes):
    torch.manual_seed(31)
    t = (3*torch.randn(5,classes,4)).requires_grad_()
    s = torch.randn(5,classes,4,requires_grad=True)
    loss,diag = CTAttentionKDLoss(route,mode)(t,s)
    target = torch.zeros_like(t) if mode=='uniform' else t.detach()
    q1 = target.softmax(1)
    entropy = -(q1*q1.clamp_min(1e-12).log()).sum(1)
    gate = torch.ones_like(entropy) if mode=='uniform' else (1-entropy/math.log(classes)).clamp(0,1)
    if mode=='shuffled':
        target,gate = target.roll(1,0),gate.roll(1,0)
    # Explicit target*(log(target)-log(student)) oracle, T^2=16.
    q=(target/4).softmax(1)
    kl=(q*(q.log()-(s/4).log_softmax(1))).sum(1)*16
    expected_wcc=(kl*gate).sum()/(gate.sum()+1e-8)
    qjoint=(target.flatten(1)/4).softmax(1)
    joint_bins=(qjoint*(qjoint.log()-(s.flatten(1)/4).log_softmax(1))).sum(1)*16
    gt=gate.mean(1)
    expected_joint=(joint_bins*gt).sum()/(gt.sum()+1e-8)
    expected = expected_wcc+(.5*expected_joint if route=='b' else 0)
    torch.testing.assert_close(loss,expected,atol=2e-6,rtol=2e-5)
    assert abs(diag['joint_ct_loss']-float(expected_joint))<2e-6
    loss.backward()
    assert t.grad is None and s.grad is not None and torch.isfinite(s.grad).all()


@pytest.mark.parametrize('architecture',('ifnet','eegnet'))
@pytest.mark.parametrize('route',('a','b'))
def test_receiver_exact_operations_and_rng(architecture,route):
    m=small(architecture)
    state=torch.get_rng_state().clone()
    head=CTAttentionReceiver(m,architecture,route,910673)
    assert torch.equal(state,torch.get_rng_state())
    feature=torch.randn(3,head.channels,head.steps,requires_grad=True)
    z,w=head(feature)
    attended=feature*head.A[None] if route=='a' else feature*(1+head.gate(feature).tanh())
    maps=head.readout(attended)
    torch.testing.assert_close(z,maps.mean(-1),rtol=0,atol=0)
    torch.testing.assert_close(w,F.adaptive_avg_pool1d(maps,4),rtol=0,atol=0)
    CTAttentionKDLoss(route)(torch.randn_like(w),w)[0].backward()
    assert feature.grad is not None and all(v.grad is not None for v in head.parameters())
    head.close()


class ToyTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone=nn.Sequential(nn.Linear(200,200),nn.Dropout(.2))
        self.fc=nn.Linear(200,2)
    def forward(self,x):
        return self.fc(self.backbone(x).mean((1,2)))


@pytest.mark.parametrize('architecture',('ifnet','eegnet'))
@pytest.mark.parametrize('route',('a','b'))
def test_zero_kd_exact_teacher_and_student_steps(architecture,route):
    torch.manual_seed(58)
    teacher,student=ToyTeacher(),small(architecture)
    original_t,original_s=copy.deepcopy(teacher),copy.deepcopy(student)
    rng=torch.get_rng_state().clone()
    head=CTAttentionReceiver(student,architecture,route,910673)
    probe=DetachedSpatialCAMProbe(teacher,'cbramod',2,3,920669)
    assert torch.equal(rng,torch.get_rng_state())
    opt_t=torch.optim.AdamW(teacher.parameters(),lr=.001)
    opt_s=torch.optim.AdamW(list(student.parameters())+list(head.parameters()),lr=.001)
    ref_t=torch.optim.AdamW(original_t.parameters(),lr=.001)
    ref_s=torch.optim.AdamW(original_s.parameters(),lr=.001)
    opt_p=torch.optim.AdamW(probe.parameters(),lr=.001)
    head_before={k:v.clone() for k,v in head.state_dict().items()}
    x,tx,y=inputs(architecture),torch.randn(4,3,4,200),torch.tensor([0,1,0,1])
    for _ in range(3):
        opt_t.zero_grad(); opt_s.zero_grad(); opt_p.zero_grad()
        ref_t.zero_grad(); ref_s.zero_grad()
        rng=torch.get_rng_state().clone()
        tz=teacher(tx); pz,tw=probe.take(4)
        F.cross_entropy(tz,y).backward()
        torch.nn.utils.clip_grad_norm_(teacher.parameters(),1.); opt_t.step()
        teacher_grad=[v.grad.clone() for v in teacher.parameters()]
        F.cross_entropy(pz,y).backward(); opt_p.step()
        assert all(torch.equal(v.grad,g) for v,g in zip(teacher.parameters(),teacher_grad))
        z=student(x); aux,sw=head.take(4)
        ce=F.cross_entropy(z,y)
        kd,_=CTAttentionKDLoss(route)(tw,sw)
        loss=student_objective(ce,kd,0.)
        assert loss is ce
        loss.backward()
        assert all(v.grad is None for v in head.parameters())
        torch.nn.utils.clip_grad_norm_(list(student.parameters())+list(head.parameters()),1.); opt_s.step()
        torch.set_rng_state(rng)
        expected_t=original_t(tx); F.cross_entropy(expected_t,y).backward()
        torch.nn.utils.clip_grad_norm_(original_t.parameters(),1.); ref_t.step()
        expected_s=original_s(x); F.cross_entropy(expected_s,y).backward()
        torch.nn.utils.clip_grad_norm_(original_s.parameters(),1.); ref_s.step()
        assert torch.equal(tz,expected_t) and torch.equal(z,expected_s)
        for model,ref in ((teacher,original_t),(student,original_s)):
            assert all(torch.equal(v,ref.state_dict()[k]) for k,v in model.state_dict().items())
    assert all(torch.equal(v,head.state_dict()[k]) for k,v in head_before.items())
    head.close();probe.close()


def test_own_uid_count_ignores_other_users_and_deduplicates():
    uid=os.getuid()
    lookup=lambda pid: uid if pid in (11,12,13,14) else uid+1
    records=[dict(gpu=0,pids=[],free_mb=24256,utilization_percent=0),
             dict(gpu=1,pids=[81,82,83,84,85],free_mb=20000,utilization_percent=0),
             dict(gpu=2,pids=[11,12],free_mb=20000,utilization_percent=1)]
    own,choices=allocation(records,{},4,lookup)
    assert own==2 and [x['gpu'] for x in choices]==[0]
    own,choices=allocation(records,{11:dict(gpu=2),13:dict(gpu=3)},4,lookup)
    assert own==3 and choices[0]['gpu']==0
    assert allocation(records,{13:dict(gpu=3),14:dict(gpu=4)},4,lookup)==(4,[])
    # NVIDIA query can repeat a PID across GPUs; count processes only once.
    records.append(dict(gpu=5,pids=[11],free_mb=24000,utilization_percent=0))
    assert allocation(records,{},4,lookup)[0]==2


@pytest.mark.parametrize('pids,free,util,eligible', [([],16000,10.,True),([],15999,0,False),([],24256,10.1,False),([999],24256,0,False),([],24256,-1,False),([],24256,float('nan'),False)])
def test_strict_idle_boundaries(pids,free,util,eligible):
    records=[dict(gpu=0,pids=pids,free_mb=free,utilization_percent=util)]
    assert bool(allocation(records,{},4,lambda _:os.getuid()+1)[1]) is eligible
    assert allocation(records,{22:dict(gpu=0)},4)[1]==[]


def test_priority_grid_parity_and_recipes():
    jobs=p.all_jobs()
    assert len(jobs)==486 and len({tuple(j.values()) for j in jobs})==486
    assert all(j['arm'].endswith('_real') for j in jobs[:162])
    assert all(not j['arm'].endswith('_real') for j in jobs[162:])
    assert len(p.parity_jobs())==6
    assert {j['pair']+'/'+j['dataset'] for j in jobs[:162]}=={pair+'/'+ds for pair,ds in p.CASES}
    parameters=p.f.parameter_yaml(p.PARAMETERS)
    for ds,pairs in parameters.items():
        for pair,arms in pairs.items():
            assert tuple(arms)==p.ARMS
            for arm,entry in arms.items():
                assert entry['epochs']==100 and entry['seeds']==[666,667,668]
                assert entry['module']['aux_ce_weight']==0
                assert entry['module']['head_seed_offset']==910007
    with pytest.raises(ValueError):
        p.job(*p.CASES[0],'route_a_uniform',0,666,True)
    assert [effective_kd_weight(i) for i in (1,10,11,20,100)]==[0.,0.,.05,.5,.5]


def test_report_requires_all_27_and_rejects_duplicates():
    rows=[dict(subject=s,seed=z,accuracy=float(s),balanced_accuracy=float(2*s)) for s in range(9) for z in p.SEEDS]
    assert summarize(rows)['accuracy']==4.
    assert summarize(rows[:-1]) is None
    with pytest.raises(ValueError):
        summarize(rows+[rows[0]])
    assert p.REPORT==Path('/home/lixinli/BigSmallCollab/results/ct_attn_ab_100_v1')
    assert str(p.ROOT).startswith('/data1/llx/BigSmallcollab/results/bidir/')
    assert not p.REPORT.parent.is_symlink()


def test_shared_pending_reservations_drop_dead_foreign_and_reused_pids(tmp_path,monkeypatch):
    import json
    from experiments.bidir import queue_all45_nocam_vs_kd as queue
    path=tmp_path/'reservations.json'
    path.write_text(json.dumps({'1':{'gpu':0,'pid_token':'a'},'2':{'gpu':1,'pid_token':'b'},'3':{'gpu':2,'pid_token':'c'},'4':{'gpu':3,'pid_token':'d'}}))
    monkeypatch.setattr(queue,'SHARED_RESERVATIONS',path)
    monkeypatch.setattr(queue,'pid_uid',lambda pid: os.getuid() if pid in (1,2,4) else os.getuid()+1)
    monkeypatch.setattr(queue,'pid_token',lambda pid: {1:'a',2:None,3:'c',4:'reused',5:'e'}[pid])
    assert queue.shared_reservations()=={1:{'gpu':0,'pid_token':'a'}}
    monkeypatch.setattr(queue,'pid_uid',lambda pid:os.getuid())
    queue.reserve_shared(5,dict(gpu=4,pid_token='e'),'/external/owner')
    assert set(queue.shared_reservations())=={1,3,5}


@pytest.mark.parametrize('route',('a','b'))
def test_uniform_is_teacher_independent_and_shuffled_rolls_gate(route):
    torch.manual_seed(333)
    student=torch.randn(4,2,4)
    teacher=torch.randn_like(student)*torch.arange(1,5)[:,None,None]
    uniform=CTAttentionKDLoss(route,'uniform')
    assert torch.equal(uniform(teacher,student)[0],uniform(teacher+99*torch.randn_like(teacher),student)[0])
    real=CTAttentionKDLoss(route,'real'); shuffled=CTAttentionKDLoss(route,'shuffled')
    t,g=real.targets(teacher,student); ts,gs=shuffled.targets(teacher,student)
    assert torch.equal(ts,t.roll(1,0)) and torch.equal(gs,g.roll(1,0))
    assert not torch.equal(g,gs)
    with pytest.raises(ValueError):
        CTAttentionKDLoss(route,'unknown')


def test_folding_rejects_dynamic_or_train_mode():
    model=small('eegnet')
    head=CTAttentionReceiver(model,'eegnet','a',11)
    with pytest.raises(ValueError):
        fold_factorized(model,head,'eegnet')
    head.close()
    dynamic=CTAttentionReceiver(model,'eegnet','b',11)
    with pytest.raises(ValueError):
        fold_factorized(model.eval(),dynamic,'eegnet')
    dynamic.close()
