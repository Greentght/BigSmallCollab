"""Physio-head algebra, native CE identity, cross-fitting and immutability gates."""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
             'BLIS_NUM_THREADS','OMP_THREAD_LIMIT'):
    os.environ[_key]='1'

import copy
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from collab.physio_head_kd import (PhysioHead,fold_physio_head,distillation_loss,
    freeze_teacher,student_objective,ensemble_scores)
from collab.all45_nocam_vs_kd import classifier
from diagnostics import physio_head_kd_lib as lib
from experiments.bidir import physio_head_kd_protocol as protocol
from experiments.bidir.queue_physio_head_kd import jobs,allocation
from experiments.bidir.report_physio_head_kd import aggregate,paired

torch.set_num_threads(1)
if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)


def small(name,classes=2):
    if name=='ifnet':
        from models.ifnet.ifnet import IFNet
        return IFNet(4,256,classes,embed_dim=8,kernel_size=15,patch_size=32)
    if name=='eegnet':
        from models.eegnet.residual_eegnet import ResidualEEGNet
        return ResidualEEGNet(4,256,classes,kernLength=16)
    from models.adfcnn.adfcnn import ADFCNN_Net
    return ADFCNN_Net(4,256,classes)


def auxiliary(model,name,form):
    k=classifier(model,name).weight.shape[0]
    return PhysioHead(model,name,form,seed=910673,columns=7,
        pi=[.1,.1,.1,.1,.1,.1,.4],
        readout_weight=torch.eye(k,6)+.1,
        readout_bias=torch.arange(k).float()*.1)


@pytest.mark.parametrize('name',['ifnet','eegnet','adfcnn'])
@pytest.mark.parametrize('form',['form1','form2'])
@pytest.mark.parametrize('classes',[2,4])
def test_literal_folding_parameters_flops_hooks_and_native_norm(name,form,classes):
    torch.manual_seed(44)
    model=small(name,classes).eval()
    before=torch.get_rng_state().clone()
    head=auxiliary(model,name,form)
    assert torch.equal(before,torch.get_rng_state())
    if name=='ifnet':
        with torch.no_grad():head.projection.weight.mul_(100.)
    head.project_native_norm_()
    native=classifier(model,name)
    if hasattr(native,'max_norm'):
        assert (head.effective()[0].norm(dim=1)<=native.max_norm+1e-6).all()
    x=torch.randn(3,4,256)
    with torch.no_grad():
        model(x) # materialize native constrained backbone
        main=model(x);_,aux=head.take(len(x))
        state=copy.deepcopy(model.state_dict())
        folded=fold_physio_head(model,head)
        expected=ensemble_scores(main,aux,name,.5)
        actual=folded(x)
    assert all(torch.equal(v,state[k]) for k,v in model.state_dict().items())
    assert float((actual-expected).abs().max())<1e-5
    assert torch.equal(actual.argmax(1),expected.argmax(1))
    assert sum(p.numel() for p in folded.parameters())==sum(p.numel() for p in model.parameters())
    assert [type(m) for m in folded.modules()]==[type(m) for m in model.modules()]
    assert list(folded.state_dict())==list(model.state_dict())
    assert all(not(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks) for m in folded.modules())
    head.close()
    def flops(m):
        with torch.no_grad(),torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as prof:
            m(x)
        return sum(e.flops for e in prof.key_averages())
    assert flops(model)>0
    assert flops(model)==flops(folded)


@pytest.mark.parametrize('name',['ifnet','eegnet','adfcnn'])
@pytest.mark.parametrize('form',['form1','form2'])
def test_zero_kd_exact_multiple_native_ce_updates(name,form):
    torch.manual_seed(19)
    model=small(name).train();reference=copy.deepcopy(model)
    head=auxiliary(model,name,form)
    initial=copy.deepcopy(head.state_dict())
    opt=torch.optim.AdamW(list(model.parameters())+list(head.parameters()),lr=.001)
    refopt=torch.optim.AdamW(reference.parameters(),lr=.001)
    for _ in range(3):
        x=torch.randn(4,4,256);y=torch.tensor([0,1,0,1]);rng=torch.get_rng_state()
        opt.zero_grad(set_to_none=True)
        z=model(x);rep,aux=head.take(4)
        kd=distillation_loss(head,rep,aux,rep.detach()+.1)
        ce=F.cross_entropy(z,y);loss=student_objective(ce,kd,0.)
        assert loss is ce
        loss.backward()
        assert all(p.grad is None for p in head.parameters())
        torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(head.parameters()),1.)
        opt.step()
        torch.set_rng_state(rng);refopt.zero_grad(set_to_none=True)
        rz=reference(x);assert torch.equal(z,rz)
        F.cross_entropy(rz,y).backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(),1.);refopt.step()
        assert all(torch.equal(v,reference.state_dict()[k]) for k,v in model.state_dict().items())
    assert all(torch.equal(v,initial[k]) for k,v in head.state_dict().items())
    model.eval()
    with torch.no_grad():
        expected=model(x)
        folded=fold_physio_head(model,head,alpha=0.)
        actual=folded(x)
        assert torch.equal(actual.argmax(1),expected.argmax(1))
        assert float((actual-expected).abs().max())<1e-5
    head.close()


def test_strict_oof_held_label_invariance_physiology_and_teacher():
    rng=np.random.default_rng(66);n=60;k=2
    y=np.tile(np.arange(k),n//k)
    raw=rng.normal(size=(n,22,1000))
    primitive=lib.primitives(raw,'BNCI2014001')
    split=lib.folds(y,666);tr,va=split[0]
    changed=y.copy();changed[va[0]]=1-changed[va[0]]
    x=rng.normal(size=(n,25)).astype(np.float32)
    def compute(labels):
        tp=lib.subset(primitive,tr);vp=lib.subset(primitive,va)
        p=lib.physiology(tp,labels[tr],vp)
        factor=lib.factor_oof(tp,labels[tr],k,lib.folds(labels[tr],667))
        heads=lib.head_fit(x[tr],labels[tr],x[va],p,factor,668,primitive=tp)
        return lib.factor_fit(p,labels[tr],k)[1],heads
    a,ha=compute(y);b,hb=compute(changed)
    assert np.array_equal(a,b)
    for name in lib.VARIANTS:
        assert np.array_equal(ha[name]['rep_test'],hb[name]['rep_test'])
        assert np.array_equal(lib.logits(ha[name],'test'),lib.logits(hb[name],'test'))
    with pytest.raises(ValueError):lib.validate_folds([(tr,tr)]*5,n)


@pytest.mark.parametrize('classes,expected_width',[(2,40),(4,88)])
def test_form2_reuses_joint_four_band_pca16_stage_a(classes,expected_width):
    rng=np.random.default_rng(93)
    labels=np.tile(np.arange(classes),16)
    raw=rng.normal(size=(len(labels),22,1000))
    primitive=lib.primitives(raw,'BNCI2014001' if classes==2 else 'BNCI2014001-4')
    p=lib.physiology(primitive,labels,lib.subset(primitive,np.arange(3)))
    assert p['joint_riem_train'].shape[1]==16
    assert p['phi_train'].shape==(len(labels),expected_width)
    assert all(x.shape[1]==16 for x in p['riem_train'])
    assert p['riem_full_train'].shape[1]==4*22*23//2


def test_frozen_teacher_parameters_and_buffers_immutable():
    torch.manual_seed(42)
    teacher=freeze_teacher(torch.nn.Sequential(torch.nn.Linear(4,8),torch.nn.BatchNorm1d(8),
                                               torch.nn.Dropout(.5),torch.nn.Linear(8,2)))
    snapshot=copy.deepcopy(teacher.state_dict())
    for _ in range(3):
        target=teacher(torch.randn(5,4))
        student=torch.randn(5,2,requires_grad=True)
        F.mse_loss(student,target).backward()
    assert all(not p.requires_grad and p.grad is None for p in teacher.parameters())
    assert all(torch.equal(v,snapshot[k]) for k,v in teacher.state_dict().items())


def test_selection_uses_training_only_nll_and_accuracy_guard():
    stats={n:dict(nll=1.,accuracy=60.) for n in lib.VARIANTS}
    assert lib.select_variant(stats,'form1')=='form1_proj_plus_res'
    stats['form1_joint_ce_align']=dict(nll=.9,accuracy=59.)
    assert lib.select_variant(stats,'form1')=='form1_proj_plus_res'
    stats['form1_joint_ce_align']['accuracy']=60.
    assert lib.select_variant(stats,'form1')=='form1_joint_ce_align'


def test_rank_deficient_form2_readout_norm_projection_is_finite():
    model=small('ifnet').eval()
    row=torch.tensor([[1.,-.5,.3,.2]])
    head=PhysioHead(model,'ifnet','form2',seed=99,readout_weight=torch.cat([row,-row+1e-8]),
                    readout_bias=torch.zeros(2))
    with torch.no_grad():head.projection.weight.mul_(100.)
    head.project_native_norm_()
    assert torch.isfinite(head.projection.weight).all()
    assert head.projection.weight.norm()<1000
    assert head.effective()[0].norm(dim=1).max()<=.5+1e-6
    head.close()


@pytest.mark.parametrize('name',['ifnet','eegnet','adfcnn'])
@pytest.mark.parametrize('classes',[2,4])
def test_conditioned_form2_large_frozen_readout_preserves_physical_map_and_fold(name,classes):
    torch.manual_seed(19)
    model=small(name,classes).eval()
    v=torch.randn(classes,8)*10000
    scale=1./torch.linalg.vector_norm(v,dim=0).clamp_min(1.)
    head=PhysioHead(model,name,'form2',seed=99,readout_weight=v,readout_bias=torch.zeros(classes),
                    feature_scale=scale,feature_offset=torch.zeros(8))
    assert torch.equal(head.readout_weight,v)
    x=torch.randn(3,4,256)
    with torch.no_grad():
        model(x);main=model(x);physical,aux=head.take(len(x))
        torch.testing.assert_close(F.linear(physical,v),aux,rtol=0,atol=1e-5)
        actual=fold_physio_head(model,head)(x)
        expected=ensemble_scores(main,aux,name,.5)
    assert float((actual-expected).abs().max())<1e-5
    assert torch.equal(actual.argmax(1),expected.argmax(1))
    head.close()


def test_grid_resource_reservations_and_paired_completeness():
    p=protocol
    from experiments.bidir.gpu_dispatch import settings
    assert len(jobs('stepA'))==54
    assert len(jobs('stepB'))==162
    assert len(jobs('parity'))==3
    assert len(p.ARMS[1:])*len(jobs('stepB'))==972
    records=[dict(gpu=0,pids=[1,2,3],free_mb=20000,utilization_percent=100),
             dict(gpu=1,pids=[],free_mb=20000,utilization_percent=10),
             dict(gpu=2,pids=[],free_mb=20000,utilization_percent=0)]
    count,choices=allocation(records,{99:dict(gpu=2)},{},4,settings())
    assert count==1 and [r['gpu'] for r in choices]==[1]
    records[0]['utilization_percent']=99
    assert [r['gpu'] for r in allocation(records,{}, {},4,settings())[1]]==[2,1,0]
    rows=[dict(subject=s,seed=z,accuracy=60+s+(z-666)) for s in range(9) for z in p.SEEDS]
    assert aggregate(rows)==65
    assert aggregate(rows[:-1]) is None
    with pytest.raises(ValueError):aggregate(rows[:-1]+rows[:1])
    d=paired([dict(r,accuracy=r['accuracy']+2) for r in rows],list(reversed(rows)))
    assert d['delta']==2 and d['ci95_low']==2 and d['ci95_high']==2 and d['wins']==9
    assert paired(rows[:-1],rows) is None


def test_no_physiology_control_matches_residual_column_scale_and_excludes_physio():
    from experiments.bidir.run_physio_head_kd import targets_for
    rng=np.random.default_rng(24)
    matrix=rng.normal(size=(20,2,7))
    audit=dict(oof_representations=dict(form1_proj_plus_res=matrix))
    a=targets_for(audit,'frozen_fm_only_folded')[1].copy()
    matrix[:,:,:6]=rng.normal(size=(20,2,6))*1e6
    b=targets_for(audit,'frozen_fm_only_folded')[1]
    assert np.array_equal(a,b)
    assert np.array_equal(a,matrix[:,:,-1:])


def test_fixed_parameters_and_cached_target_identity_are_explicit(tmp_path,monkeypatch):
    params=protocol.f.parameter_yaml(protocol.PARAMETERS)
    protocol.validate_parameters(params)
    changed=copy.deepcopy(params)
    changed['entries']['BNCI2014001']['cbramod_ifnet']['arms']['form1_oof_folded']['temperature']=2.
    with pytest.raises(ValueError):protocol.validate_parameters(changed)
    ident=dict(source_manifest_sha256='source',train_uid_sha256='train',test_uid_sha256='test')
    frozen=dict(protocol=dict(fixed=True),references={'BNCI2014001:ifnet:0:666':dict(identity=ident)})
    stored=dict(identity=dict(ident,dataset='BNCI2014001',subject=0,seed=666,
        protocol=frozen['protocol'],frozen_sha256=protocol.f.digest(frozen)),
        teacher=dict(architecture='cbramod',parameter_immutability=True,block=3,random_init=False,teacher_optimizer=False))
    protocol.verify_target_identity(frozen,stored,'BNCI2014001',0,666,'cbramod')
    wrong=copy.deepcopy(stored);wrong['identity']['train_uid_sha256']='wrong'
    with pytest.raises(ValueError):protocol.verify_target_identity(frozen,wrong,'BNCI2014001',0,666,'cbramod')
    wrong=copy.deepcopy(stored);wrong['teacher']['random_init']=True
    with pytest.raises(ValueError):protocol.verify_target_identity(frozen,wrong,'BNCI2014001',0,666,'cbramod')
    monkeypatch.setattr(protocol,'ROOT',tmp_path)
    stored['identity']['frozen_sha256']='prior'
    with pytest.raises(ValueError,match='Unregistered'):
        protocol.verify_target_identity(frozen,stored,'BNCI2014001',0,666,'cbramod')
