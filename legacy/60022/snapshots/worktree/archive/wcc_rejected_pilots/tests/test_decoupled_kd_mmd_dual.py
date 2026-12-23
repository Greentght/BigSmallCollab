"""Causal loss, RNG, fusion, aggregation and dispatch guards for the pilot."""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
             'BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'

import copy
import math
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from diagnostics import decoupled_kd_mmd_dual_experiment as p


@pytest.mark.parametrize('mmd_weight',[0.,.5])
def test_mimic_never_evaluates_ce_and_has_no_label_gradient(mmd_weight):
    torch.manual_seed(7)
    z = torch.randn(8,4,requires_grad=True)
    h = torch.randn(8,5,requires_grad=True)
    zt = torch.randn(8,4,requires_grad=True)
    ht = torch.randn(8,7,requires_grad=True)
    proj = p.isolated_projector(5,7,51,'cpu')
    def loss(labels):
        return p.objective(z,h,zt,ht,proj,labels,ce_weight=0.,kd_weight=1.,mmd_weight=mmd_weight)
    with patch.object(F,'cross_entropy',side_effect=AssertionError('CE must never be called')):
        a = loss(None)
        b = loss(torch.arange(8)%4)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        ga = torch.autograd.grad(a,z,retain_graph=True)[0]
        gb = torch.autograd.grad(b,z,retain_graph=True)[0]
        torch.testing.assert_close(ga,gb,rtol=0,atol=0)
        b.backward()
    assert z.grad.abs().sum()>0
    assert zt.grad is None and ht.grad is None
    if mmd_weight:
        assert h.grad.abs().sum()>0 and proj.weight.grad.abs().sum()>0
    else:
        assert h.grad is None and proj.weight.grad is None


def test_kd_formula_and_joint_weights():
    z,h,zt,ht = torch.randn(6,3),torch.randn(6,5),torch.randn(6,3),torch.randn(6,7)
    proj=p.isolated_projector(5,7,8,'cpu'); y=torch.arange(6)%3
    kd=16*F.kl_div(F.log_softmax(z/4,-1),F.softmax(zt/4,-1),reduction='batchmean')
    mmd=p._mmd_rbf(proj(h),ht,sigmas=(.5,1.,2.,4.),normalize=True,labels=None)
    torch.testing.assert_close(p.objective(z,h,zt,ht,proj,y,ce_weight=1,kd_weight=.5,mmd_weight=.5),F.cross_entropy(z,y)+.5*kd+.5*mmd)


def test_projector_rng_isolation_and_same_init_dropout_stream():
    torch.manual_seed(92)
    state=torch.get_rng_state().clone()
    a=p.isolated_projector(5,17600,41,'cpu')
    assert torch.equal(state,torch.get_rng_state())
    b=p.isolated_projector(5,17600,41,'cpu')
    torch.testing.assert_close(a.weight,b.weight,rtol=0,atol=0)
    x=torch.ones(10,5)
    torch.set_rng_state(state); native=F.dropout(x,.5,True)
    torch.set_rng_state(state); p.isolated_projector(5,7,42,'cpu'); extra=F.dropout(x,.5,True)
    torch.testing.assert_close(native,extra,rtol=0,atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA optional')
def test_projector_preserves_current_cuda_rng():
    device=torch.device('cuda:0')
    before=torch.cuda.get_rng_state(device).clone()
    p.isolated_projector(5,7,12,device)
    assert torch.equal(before,torch.cuda.get_rng_state(device))


@pytest.mark.parametrize('operator',p.FUSIONS)
def test_fusion_exact_math_offset_invariance(operator):
    a=torch.tensor([[1.,3.,-2.],[-1.,0.,2.]])
    b=torch.tensor([[4.,0.,-1.],[2.,-1.,1.]])
    ca,cb=p.centered(a),p.centered(b)
    ac,bc=a*.3,b*4
    pa,pb=F.softmax(ca,-1),F.softmax(cb,-1)
    if operator=='raw_sum': expected=.5*(ca+cb)
    elif operator=='cal_rms_sum': expected=.5*(ca+cb*p.rms(p.centered(ac))/p.rms(p.centered(bc)))
    elif operator=='unit_norm_sum': expected=.5*(F.normalize(ca,dim=-1)+F.normalize(cb,dim=-1))
    elif operator=='prob_avg': expected=.5*(pa+pb)
    else:
        wa=1+(pa*pa.log()).sum(-1,keepdim=True)/math.log(3)
        wb=1+(pb*pb.log()).sum(-1,keepdim=True)/math.log(3)
        expected=(wa*pa+wb*pb)/(wa+wb)
    actual=p.fusion_scores(a,b,ac,bc,operator)
    torch.testing.assert_close(actual,expected)
    shifted=p.fusion_scores(a+10,b-4,ac+20,bc-7,operator)
    torch.testing.assert_close(actual,shifted)


@pytest.mark.parametrize('operator',p.FUSIONS)
def test_adfcnn_logsoftmax_equivalent_and_uniform_fallback(operator):
    z=torch.tensor([[1.,3.,-2.],[-1.,0.,2.]])
    other=z.flip(-1)
    torch.testing.assert_close(p.fusion_scores(z,other,z,other,operator),
                               p.fusion_scores(F.log_softmax(z,-1),other,F.log_softmax(z,-1),other,operator))
    zero=torch.zeros(4,2)
    out=p.fusion_scores(zero,zero,zero,zero,operator)
    assert torch.isfinite(out).all()
    if operator in ('prob_avg','ent_prob'):
        torch.testing.assert_close(out,torch.full_like(zero,.5))


def test_calibration_rms_has_no_test_fitting():
    a,b=torch.tensor([[1.,-1.]]),torch.tensor([[2.,-2.]])
    out=p.fusion_scores(a*9,b*9,a,b,'cal_rms_sum')
    torch.testing.assert_close(out,a*9)
    out2=p.fusion_scores(a,b*9,a,b,'cal_rms_sum')
    torch.testing.assert_close(out2,.5*a+.5*b*9*.5)


def test_aggregation_seed_subject_pairing_and_incomplete_rejection():
    rows=[dict(subject=s,seed=z,accuracy=float(s+z-666)) for s in range(9) for z in p.SEEDS]
    agg=p.aggregate(rows)
    assert agg['accuracy']==5.
    assert agg['by_seed']=={'666':4.,'667':5.,'668':6.}
    assert agg['by_subject']==list(range(1,10))
    with pytest.raises(ValueError): p.aggregate(rows[:-1])
    with pytest.raises(ValueError): p.aggregate(rows[:-1]+[rows[0]])
    ci=p.paired_ci(list(range(-4,5)))
    assert ci['df']==8 and (ci['win'],ci['tie'],ci['loss'])==(4,1,4)
    assert ci['mean']==0 and ci['ci95'][0]<0<ci['ci95'][1]
    with pytest.raises(ValueError): p.paired_ci([1.]*27)


def test_mechanism_rescue_corruption():
    a=torch.tensor([[3.,0.],[3.,0.],[0.,3.],[0.,3.]])
    b=torch.tensor([[0.,3.],[0.,3.],[3.,0.],[0.,3.]])
    d=p.diagnostics(a,b,b,np.array([0,1,0,1]))
    assert d['teacher_agreement_percent']==100
    assert d['disagreement_with_ce_percent']==75
    assert (d['rescue_count'],d['corruption_count'])==(2,1)


def test_all_causal_controls_and_scope():
    assert len(p.all_units())==108 and len(p.all_units(True))==4
    assert len(p.ARMS)==7
    assert p.ARMS['S_ce2']['independent'] and not p.ARMS['S_joint_final']['independent']
    for key in p.ARMS:
        if key.startswith('S_mimic'):
            assert p.ARMS[key]['ce']==0 and p.ARMS[key]['independent']


def test_independent_ce_and_mimic_seed_builds_match_without_mutating_reference():
    reference={'identity':{'initial_hashes':{'eegnet':'retained'}}}
    untouched=copy.deepcopy(reference)
    with patch.object(p,'build_ce_replay',return_value='built') as build:
        for arm in ('S_ce2','S_mimic_kd_final','S_mimic_kdmmd_final','S_mimic_kd_online','S_mimic_kdmmd_online'):
            assert p.build_student_initial('eegnet','BNCI2014001',{},2,666,'cpu',reference,{},p.ARMS[arm]['independent'])=='built'
            assert build.call_args.args[4]==100669
            assert 'initial_hashes' not in build.call_args.args[6]['identity']
        p.build_student_initial('eegnet','BNCI2014001',{},2,666,'cpu',reference,{},False)
        assert build.call_args.args[4]==666
    assert reference==untouched


def test_dispatch_guards_and_registration_wait():
    g=lambda i,u,m,pids:dict(index=i,util=u,free=m,pids=set(pids))
    snap=[g(0,0,10000,[]),g(1,100,10000,[1,2,3]),g(2,100,10000,[4,5]),g(3,0,8000,[])]
    assert p.eligible_gpus(snap,{},[])==[0,2]
    assert p.eligible_gpus(snap,{6:0},[])==[2]  # pending CUDA registration
    assert p.eligible_gpus(snap,{},[(None,0,None,None)])==[2]
    assert p.eligible_gpus([g(0,0,20000,list(range(10)))],{i:0 for i in range(10)},[])==[]
    assert p.eligible_gpus([g(0,0,20000,list(range(10)))],{},[])==[0]
    with pytest.raises(ValueError): p.run_queue(5,10)
    with pytest.raises(ValueError): p.run_queue(4,9)


def test_completed_identity_failure_never_silently_retrains(tmp_path,monkeypatch):
    path=tmp_path/'unit.json'; path.write_text('{"manifest_sha256":"wrong"}')
    monkeypatch.setattr(p,'unit_path',lambda *a:path)
    with pytest.raises(ValueError,match='identity'):
        p.validated_unit(('cbramod','BNCI2014001',0,666),{})


def test_storage_routes():
    # Other installations can resolve the historical /data1 root through the
    # storage migration layer; the active host's actual path is audited at run time.
    assert p.EXT_ROOT==p.require_external_output(p.RESULTS_ROOT/'diagnostics'/p.NAME)
    assert p.f.ROOT not in p.EXT_ROOT.parents
    assert p.REPORT_DIR==p.REPORTS_ROOT/'decoupled_kd_mmd_dual_v1'
    assert not p.REPORTS_ROOT.is_symlink()


def test_historical_folded_reader_uses_folded_predictions_and_legacy_metric(tmp_path,monkeypatch):
    import json
    from experiments.bidir import wcc_fixed_kdw050_all45_protocol as w
    monkeypatch.setattr(p,'REPORTS_ROOT',tmp_path)
    monkeypatch.setattr(w,'folder',lambda spec:tmp_path/'missing_wcc')
    rows,records=[],{}
    native={'batch_size':16}
    for s in range(9):
        for z in p.SEEDS:
            folder=tmp_path/f's{s}_{z}'; folder.mkdir()
            path=folder/'evaluation.json'
            identity=dict(source_manifest_sha256='source',train_uid_sha256='cal',test_uid_sha256='test',parameters={'ifnet':native})
            path.write_text(json.dumps(dict(identity=identity,models={'ifnet':dict(accuracy=50.,folded_acc=100.)})))
            np.savez(folder/'predictions.npz',uids=np.array(['a','b']),y=np.array([0,1]),ifnet=np.array([0,0]),ifnet_folded=np.array([0,1]))
            rec=p.p45.source_record(path)
            rows.append(dict(subject=s,seed=z,source=rec))
            records[f'BNCI2014001:ifnet:{s}:{z}']=dict(path=str(path),identity=identity,parameters=native)
    report=tmp_path/'all45_nocam_vs_kd_100_v1'; report.mkdir()
    (report/'summary.json').write_text(json.dumps(dict(cells=[dict(pair='cbramod_ifnet',dataset='BNCI2014001',rows=dict(direct_fc_kd_gated=rows,aux_fc_kd_folded=rows))])))
    result=p.historical_cell('cbramod','ifnet','BNCI2014001',{'records':records})
    assert result['Direct fc KD']['stats']['accuracy']==50.
    assert result['Aux-FC Folded']['stats']['accuracy']==100.
    assert not result['WCC Fixed (K×T)']['available']
