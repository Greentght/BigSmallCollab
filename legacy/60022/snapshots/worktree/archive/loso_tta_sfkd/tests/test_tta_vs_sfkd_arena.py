"""Scientific invariants and fit/eval boundary tests, with real student models."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import copy
import inspect
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pytest
import torch
from torch import nn
from scipy.special import softmax
from collab.sfkd_deft import fit_inductive_ea, apply_inductive_ea, chronological_split
from collab.sfkd_deft_ablation import FrozenResidualHead
from collab.tta_arena import (fit_prior_align_shift,fit_logit_zscore,apply_logit_zscore,
    make_imbalanced_adapt_splits,extract_penultimate_and_head,classifier_module,
    update_adabn,run_tent,run_shot_im,adapt_student_kd_warm,batchnorm_layers,native_logits)
from experiments.loso.tta_arena_report import paired_contrast,aggregate_subjects,holm
from experiments.loso.run_tta_vs_sfkd_arena import predict,regimes,output,OUT
from models import get_adapter

torch.set_num_threads(1)
if torch.get_num_interop_threads()!=1:
    torch.set_num_interop_threads(1)


def equal_state(first,second):
    assert set(first)==set(second)
    for k in first:
        torch.testing.assert_close(first[k],second[k],rtol=0,atol=0)


@pytest.mark.parametrize('classes',[2,3,5])
@pytest.mark.parametrize('scale',[.01,1.,40.])
def test_exact_uniform_marginal(classes,scale):
    z=np.random.default_rng(classes).normal(size=(73,classes))*scale+np.arange(classes)*17
    delta=fit_prior_align_shift(z)
    np.testing.assert_allclose(delta.sum(),0,atol=1e-8)
    assert np.max(np.abs(softmax(z-delta,axis=1).mean(0)-1/classes))<1e-5
    np.testing.assert_allclose(fit_prior_align_shift(z+np.arange(73)[:,None]),delta,atol=1e-7)


def test_invalid_calibration_inputs():
    for bad in (np.empty((0,2)),np.array([[np.nan,1]]),np.ones(10),np.ones((3,1))):
        with pytest.raises(ValueError):
            fit_prior_align_shift(bad)
    fit=fit_logit_zscore(np.ones((3,2)))
    np.testing.assert_array_equal(apply_logit_zscore(np.ones((7,2)),fit),np.zeros((7,2)))


@pytest.mark.parametrize('name,expected_bn',[('ifnet',3),('eegnet',3),('adfcnn',5)])
def test_real_student_penultimate_and_bn(name,expected_bn):
    torch.manual_seed(6)
    model=get_adapter(name,in_channels=3,samples=1000,use_filter_bank=name=='ifnet').build(2)
    x=torch.randn(9,6 if name=='ifnet' else 3,1000)
    before=copy.deepcopy(model.state_dict())
    h,head=extract_penultimate_and_head(model,x,batch_size=4)
    equal_state(model.state_dict(),before)
    z=predict(model,x,batch_size=4)
    affine=head(h).numpy()
    if name=='adfcnn':
        np.testing.assert_allclose(torch.log_softmax(torch.from_numpy(affine),1).numpy(),z,atol=2e-6)
    else:
        np.testing.assert_allclose(affine,z,atol=2e-6)
    src=h[:3]; adapt=h[3:6]; evaluation=h[6:]
    torch.testing.assert_close(head(evaluation-adapt.mean(0)+src.mean(0)),
        head(evaluation)-head(adapt).mean(0)+head(src).mean(0),rtol=2e-5,atol=2e-6)
    assert len(batchnorm_layers(model))==expected_bn
    assert update_adabn(model,x)==expected_bn
    assert not model.training
    for _,bn in batchnorm_layers(model):
        assert int(bn.num_batches_tracked)==1
        assert torch.isfinite(bn.running_var).all()


def test_frozen_residual_feature_logit_algebra_and_token_non_equivalence():
    torch.manual_seed(10)
    model=FrozenResidualHead(3,8,hidden=4)
    source,adapt,evaluation=(torch.randn(n,3,4,8) for n in (20,12,9))
    hs,head=extract_penultimate_and_head(model,source)
    ha,_=extract_penultimate_and_head(model,adapt)
    he,_=extract_penultimate_and_head(model,evaluation)
    torch.testing.assert_close(head(he-ha.mean(0)+hs.mean(0)),
        head(he)-head(ha).mean(0)+head(hs).mean(0),rtol=2e-5,atol=1e-6)
    shifted=predict(model,evaluation-adapt.mean(0)+source.mean(0))
    assert not np.allclose(shifted,head(he-ha.mean(0)+hs.mean(0)).numpy(),atol=1e-5)


def test_adabn_matches_full_batch_statistics_and_changes_no_affine():
    class Toy(nn.Module):
        def __init__(self):
            super().__init__(); self.bn=nn.BatchNorm1d(4); self.fc=nn.Linear(4,2)
        def forward(self,x): return self.fc(self.bn(x))
    model=Toy()
    x=torch.randn(71,4)*3+8
    params=copy.deepcopy(dict(model.named_parameters()))
    update_adabn(model,x)
    torch.testing.assert_close(model.bn.running_mean,x.mean(0))
    torch.testing.assert_close(model.bn.running_var,x.var(0,unbiased=True))
    for name,p in model.named_parameters():
        torch.testing.assert_close(p,params[name],rtol=0,atol=0)


@pytest.mark.parametrize('seed',[666,667,668])
def test_stress_sets_exact_deterministic_symmetric_and_eval_untouched(seed):
    uid=np.array([f'x|run-0|event-{i}|' for i in range(144)])
    source=SimpleNamespace(subjects=np.zeros(144,dtype=int),trial_uid=uid,
        y=np.arange(144)%2,source_manifest_sha256='abc')
    a,e=chronological_split(uid)
    before=e.copy()
    stress=make_imbalanced_adapt_splits(a,source.y[a],seed=seed,key='same')
    second=make_imbalanced_adapt_splits(a,source.y[a],seed=seed,key='same')
    for polarity,expected in [('class0_heavy',[36,12]),('class1_heavy',[12,36])]:
        subset=stress[polarity]
        np.testing.assert_array_equal(np.bincount(source.y[subset['indices']]),expected)
        np.testing.assert_array_equal(subset['indices'],second[polarity]['indices'])
        assert len(np.unique(subset['indices']))==48
        assert np.all(np.diff(subset['indices'])>0)
        assert not set(subset['indices']) & set(e)
    for _,_,_,evaluation,_ in regimes(source,0,seed):
        np.testing.assert_array_equal(evaluation,before)
    np.testing.assert_array_equal(e,before)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__(); self.feature=nn.Linear(5,5); self.bn=nn.BatchNorm1d(5); self.fc=nn.Linear(5,2)
    def forward(self,x): return self.fc(torch.tanh(self.bn(self.feature(x))))


@pytest.mark.parametrize('fitter',[run_tent,run_shot_im])
def test_unsupervised_freezing_and_eval_invariance(fitter):
    torch.manual_seed(4)
    original=Tiny()
    state=copy.deepcopy(original.state_dict())
    adapt=torch.randn(24,5); ev=torch.randn(8,5)
    first,history=fitter(original,adapt,steps=2)
    fitted=copy.deepcopy(first.state_dict())
    predict(first,ev)
    predict(first,ev*100+100)
    equal_state(first.state_dict(),fitted)
    second,_=fitter(original,adapt,steps=2)
    equal_state(first.state_dict(),second.state_dict())
    equal_state(original.state_dict(),state)
    torch.testing.assert_close(first.fc.weight,original.fc.weight,rtol=0,atol=0)
    if fitter is run_tent:
        torch.testing.assert_close(first.feature.weight,original.feature.weight,rtol=0,atol=0)
    assert np.isfinite(history['history']).all()


@pytest.mark.parametrize('mode',['forward','reverse'])
def test_kd_original_immutable_no_eval_leak_and_teacher_detached(mode):
    torch.manual_seed(8)
    original=Tiny()
    before=copy.deepcopy(original.state_dict())
    xa=torch.randn(24,5); targets=torch.randn(24,2,requires_grad=True)
    a,h=adapt_student_kd_warm(original,xa,targets,seed=666,epochs=2,batch_size=8,kl_mode=mode)
    state=copy.deepcopy(a.state_dict())
    predict(a,torch.randn(8,5))
    predict(a,torch.randn(8,5)*100)
    b,_=adapt_student_kd_warm(original,xa,targets,seed=666,epochs=2,batch_size=8,kl_mode=mode)
    equal_state(a.state_dict(),state)
    equal_state(a.state_dict(),b.state_dict())
    equal_state(original.state_dict(),before)
    assert targets.grad is None
    assert np.isfinite(h['history']).all()


def test_calibration_and_ea_end_to_end_eval_perturbation():
    rng=np.random.default_rng(9)
    adapt=rng.normal(size=(20,3,100))
    evaluations=[rng.normal(size=(10,3,100)),rng.normal(size=(10,3,100))*100]
    fitted=[]
    for ev in evaluations:
        ea=fit_inductive_ea(adapt)
        aa=apply_inductive_ea(adapt,ea)
        _=apply_inductive_ea(ev,ea)
        za=aa.mean(2)[:,:2]
        zfit=fit_logit_zscore(za)
        shift=fit_prior_align_shift(za)
        _=apply_logit_zscore(ev.mean(2)[:,:2],zfit)
        fitted.append((ea,zfit,shift))
    np.testing.assert_array_equal(fitted[0][0],fitted[1][0])
    np.testing.assert_array_equal(fitted[0][1]['mean'],fitted[1][1]['mean'])
    np.testing.assert_array_equal(fitted[0][1]['std'],fitted[1][1]['std'])
    np.testing.assert_array_equal(fitted[0][2],fitted[1][2])
    assert not np.allclose(fit_inductive_ea(adapt[:5]),fitted[0][0])


def test_fit_signatures_exclude_eval_and_labels():
    for fn in (fit_prior_align_shift,fit_logit_zscore,update_adabn,run_tent,run_shot_im,
               adapt_student_kd_warm,fit_inductive_ea):
        names=list(inspect.signature(fn).parameters)
        assert all('eval' not in name and 'label' not in name and name!='y' for name in names)


def test_subject_aggregation_polarity_before_seed_and_incomplete_blank():
    rows=[]
    for u in range(9):
        for s in (666,667,668):
            for p,delta in [('class0_heavy',0),('class1_heavy',10)]:
                row=dict(subject=u,seed=s,polarity=p)
                row.update({m:float(u+delta) for m in ('accuracy','balanced_accuracy','class0_recall',
                    'class1_recall','predicted_class0_rate','predicted_class1_rate')})
                rows.append(row)
    result=aggregate_subjects(rows,'imbalanced_75_25')['accuracy']
    assert result=={u:float(u+5) for u in range(9)}
    partial=aggregate_subjects(rows[1:],'imbalanced_75_25')['accuracy']
    assert 0 not in partial and len(partial)==8
    with pytest.raises(ValueError):
        aggregate_subjects(rows+[rows[0]],'imbalanced_75_25')
    contrast=paired_contrast(result,{u:float(u) for u in range(9)})
    assert contrast['mean_difference_pp']==5
    assert contrast['ci95_low']==5
    assert contrast['paired_t_p']==0
    assert contrast['wins']==9
    assert paired_contrast({}, {})['mean_difference_pp'] is None
    assert holm({'a':.01,'b':.04,'c':None})=={'a':.02,'b':.04}


def test_storage_rejects_checkout_artifacts_and_unrelated_external_tree():
    with pytest.raises(ValueError):
        output(Path(__file__).resolve().parents[1]/'wrong.npz')
    with pytest.raises(ValueError):
        output(OUT.parent/'other_experiment'/'wrong.json')


def test_shot_freezes_ifnet_effective_readout_despite_native_max_norm():
    torch.manual_seed(7)
    model=get_adapter('ifnet',in_channels=3,samples=1000,use_filter_bank=True).build(2)
    with torch.no_grad():
        model.fc.weight.mul_(100)
    before=copy.deepcopy(model.state_dict())
    expected=torch.renorm(model.fc.weight.detach(),p=2,dim=0,maxnorm=model.fc.max_norm)
    trained,info=run_shot_im(model,torch.randn(9,6,1000),steps=2)
    torch.testing.assert_close(trained.fc.weight,expected,rtol=0,atol=0)
    assert 'fc' in info['frozen_native_constraints_projected_once']
    equal_state(model.state_dict(),before)


def test_feature_extraction_preserves_rng():
    model=Tiny()
    x=torch.randn(9,5)
    rng=torch.get_rng_state().clone()
    extract_penultimate_and_head(model,x)
    torch.testing.assert_close(torch.get_rng_state(),rng,rtol=0,atol=0)
