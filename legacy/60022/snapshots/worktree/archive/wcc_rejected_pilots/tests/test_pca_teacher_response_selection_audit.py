"""Projector algebra, strict calibration-only fitting and CE-safe snapshots."""
from diagnostics import pca_teacher_response_selection_audit as audit
import numpy as np
import pytest
import torch
from torch import nn


def basis(rng, n, rank):
    x = rng.normal(size=(n, rank))
    return np.linalg.qr(x - x.mean(axis=0))[0]


@pytest.mark.parametrize('rs,rt', [(42,4), (42,16), (12,8)])
def test_response_sign_rotation_invariance_and_projector_identity(rs, rt):
    rng = np.random.default_rng(123)
    us, ut = basis(rng,43,rs), basis(rng,43,rt)
    q = np.linalg.qr(rng.normal(size=(rt,rt)))[0]
    r2 = audit.response_scores(us,ut)
    np.testing.assert_allclose(r2, audit.response_scores(us,ut@q), atol=1e-12, rtol=0)
    signs = rng.choice([-1,1],size=rs)
    np.testing.assert_array_equal(r2, audit.response_scores(us*signs,ut))
    assert abs(r2.sum() - np.linalg.norm(us.T@ut,'fro')**2) < 1e-12
    assert r2.sum() <= min(rs,rt)+1e-12
    assert np.all((0<=r2)&(r2<=1))
    if rs==42:
        assert abs(r2.sum()-rt)<1e-12
        assert abs(r2.mean()-rt/42)<1e-12


def test_null_is_five_deterministic_nonidentity_calibration_row_permutations():
    rng=np.random.default_rng(90)
    us,ut=basis(rng,43,42),basis(rng,43,16)
    r2,perms=audit.null_responses(us,ut,777666)
    again,p2=audit.null_responses(us,ut,777666)
    np.testing.assert_array_equal(r2,again)
    np.testing.assert_array_equal(perms,p2)
    assert r2.shape==(5,42) and perms.shape==(5,43)
    for i,perm in enumerate(perms):
        assert not np.array_equal(perm,np.arange(43))
        np.testing.assert_array_equal(np.sort(perm),np.arange(43))
        np.testing.assert_array_equal(r2[i],audit.response_scores(us,ut[perm]))
    np.testing.assert_allclose(r2.mean(1),16/42,atol=1e-14)


def test_test_perturbation_cannot_change_any_fitted_quantity_bitwise():
    rng=np.random.default_rng(9)
    cal=rng.normal(size=(43,65))
    labels=np.arange(43)%2
    ut=basis(rng,43,42)
    fit=audit.fit_selection(cal,labels,ut,8,777001)
    before=fit.fingerprint()
    first_test=rng.normal(size=(101,65))
    first=fit.predict(first_test)
    second=fit.predict(first_test*-1e6+1e9)
    for weights in fit.filters.values():
        audit.subspace_filter(fit.space,first_test,weights)
        audit.subspace_filter(fit.space,first_test*1e6,weights)
    assert any(not np.array_equal(first[k],second[k]) for k in first)
    assert fit.fingerprint()==before
    fresh=audit.fit_selection(cal,labels,ut,8,777001)
    assert fresh.fingerprint()==before
    np.testing.assert_array_equal(fit.r2,fresh.r2)
    np.testing.assert_array_equal(fit.space.V,fresh.space.V)
    for name,arm in fit.arms.items():
        other=fresh.arms[name]
        for a,b in ((arm.indices,other.indices),(arm.weights,other.weights),
                    (arm.ridge.weights,other.ridge.weights),(arm.ridge.intercept,other.ridge.intercept)):
            np.testing.assert_array_equal(a,b)


@pytest.mark.parametrize('d',[17,70])
def test_native_filter_full_is_identity_in_calibration_span(d):
    rng=np.random.default_rng(7)
    cal=rng.normal(size=(43,d))+3
    space=audit.teacher.fit_calibration_svd(cal)
    x_test=space.normalizer.mu_cal+rng.normal(size=(101,space.rank))@space.V.T*space.normalizer.rms_cal
    filtered=audit.subspace_filter(space,x_test,np.ones(space.rank))
    np.testing.assert_allclose(filtered,x_test,atol=1e-12,rtol=1e-12)
    weight,bias=rng.normal(size=(2,d)),rng.normal(size=2)
    np.testing.assert_allclose(filtered@weight.T+bias,x_test@weight.T+bias,atol=1e-11,rtol=1e-12)
    outside=rng.normal(size=(101,d))
    expected=space.normalizer.mu_cal+(outside-space.normalizer.mu_cal)@space.V@space.V.T
    np.testing.assert_allclose(audit.subspace_filter(space,outside,np.ones(space.rank)),expected,atol=1e-12)
    np.testing.assert_array_equal(audit.subspace_filter(space,outside,np.zeros(space.rank)),
                                 np.broadcast_to(space.normalizer.mu_cal,outside.shape))


def test_selection_arms_and_whitening_are_calibration_definitions():
    rng=np.random.default_rng(51)
    cal=rng.normal(size=(43,55))*np.geomspace(5,.01,55)
    y=np.arange(43)%2
    fit=audit.fit_selection(cal,y,basis(rng,43,42),16,777111)
    assert len(fit.arms)==17
    high=np.argsort(-fit.r2,kind='stable')[:16]
    np.testing.assert_array_equal(fit.arms['Top16_HighR2_Raw'].indices,high)
    np.testing.assert_array_equal(fit.arms['Top16_ShufR2_Raw'].indices,
        np.argsort(-fit.null_r2[0],kind='stable')[:16])
    assert abs(fit.arms['Soft_R2_Raw'].weights.mean()-1)<1e-14
    assert abs(fit.arms['Soft_SoftmaxT01_Raw'].weights.mean()-1)<1e-14
    for name,arm in fit.arms.items():
        z=fit.space.project(cal,fit.space.rank,arm.whitened)
        expected=audit.teacher.fit_ridge(z[:,arm.indices]*arm.weights,y)
        np.testing.assert_array_equal(expected.weights,arm.ridge.weights)
        np.testing.assert_array_equal(expected.intercept,arm.ridge.intercept)


def test_snapshot_restores_eval_side_mutations_rng_and_mixed_modes_on_exception():
    class Mutating(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc=nn.Linear(4,2)
            self.dropout=nn.Dropout(.2)
        def forward(self,x):
            self.fc.weight.data.mul_(.5)
            torch.rand(3)
            np.random.rand(3)
            return self.fc(x)
    model=Mutating().train()
    model.dropout.eval()
    before=audit.fixed.state_hash(model)
    modes=[m.training for m in model.modules()]
    cpu=torch.get_rng_state().clone()
    numpy=np.random.get_state()
    with pytest.raises(RuntimeError,match='deliberate'):
        with audit.isolated_snapshot(model,torch.device('cpu')):
            assert all(not m.training for m in model.modules())
            model(torch.ones(3,4))
            raise RuntimeError('deliberate')
    assert audit.fixed.state_hash(model)==before
    assert [m.training for m in model.modules()]==modes
    assert torch.equal(cpu,torch.get_rng_state())
    assert np.array_equal(numpy[1],np.random.get_state()[1])


def test_label_correlation_is_squared_pearson_and_paired_ci_uses_nine_subjects():
    rng=np.random.default_rng(13)
    z=rng.normal(size=(101,42));y=np.arange(101)%2
    expected=np.array([np.corrcoef(z[:,i],y)[0,1]**2 for i in range(42)])
    np.testing.assert_allclose(audit.squared_label_correlations(z,y),expected,atol=1e-15)
    values=np.repeat(np.arange(9),3)+np.tile([-1,0,1],9)
    desc=audit.describe(values)
    assert desc['mean']==4 and desc['per_subject_seed_mean']==list(range(9))
    assert desc['ci95_high']-4==pytest.approx(2.306004*np.std(np.arange(9),ddof=1)/3)


def test_invalid_nonorthogonal_or_uncentered_basis_rejected():
    with pytest.raises(ValueError,match='orthonormal'):
        audit.response_scores(np.ones((43,4)),np.ones((43,4)))
