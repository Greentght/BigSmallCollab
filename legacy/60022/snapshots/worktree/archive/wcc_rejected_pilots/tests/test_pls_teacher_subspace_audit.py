"""PLS algebra, null semantics and bitwise calibration-only fitting contracts."""
from diagnostics import pls_teacher_subspace_audit as audit
import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression


def calibration(seed=13, d=120):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(43,d))*np.geomspace(3,.03,d) + rng.normal(size=(1,d))*2
    y = np.arange(43)%2
    return rng,x,y


@pytest.mark.parametrize('d',[65,257,1024])
def test_exact_full_dimensional_vs_full_rank_svd_nipals(d):
    rng,x,y = calibration(d=d)
    space = audit.teacher.fit_calibration_svd(x)
    normalized = space.normalizer.transform(x)
    z = normalized@space.V
    full = audit.fit_nipals_pls1(normalized,2*y-1)
    reduced = audit.fit_nipals_pls1(z,2*y-1)
    full_rotation = space.V@reduced.rotations
    assert space.rank==42
    for a,b in ((full.scores,reduced.scores),(full.rotations,full_rotation),
                (normalized@full.rotations,normalized@full_rotation),
                (full.q,reduced.q)):
        assert np.max(np.abs(a-b))<1e-11
    test = rng.normal(size=(101,d))
    for k in audit.RANKS:
        direct = full.regression(space.normalizer.transform(test),k)
        compressed = reduced.regression(space.project(test,space.rank),k)
        assert np.max(np.abs(direct-compressed))<1e-11
    # Deflated scores are orthogonal, and regression coefficients equal LS on T.
    gram = full.scores.T@full.scores
    assert np.max(np.abs(gram-np.diag(np.diag(gram))))<1e-12
    expected = np.linalg.lstsq(full.scores,2*y-1-(2*y-1).mean(),rcond=None)[0]
    np.testing.assert_allclose(full.q,expected,atol=1e-12,rtol=0)


@pytest.mark.parametrize('k',[1,2,4,8])
def test_nipals_regression_matches_independent_sklearn(k):
    _,x,y = calibration()
    normalizer = audit.teacher.fit_normalizer(x)
    x = normalizer.transform(x)
    fitted = audit.fit_nipals_pls1(x,2*y-1,k)
    reference = PLSRegression(n_components=k,scale=False).fit(x,2*y-1)
    assert np.max(np.abs(fitted.regression(x,k)-reference.predict(x).ravel()))<1e-11


@pytest.mark.parametrize('k',[1,2,4,8])
def test_pls_basis_orthonormality_and_response_sign_rotation_invariance(k):
    rng,x,y = calibration()
    fit = audit.fit_teacher_calibration(x,y,81234)
    u = audit.orthonormal_scores(fit.pls.scores[:,:k])
    assert np.max(np.abs(u.T@u-np.eye(k)))<1e-12
    assert np.max(np.abs(u.mean(axis=0)))<1e-12
    space = audit.teacher.fit_calibration_svd(rng.normal(size=(43,70)))
    # Independent centered full sample-space basis.
    student = np.linalg.qr(np.column_stack((np.ones(43),rng.normal(size=(43,42)))))[0][:,1:]
    response = audit.pca.response_scores(student,u)
    q = np.linalg.qr(rng.normal(size=(k,k)))[0]
    np.testing.assert_allclose(response,audit.pca.response_scores(student,u@q),atol=1e-12,rtol=0)
    np.testing.assert_array_equal(response,audit.pca.response_scores(student*rng.choice([-1,1],42),u))
    rotated = audit.orthonormal_scores(fit.pls.scores[:,:k]@q)
    np.testing.assert_allclose(response,audit.pca.response_scores(student,rotated),atol=1e-12,rtol=0)
    assert abs(response.sum()-k)<1e-12


def test_within_class_permutations_preserve_labels_and_means_and_are_nonidentity():
    _,x,y = calibration()
    perms = audit.within_class_permutations(y,7654321)
    np.testing.assert_array_equal(perms,audit.within_class_permutations(y,7654321))
    assert perms.shape==(5,43) and len({tuple(p) for p in perms})==5
    for perm in perms:
        np.testing.assert_array_equal(y[perm],y)
        np.testing.assert_array_equal(np.sort(perm),np.arange(43))
        assert not np.array_equal(perm,np.arange(43))
        for cls in (0,1):
            assert not np.array_equal(perm[y==cls],np.flatnonzero(y==cls))
            np.testing.assert_allclose(x[perm][y==cls].mean(0),x[y==cls].mean(0),atol=1e-14,rtol=0)
    # Actual refit before selection; row equivariance is a useful independent check.
    fit = audit.fit_teacher_calibration(x,y,7654321)
    z = fit.space.project(x,fit.space.rank)
    for p,shuf in zip(perms,fit.within):
        expected = audit.fit_nipals_pls1(z[p],2*y-1)
        assert shuf.fingerprint()==expected.fingerprint()
        np.testing.assert_allclose(shuf.scores,fit.pls.scores[p],atol=1e-11,rtol=0)


def test_zero_test_leakage_pls_selection_ridge_and_residual_mapping_bitwise():
    rng,tcal,y = calibration()
    scal = rng.normal(size=(43,65))
    ttest,stest = rng.normal(size=(101,120)),rng.normal(size=(101,65))
    fit = audit.fit_teacher_calibration(tcal,y,991)
    selection = audit.fit_selection(scal,y,fit.pls.scores,tuple(p.scores for p in fit.within),4,992)
    mapping = audit.fit_alignment(scal,fit.pls.scores)
    before = fit.fingerprint(),selection.fingerprint(),mapping.fingerprint()
    p1,tt1 = fit.predict(ttest)
    p2,tt2 = fit.predict(ttest*-1e6+1e8)
    selection.core.predict(stest)
    selection.core.predict(stest*1e6+1e8)
    ytest = np.arange(101)%2
    snapshot = dict(test=stest,native_prediction=ytest)
    audit.residual_metrics(mapping,snapshot,tt1,fit.pls.q,ytest,ytest)
    audit.residual_metrics(mapping,dict(snapshot,test=stest*1e6+1e8),tt2,fit.pls.q,ytest,ytest)
    assert (fit.fingerprint(),selection.fingerprint(),mapping.fingerprint())==before
    fresh = audit.fit_teacher_calibration(tcal,y,991)
    new_selection = audit.fit_selection(scal,y,fresh.pls.scores,tuple(p.scores for p in fresh.within),4,992)
    new_mapping = audit.fit_alignment(scal,fresh.pls.scores)
    assert (fresh.fingerprint(),new_selection.fingerprint(),new_mapping.fingerprint())==before
    assert any(not np.array_equal(p1[k],p2[k]) for k in p1)
    np.testing.assert_array_equal(selection.core.r2,new_selection.core.r2)
    np.testing.assert_array_equal(mapping.map1.weights,new_mapping.map1.weights)
    np.testing.assert_array_equal(mapping.residual_cal,new_mapping.residual_cal)


def test_selection_includes_label_only_and_first_within_permutation_controls():
    rng,x,y = calibration()
    teacher = audit.fit_teacher_calibration(x,y,991)
    fit = audit.fit_selection(rng.normal(size=(43,60)),y,teacher.pls.scores,
                             tuple(p.scores for p in teacher.within),8,992)
    core = fit.core
    assert len(core.arms)==22 and len(core.filters)==8
    label = audit.pca.squared_label_correlations(core.u_s,y)
    np.testing.assert_array_equal(fit.label_r2,label)
    for label_name,order in dict(LabelR2=np.argsort(-label,kind='stable'),
                                WithinClassShufPLS=np.argsort(-fit.within_r2[0],kind='stable'),
                                FullShufPLS=np.argsort(-core.null_r2[0],kind='stable')).items():
        np.testing.assert_array_equal(core.arms['Top16_'+label_name+'_Raw'].indices,order[:16])
    assert abs(core.arms['Soft_R2_PLS_Raw'].weights.mean()-1)<1e-14
    expected = audit.pca.response_scores(core.u_s,audit.orthonormal_scores(teacher.within[0].scores[:,:8]))
    np.testing.assert_array_equal(fit.within_r2[0],expected)


def test_alignment_matches_independent_ridge_and_residual_is_subtraction_only():
    rng,x,y = calibration(d=70)
    t = rng.normal(size=(43,8))
    fitted = audit.fit_alignment(x,t)
    normalized = fitted.normalizer.transform(x)
    design = np.column_stack((normalized,np.ones(43)))
    penalty = np.diag([1.]*70+[0.])
    expected = np.linalg.solve(design.T@design+penalty,design.T@t[:,:4])
    np.testing.assert_allclose(fitted.map4.weights,expected[:-1],atol=1e-12,rtol=0)
    test = rng.normal(size=(101,70))
    ttest = rng.normal(size=(101,8))
    pred = fitted.predict(test)[0][:,0]
    yt = np.arange(101)%2
    metrics,kept = audit.residual_metrics(fitted,dict(test=test,native_prediction=yt),ttest,
                                         np.ones(8),yt,yt)
    np.testing.assert_array_equal(kept['residual_test'],ttest[:,0]-pred)
    assert sum(metrics[c+'_count'] for c in ('Both_Right','Teacher_Only','Student_Only','Both_Wrong'))==101
    assert metrics['Native_CE_Head_accuracy']==100


def test_paired_intervals_use_nine_subjects_and_incomplete_results_rejected():
    values = np.repeat(np.arange(9),3)+np.tile([-1,0,1],9)
    desc = audit.compact_describe(values)
    assert desc['mean']==4
    assert desc['ci95_high']-4==pytest.approx(2.306004*np.std(np.arange(9),ddof=1)/3)
    rows = [dict(method='a',subject=s,seed=z,accuracy=float(s)) for s in audit.SUBJECTS for z in audit.SEEDS]
    assert audit.aggregate_rows(rows,('method',),('accuracy',))[0]['mean']==4
    with pytest.raises(RuntimeError,match='incomplete'):
        audit.aggregate_rows(rows[:-1],('method',),('accuracy',))
    with pytest.raises(RuntimeError,match='duplicate'):
        audit.aggregate_rows(rows[:-1]+[rows[0]],('method',),('accuracy',))
