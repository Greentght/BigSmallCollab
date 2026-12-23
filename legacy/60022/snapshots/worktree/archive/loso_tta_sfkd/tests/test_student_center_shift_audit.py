"""Contracts for frozen-head centering and source-only Ridge selection."""
import unittest
from unittest.mock import patch

from diagnostics import student_center_shift_audit as audit

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


class StudentCenterShiftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        audit.stage.cpu_budget()

    def test_native_head_equivalence_all_students_and_montages(self):
        for name in audit.STUDENTS:
            for channels in (3,22):
                with self.subTest(name=name,channels=channels):
                    torch.manual_seed(666)
                    model = audit.get_adapter(name,device='cpu',in_channels=channels,
                        samples=1000,use_filter_bank=name=='ifnet').build(2)
                    x = torch.randn(5,channels*(2 if name=='ifnet' else 1),1000)
                    before = audit.stage.state_hash(model)
                    h,native,w,b,evidence = audit.extract(model,name,x,2)
                    affine = h @ w.T+b
                    if name == 'adfcnn':
                        expected = torch.as_tensor(affine).log_softmax(1).numpy()
                        self.assertGreater(np.max(np.abs(affine-native)),1e-3)
                    else:
                        expected = affine
                    np.testing.assert_allclose(expected,native,atol=1e-4,rtol=0)
                    np.testing.assert_array_equal(affine.argmax(1),native.argmax(1))
                    self.assertLess(evidence['affine_max_abs'],1e-4)
                    self.assertEqual(before,audit.stage.state_hash(model))

    def make_arrays(self,d=12):
        rng = np.random.default_rng(123)
        subjects = np.repeat(np.arange(9),12)
        offsets = rng.normal(size=(9,5))
        z = rng.normal(size=(len(subjects),d))+rng.normal(size=(9,d))[subjects]
        h = offsets[subjects]+rng.normal(size=(len(subjects),5))*.2
        w = rng.normal(size=5)
        return z,h,subjects,w

    def test_no_target_leakage_in_selection_scaling_or_final_fit(self):
        z,h,subjects,w = self.make_arrays()
        source = subjects != 8
        fits = []
        original = audit.RidgeSubjectProjector.spectrum
        def capture(zz,ss):
            fits.append((zz.copy(),ss.copy()))
            return original(zz,ss)
        with patch.object(audit.RidgeSubjectProjector,'spectrum',side_effect=capture):
            p = audit.RidgeSubjectProjector().fit(z[source],h[source],subjects[source],w,forbidden_subject=8)
        self.assertEqual(len(fits),9)
        for val,(zz,ss) in zip(range(8),fits[:8]):
            self.assertNotIn(val,ss)
            self.assertNotIn(8,ss)
            np.testing.assert_array_equal(zz,z[source & (subjects != val)])
        np.testing.assert_array_equal(fits[-1][0],z[source])
        self.assertEqual(p.fit_subjects_,list(range(8)))
        np.testing.assert_allclose(p.scaler_.mean_,z[source].mean(0))
        old = p.predict(z[~source]).copy()
        z[~source] = 1e10
        h[~source] = -1e10
        q = audit.RidgeSubjectProjector().fit(z[source],h[source],subjects[source],w,forbidden_subject=8)
        self.assertEqual(p.alpha_,q.alpha_)
        self.assertEqual(p.alpha_1d_,q.alpha_1d_)
        np.testing.assert_array_equal(p.coef_subject_,q.coef_subject_)
        with self.assertRaisesRegex(ValueError,'leakage'):
            q.fit(z,h,subjects,w,forbidden_subject=8)
        self.assertTrue(np.isfinite(old).all())

    def test_ridge_matches_explicit_trial_targets_and_independent_inner_cv(self):
        # Both exact primal (D<N) and exact dual (D>N) branches.
        for d in (12,110):
            z,h,subjects,w = self.make_arrays(d)
            source = subjects != 8
            z,h,subjects = z[source],h[source],subjects[source]
            p = audit.RidgeSubjectProjector().fit(z,h,subjects,w,forbidden_subject=8)
            centers,indicator = audit.subject_targets(h,subjects)
            scaler = StandardScaler().fit(z)
            xx = scaler.transform(z)
            expected = Ridge(alpha=p.alpha_,fit_intercept=False,solver='svd').fit(xx,indicator @ centers)
            np.testing.assert_allclose(p.predict(z),expected.predict(xx),atol=1e-8,rtol=1e-7)
            scalar = Ridge(alpha=p.alpha_1d_,fit_intercept=False,solver='svd').fit(xx,(indicator @ centers) @ w)
            np.testing.assert_allclose(p.predict_1d(z),scalar.predict(xx),atol=1e-8,rtol=1e-7)
            errors=[]
            for val in range(8):
                fit,valid=subjects!=val,subjects==val
                sc=StandardScaler().fit(z[fit])
                c,i=audit.subject_targets(h[fit],subjects[fit])
                true=h[valid].mean(0)-h[fit].mean(0)
                errors.append([np.mean((Ridge(alpha=alpha,fit_intercept=False,solver='svd')
                    .fit(sc.transform(z[fit]),i@c).predict(sc.transform(z[valid].mean(0)[None]))[0]-true)**2)
                    for alpha in audit.ALPHAS])
            np.testing.assert_allclose(p.cv_mse_,np.mean(errors,axis=0),atol=1e-8,rtol=1e-7)

    def test_feature_logit_and_scalar_offset_algebra(self):
        rng=np.random.default_rng(12)
        h=rng.normal(size=(20,17))
        weight=rng.normal(size=(2,17))
        bias=rng.normal(size=2)
        for offsets in (rng.normal(size=17),rng.normal(size=(20,17))):
            raw=h @ weight.T+bias
            shifted=audit.shift_logits(raw,offsets,weight)
            np.testing.assert_allclose(shifted,(h-offsets) @ weight.T+bias,atol=1e-12)
            scalar=audit.scalar_shift_logits(raw,offsets @ (weight[1]-weight[0]))
            np.testing.assert_allclose(shifted[:,1]-shifted[:,0],scalar[:,1]-scalar[:,0],atol=1e-12)
            np.testing.assert_array_equal(shifted.argmax(1),scalar.argmax(1))

    def test_exact_single_class_draws_seed_order_and_no_replacement(self):
        y=np.tile([0,1],50)
        draws=audit.subset_draws(y)
        again=audit.subset_draws(y)
        for key in draws:
            np.testing.assert_array_equal(draws[key],again[key])
            for subset in draws[key]:
                self.assertEqual(len(subset),len(np.unique(subset)))
        for c in (0,1):
            for j,seed in enumerate(range(666,671)):
                idx=draws['k8_imbalanced_single_class'][5*c+j]
                self.assertEqual(len(idx),8)
                self.assertTrue(np.all(y[idx]==c))
                np.testing.assert_array_equal(idx,np.random.default_rng(seed).choice(np.flatnonzero(y==c),8,replace=False))
        for k in (4,16):
            self.assertEqual(draws[f'k{k}'].shape,(5,k))
            for j,seed in enumerate(range(666,671)):
                np.testing.assert_array_equal(draws[f'k{k}'][j],np.random.default_rng(seed).choice(len(y),k,replace=False))

    def test_gpu_allowlist_and_degenerate_self_center(self):
        self.assertEqual(audit.ALLOWED_GPUS,(1,2,4))
        h=np.arange(24).reshape(4,6)
        source_mu=np.arange(6)
        centered=h-h+source_mu
        np.testing.assert_array_equal(centered,np.tile(source_mu,(4,1)))


if __name__=='__main__':
    unittest.main()
