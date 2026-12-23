"""CPU unit tests for Stage 1 math, leakage barriers, and native RNG parity."""
import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

import copy
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from collab.identity_collab import (FilmStudent, TrainingOnlyFingerprintPCA,
    ZeroInitFiLM, conditional_linear_cka, cka_weight, l2_normalize,
    sample_other_trials, training_fingerprints)
from experiments.loso.run_identity_collab_stage1 import array_hash, validate_alignment
from models import get_adapter

torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)


class ConditionalCKATest(unittest.TestCase):
    def test_matches_feature_space_formula(self):
        torch.manual_seed(7)
        h, z = torch.randn(12, 5, dtype=torch.float64), torch.randn(12, 3, dtype=torch.float64)
        y = torch.arange(12) % 2
        expected = []
        for c in (0, 1):
            a, b = h[y == c], z[y == c]
            a, b = a-a.mean(0), b-b.mean(0)
            expected.append((a.T @ b).square().sum() /
                (torch.linalg.vector_norm(a.T @ a)*torch.linalg.vector_norm(b.T @ b)+1e-12))
        torch.testing.assert_close(conditional_linear_cka(h,z,y), torch.stack(expected).mean())

    def test_identical_and_independent(self):
        # Exactly centered orthogonal sample coordinates give exact zero; random
        # independent finite samples need not have zero biased sample CKA.
        h = torch.tensor([[1.],[-1.],[1.],[-1.]], dtype=torch.float64)
        z = torch.tensor([[1.],[1.],[-1.],[-1.]], dtype=torch.float64)
        y = torch.zeros(4, dtype=torch.long)
        self.assertEqual(float(conditional_linear_cka(h,z,y)), 0.)
        self.assertAlmostEqual(float(conditional_linear_cka(h,h,y)), 1., places=10)

    def test_class_mean_shift_invariance(self):
        torch.manual_seed(12)
        h, z = torch.randn(16,7,dtype=torch.float64), torch.randn(16,5,dtype=torch.float64)
        y = torch.arange(16) % 2
        shift_h, shift_z = torch.randn(2,7,dtype=h.dtype)*30, torch.randn(2,5,dtype=z.dtype)*30
        torch.testing.assert_close(conditional_linear_cka(h,z,y), conditional_linear_cka(h+shift_h[y],z+shift_z[y],y))

    def test_gradients_student_only(self):
        torch.manual_seed(15)
        h = torch.randn(16,7,requires_grad=True)
        z = torch.randn(16,5,requires_grad=True)
        conditional_linear_cka(h,z,torch.arange(16)%2).backward()
        self.assertTrue(torch.isfinite(h.grad).all())
        self.assertGreater(float(h.grad.abs().sum()), 0.)
        self.assertIsNone(z.grad)

    def test_singletons_and_constant_finite_backward(self):
        for y in (torch.arange(4), torch.zeros(4,dtype=torch.long)):
            h = torch.ones(4,3,requires_grad=True)
            loss = conditional_linear_cka(h,torch.ones(4,5),y)
            self.assertEqual(float(loss), 0.)
            loss.backward()
            self.assertTrue(torch.isfinite(h.grad).all())

    def test_warmup_ramp(self):
        self.assertEqual([cka_weight(i) for i in range(1,6)], [0.]*5)
        self.assertAlmostEqual(cka_weight(6), .04)
        self.assertAlmostEqual(cka_weight(10), .2)
        self.assertAlmostEqual(cka_weight(100), .2)


class FiLMTest(unittest.TestCase):
    def test_raw_identity_and_rng_isolation(self):
        torch.manual_seed(666)
        state = torch.get_rng_state().clone()
        film = ZeroInitFiLM(64,8)
        self.assertTrue(torch.equal(state,torch.get_rng_state()))
        h, e = torch.randn(7,8,1,31), torch.randn(7,64)
        self.assertTrue(torch.equal(h,film(h,e)))
        self.assertEqual(int(torch.count_nonzero(film.net[-1].weight)),0)
        self.assertEqual(int(torch.count_nonzero(film.net[-1].bias)),0)

    def test_native_students_train_logits_and_dropout_parity(self):
        for name in ("ifnet","eegnet","adfcnn"):
            for channels in (3,22):
                with self.subTest(student=name,channels=channels):
                    torch.manual_seed(666)
                    native = get_adapter(name,in_channels=channels,samples=1000,
                                         use_filter_bank=name=="ifnet").build(2)
                    original = copy.deepcopy(native)
                    state = torch.get_rng_state().clone()
                    wrapped = FilmStudent(native,name,64)
                    self.assertTrue(torch.equal(state,torch.get_rng_state()))
                    for key, value in native.state_dict().items():
                        self.assertTrue(torch.equal(value,original.state_dict()[key]))
                    x = torch.randn(4,channels*(2 if name=="ifnet" else 1),1000)
                    e = torch.randn(4,64)
                    native.train(); original.train(); wrapped.train()
                    state = torch.get_rng_state().clone()
                    feat0, logits0 = original(x,return_features=True)
                    after0 = torch.get_rng_state().clone()
                    torch.set_rng_state(state)
                    feat1, logits1 = wrapped(x,e,return_features=True)
                    self.assertTrue(torch.equal(after0,torch.get_rng_state()))
                    self.assertTrue(torch.equal(feat0,feat1))
                    self.assertTrue(torch.equal(logits0,logits1))
                    torch.nn.functional.cross_entropy(logits1,torch.tensor([0,1,0,1])).backward()
                    grad = wrapped.film.net[-1].weight.grad
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertGreater(float(grad.abs().sum()),0.)

    def test_dropout_stream_after_multiple_updates(self):
        torch.manual_seed(44)
        a = get_adapter("eegnet",in_channels=3,samples=1000).build(2)
        b = FilmStudent(copy.deepcopy(a),"eegnet",4)
        x, e = torch.randn(4,3,1000), torch.randn(4,4)
        optimizers = [torch.optim.AdamW(m.parameters(),lr=.001) for m in (a,b)]
        states = [torch.get_rng_state().clone() for _ in range(2)]
        for _ in range(3):
            for j,m in enumerate((a,b)):
                torch.set_rng_state(states[j]); optimizers[j].zero_grad()
                lg = m(x,e) if j else m(x)
                lg.square().sum().backward(); optimizers[j].step()
                states[j] = torch.get_rng_state().clone()
            self.assertTrue(torch.equal(*states))


class FingerprintTest(unittest.TestCase):
    def test_strict_leave_one_trial_out_sampling(self):
        s = np.repeat(np.arange(8),20)
        indices = np.arange(len(s))
        draws = sample_other_trials(s,indices,np.random.default_rng(666))
        self.assertEqual(draws.shape,(160,16))
        self.assertFalse(np.any(draws == indices[:,None]))
        self.assertTrue(np.all(s[draws] == s[indices,None]))
        self.assertTrue(all(len(np.unique(row)) == 16 for row in draws))
        np.testing.assert_array_equal(draws,sample_other_trials(s,indices,np.random.default_rng(666)))

    def test_training_fingerprint_actual_means_and_noise(self):
        rng = np.random.default_rng(44)
        x, s = l2_normalize(rng.normal(size=(160,10))).astype(np.float32), np.repeat(np.arange(8),20)
        e, draws = training_fingerprints(x,s,np.random.default_rng(666),dropout=0.,jitter=0.)
        np.testing.assert_allclose(e,l2_normalize(x[draws].mean(1)),atol=1e-6)
        noisy,_ = training_fingerprints(x,s,np.random.default_rng(666))
        self.assertFalse(np.array_equal(e,noisy))
        np.testing.assert_allclose(np.linalg.norm(noisy,axis=1),1.,atol=1e-6)
        with self.assertRaises(ValueError):
            sample_other_trials(np.zeros(16),np.arange(16),rng)

    def test_training_only_pca_target_perturbation(self):
        rng = np.random.default_rng(666)
        x, s = rng.normal(size=(180,80)), np.repeat(np.arange(9),20)
        train = np.flatnonzero(s != 8)
        a = TrainingOnlyFingerprintPCA().fit(x,s,train,8)
        changed = x.copy(); changed[s==8] += 100000
        b = TrainingOnlyFingerprintPCA().fit(changed,s,train,8)
        np.testing.assert_array_equal(a.scaler_.mean_,x[train].mean(0))
        np.testing.assert_array_equal(a.scaler_.mean_,b.scaler_.mean_)
        np.testing.assert_array_equal(a.pca_.components_,b.pca_.components_)
        np.testing.assert_array_equal(a.transform(x[train]),b.transform(changed[train]))
        self.assertEqual(a.pca_.n_components_,64)
        self.assertEqual(a.scaler_.n_samples_seen_,len(train))
        self.assertEqual(a.transform(x).shape,(180,64))
        for bad in (np.arange(len(s)), train[:-1], train[::-1]):
            with self.assertRaises(ValueError):
                TrainingOnlyFingerprintPCA().fit(x,s,bad,8)


class AlignmentTest(unittest.TestCase):
    def test_any_trial_label_subject_or_manifest_mismatch_fails(self):
        x, y, s = np.ones((18,3,1000),np.float32), np.tile([0,1],9), np.repeat(np.arange(9),2)
        uid = np.asarray([f"trial_{i}" for i in range(18)])
        local = np.column_stack((s,np.tile([0,1],9)))
        source = SimpleNamespace(x=x,y=y,subjects=s,trial_uid=uid,sample_uid=local,
                                 source_manifest_sha256="source",class_mapping={"left_hand":0,"right_hand":1})
        arrays = dict(features=np.ones((18,200),np.float32),y=y,subjects=s,trial_uid=uid,sample_uid=local)
        manifest = dict(feature_shape=[18,200],identity=dict(variant="cbramod_global_mean",source=dict(
            source_manifest_sha256="source",source_array_sha256=array_hash(x),trial_uid_sha256=array_hash(uid),
            per_subject_trials=[2]*9,class_counts_by_subject={str(i):[1,1] for i in range(9)},class_mapping=source.class_mapping)),
            evidence=dict(state_sha256_before="frozen",state_sha256_after="frozen"))
        validate_alignment(source,arrays,manifest,"cbramod_global_mean")
        for key in ("y","subjects","trial_uid","sample_uid"):
            bad = {**arrays,key:np.roll(arrays[key],1,axis=0)}
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_alignment(source,bad,manifest,"cbramod_global_mean")
        bad_manifest = copy.deepcopy(manifest)
        bad_manifest["identity"]["source"]["source_manifest_sha256"] = "different"
        with self.assertRaises(ValueError):
            validate_alignment(source,arrays,bad_manifest,"cbramod_global_mean")


if __name__ == "__main__":
    unittest.main()
