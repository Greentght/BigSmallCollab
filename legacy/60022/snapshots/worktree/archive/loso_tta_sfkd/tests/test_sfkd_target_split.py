"""Leakage, loss algebra, chronological identity, and report aggregation tests."""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import copy
import hashlib
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from collab.sfkd_deft import (chronological_split, fit_inductive_ea, apply_inductive_ea,
    center_logits, sfkd_loss, temporal_variance_loss, subject_contrastive_loss,
    reconstruction_loss, DeftAdapter, deft_losses, UnlabeledAdapt, train_student)
from experiments.loso import run_sfkd_target_split as run
run.cpu_budget()


def uid(run_id,event):
    return f'dataset|hash|sub-01|session-0train|run-{run_id}|event-{event:04d}|class-left_hand'


def opaque(n):
    return np.array([hashlib.sha256(str(i).encode()).hexdigest() for i in range(n)])


class TinyStudent(nn.Module):
    def __init__(self):
        super().__init__(); self.head=nn.Sequential(nn.Linear(3,8),nn.Dropout(.2),nn.Linear(8,2))
        self.observed=[]
    def forward(self,x,return_features=False):
        self.observed.append(x.detach().clone())
        logits=self.head(x)
        return (x,logits) if return_features else logits


class SplitAndEATests(unittest.TestCase):
    def test_exact_even_and_odd_split(self):
        for n in (144,120,160,121):
            ids=np.array([uid(0,i) for i in range(n)])
            a,e=chronological_split(ids)
            np.testing.assert_array_equal(a,np.arange(n//2))
            np.testing.assert_array_equal(e,np.arange(n//2,n))
            self.assertFalse(set(ids[a])&set(ids[e]))
            np.testing.assert_array_equal(np.r_[a,e],np.arange(n))

    def test_numeric_recording_order_not_lexical_order(self):
        a,e=chronological_split([uid(2,1),uid(2,2),uid(10,1),uid(10,2)])
        np.testing.assert_array_equal(a,[0,1]); np.testing.assert_array_equal(e,[2,3])

    def test_disordered_duplicate_or_unknown_uid_rejected(self):
        for ids in ([uid(0,2),uid(0,1)],[uid(0,1),uid(0,1)],['x','y']):
            with self.assertRaises(ValueError): chronological_split(ids)

    def test_ea_reference_depends_only_on_adapt(self):
        rng=np.random.default_rng(1); a=rng.normal(size=(10,3,30)); e=rng.normal(size=(12,3,30))
        inverse=fit_inductive_ea(a); changed=e*100+30
        before=apply_inductive_ea(a,inverse)
        np.testing.assert_array_equal(inverse,fit_inductive_ea(a))
        np.testing.assert_array_equal(before,apply_inductive_ea(a,fit_inductive_ea(a)))
        self.assertFalse(np.allclose(fit_inductive_ea(np.r_[a,e]),fit_inductive_ea(np.r_[a,changed])))
        np.testing.assert_allclose(apply_inductive_ea(e,inverse),np.einsum('cd,ndt->nct',inverse,e),rtol=1e-6)
        cov=np.mean([np.cov(x) for x in a],0)
        np.testing.assert_allclose(inverse@cov@inverse.T,np.eye(3),atol=1e-10)

    def test_ea_singular_finite(self):
        r=fit_inductive_ea(np.ones((3,3,12)))
        self.assertTrue(np.isfinite(r).all())

    def test_inductive_logit_center_does_not_fit_eval(self):
        za=np.array([[1.,3.],[2.,6.]]); ze=np.array([[9.,2.],[4.,8.]])
        mu=np.array([.4,-.5]); expected=ze-za.mean(0)+mu
        np.testing.assert_array_equal(center_logits(ze,za,mu),expected)
        changed=ze.copy(); changed[1]+=100
        np.testing.assert_array_equal(center_logits(changed,za,mu)[0],expected[0])


class DeftTests(unittest.TestCase):
    def setUp(self): torch.manual_seed(2)

    def test_shapes_finite_gradients_and_content_only_head(self):
        for channels in (3,22):
            model=DeftAdapter(channels)
            z=torch.randn(8,channels,4,200)
            logits,content,style,rec=model(z,return_parts=True)
            self.assertEqual(logits.shape,(8,2))
            self.assertEqual(content.shape,z.shape); self.assertEqual(style.shape,z.shape)
            self.assertEqual(rec.shape,z.shape)
            torch.testing.assert_close(logits,model.classifier(content.mean(2).flatten(1)))
            losses=deft_losses(model,z,torch.arange(8)%2,torch.arange(8)//2)
            self.assertEqual(set(losses),{'cls','tvar','scon','rec'})
            sum(run.DEFT_WEIGHTS[k]*v for k,v in losses.items()).backward()
            for name,p in model.named_parameters():
                self.assertIsNotNone(p.grad,name); self.assertTrue(torch.isfinite(p.grad).all(),name)
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.parameters()),0)

    def test_temporal_variance_penalizes_style_dynamics(self):
        dynamic=torch.tensor([-2.,-1.,1.,2.]).view(1,1,4,1).expand(3,2,4,4)
        stable=torch.zeros_like(dynamic)
        self.assertEqual(float(temporal_variance_loss(dynamic,stable)),0.)
        self.assertGreater(float(temporal_variance_loss(dynamic,dynamic)),0.)
        self.assertAlmostEqual(float(temporal_variance_loss(stable,stable)),.1,places=6)
        # Constant per-trial/channel offsets do not change temporal variance.
        torch.testing.assert_close(temporal_variance_loss(dynamic+5,stable+2),
                                   temporal_variance_loss(dynamic,stable))

    def test_temporal_variance_gradient_increases_collapsed_content_dynamics(self):
        c=torch.tensor([0.,.01,0.,-.01]).view(1,1,4,1).requires_grad_()
        s=torch.zeros_like(c,requires_grad=True)
        loss=temporal_variance_loss(c,s); loss.backward()
        self.assertLess(float((c.grad*c).sum()),0)

    def test_reconstruction_exact_and_nonzero(self):
        z=torch.randn(3,2,4,5)
        self.assertEqual(float(reconstruction_loss(z,z)),0.)
        rec=(z+.5).detach().requires_grad_()
        loss=reconstruction_loss(rec,z); self.assertAlmostEqual(float(loss),.25)
        loss.backward(); self.assertTrue(torch.isfinite(rec.grad).all())

    def test_subject_contrast_separates_subjects(self):
        good=torch.tensor([[1.,0.],[1.,0.],[0.,1.],[0.,1.]],requires_grad=True)
        ids=torch.tensor([0,0,1,1]); bad=good[[0,2,1,3]]
        self.assertLess(float(subject_contrastive_loss(good,ids)),float(subject_contrastive_loss(bad,ids)))
        loss=subject_contrastive_loss(good,ids); loss.backward()
        self.assertTrue(torch.isfinite(good.grad).all())
        # Anchor permutation and ID renaming preserve the loss.
        perm=torch.tensor([2,0,3,1])
        torch.testing.assert_close(loss,subject_contrastive_loss(good[perm],ids[perm]+10))

    def test_contrast_no_positives_and_singleton_safe(self):
        for n in (1,4):
            z=torch.randn(n,5,requires_grad=True)
            loss=subject_contrastive_loss(z,torch.arange(n)); self.assertEqual(float(loss),0.)
            loss.backward(); self.assertTrue(torch.isfinite(z.grad).all())

    def test_contrast_matches_manual_supcon(self):
        x=torch.tensor([[1.,0.],[.8,.2],[0.,1.],[.2,.8]])
        labels=torch.tensor([0,0,1,1]); h=F.normalize(x,dim=-1); sim=h@h.T/.1
        expected=torch.stack([-sim[i,i^1]+torch.logsumexp(torch.cat((sim[i,:i],sim[i,i+1:])),0) for i in range(4)]).mean()
        torch.testing.assert_close(subject_contrastive_loss(x,labels),expected)


class PrivacyAndKDTests(unittest.TestCase):
    def test_reverse_kl_direction_temperature_and_detachment(self):
        s=torch.tensor([[2.,-.1],[.5,1.]],requires_grad=True)
        t=torch.tensor([[-.5,1.],[1.4,.1]],requires_grad=True); temp=2.
        ps=F.softmax(s/temp,-1); pt=F.softmax(t/temp,-1)
        expected=temp**2*(ps*(ps.log()-pt.log())).sum(-1).mean()
        torch.testing.assert_close(sfkd_loss(s,t,temp),expected)
        conventional=temp**2*F.kl_div(F.log_softmax(s/temp,-1),pt,reduction='batchmean')
        self.assertGreater(abs(float(expected-conventional)),1e-5)
        sfkd_loss(s,t,temp).backward(); self.assertIsNone(t.grad)
        self.assertTrue(torch.isfinite(s.grad).all())
        self.assertAlmostEqual(float(sfkd_loss(s.detach(),s.detach())),0.,places=7)

    def test_student_rejects_any_source_subject_before_forward(self):
        model=TinyStudent(); a=UnlabeledAdapt(torch.randn(4,3),np.array([8,8,0,8]),opaque(4),8)
        with self.assertRaisesRegex(ValueError,'ONLY held-out'):
            train_student(model,a,torch.randn(4,2),epochs=1,batch_size=2,lr=.001,weight_decay=.01,seed=666)
        self.assertEqual(model.observed,[])

    def test_physical_label_bearing_uids_rejected(self):
        a=UnlabeledAdapt(torch.randn(4,3),np.full(4,8),np.array([uid(0,i) for i in range(4)]),8)
        with self.assertRaisesRegex(ValueError,'opaque'): a.validate()

    def test_student_only_sees_adapt_and_has_no_label_eval_argument(self):
        names=inspect.signature(train_student).parameters
        self.assertFalse({'y','labels','x_eval','source_x','y_adapt'}&set(names))
        model=TinyStudent(); x=torch.randn(8,3)
        a=UnlabeledAdapt(x,np.full(8,8),opaque(8),8)
        # Failure traps would catch any attempted source loading.
        with patch('data.loso_source.load_dataset_subjects',side_effect=AssertionError('source access')):
            train_student(model,a,torch.randn(8,2),epochs=2,batch_size=4,lr=.001,weight_decay=.01,seed=666)
        self.assertEqual(len(model.observed),4)
        observed=torch.cat(model.observed)
        for row in observed: self.assertTrue(any(torch.equal(row,z) for z in x))

    def test_raw_centered_student_rng_and_initial_state_matched(self):
        x=torch.randn(8,3); a=UnlabeledAdapt(x,np.full(8,8),opaque(8),8); teacher=torch.randn(8,2)
        results=[]
        for centered in (False,True):
            run.seed_all(666); model=TinyStudent(); initial=run.state_hash(model)
            z=teacher-teacher.mean(0) if centered else teacher
            history,rng=train_student(model,a,z,epochs=3,batch_size=4,lr=.001,weight_decay=.01,seed=666)
            results.append((initial,rng,history))
        self.assertEqual(results[0][:2],results[1][:2]); self.assertNotEqual(results[0][2],results[1][2])

    def test_affine_drift_center_matches_feature_operation(self):
        head=nn.Linear(4,2); ha=torch.randn(8,4); he=torch.randn(9,4)
        direct=head(he-he.mean(0)+ha.mean(0)).detach().numpy()
        centered=center_logits(head(he).detach().numpy(),head(he).detach().numpy(),head(ha).detach().numpy().mean(0))
        np.testing.assert_allclose(centered,direct,atol=2e-7)

    def test_adfcnn_prediction_uses_affine_logits(self):
        from models.adfcnn.adfcnn import ADFCNN_Net
        model=ADFCNN_Net(3,1000,2).eval(); x=torch.randn(4,3,1000)
        state=copy.deepcopy(model.state_dict())
        h,z=run.predict(model,x,2,student=True)
        expected=F.linear(torch.from_numpy(h),model.classifier[0].weight.flatten(1),model.classifier[0].bias)
        np.testing.assert_allclose(z,expected.detach().numpy(),atol=1e-6)
        for k,v in model.state_dict().items(): torch.testing.assert_close(v,state[k])


class ReportingTests(unittest.TestCase):
    def test_report_guard_receives_files_and_missing_results_stay_pending(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); reports=root/'report'; calls=[]
            def guard(path):
                path=Path(path); calls.append(path)
                self.assertIn(path.suffix,('.csv','.json'))
                return path
            with patch.object(run,'ARTIFACTS',root/'artifacts'), patch.object(run,'CACHE',root/'cache'), \
                 patch.object(run,'require_report_output',side_effect=guard):
                summary=run.export_reports(root/'artifacts',reports,False)
            self.assertFalse(summary['full_complete'])
            self.assertEqual(summary['paired'],[])
            self.assertEqual({p.name for p in calls},
                             {'teacher_summary.csv','student_summary.csv','per_subject.csv','summary.json'})
            self.assertEqual(json.loads((reports/'summary.json').read_text())['completed'],
                             {'teacher':0,'student':0,'reference':0})

    def test_corrupt_completion_never_silently_retrains(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            (p/'predictions.npz').write_bytes(b'partial')
            with self.assertRaisesRegex(RuntimeError,'partial completion'): run.complete(p)
            (p/'result.json').write_text(json.dumps(dict(identity={'seed':666},predictions_sha256='wrong')))
            with self.assertRaisesRegex(RuntimeError,'identity mismatch'): run.complete(p,{'seed':667})
            with self.assertRaisesRegex(RuntimeError,'corrupt completed'): run.complete(p,{'seed':666})

    def test_missing_seed_fold_no_aggregate(self):
        scores={(u,s):dict(accuracy=float(u+s),balanced_accuracy=float(u+s+1)) for u in range(9) for s in run.SEEDS}
        avg=run.aggregate(scores)
        self.assertEqual(avg['accuracy'],671.)
        scores.pop((8,668)); self.assertIsNone(run.aggregate(scores))

    def test_subject_paired_t_interval_counts(self):
        d=np.arange(-4,5,dtype=float); r=run.paired_summary(d)
        self.assertEqual(r['delta'],0.); self.assertEqual((r['pos'],r['zero'],r['neg']),(4,1,4))
        half=run.student_t.ppf(.975,8)*d.std(ddof=1)/3
        self.assertAlmostEqual(r['ci95_high'],half); self.assertAlmostEqual(r['ci95_low'],-half)
        with self.assertRaises(ValueError): run.paired_summary(d[:8])

    def test_exact_zero_sign_counts_ignore_float_subtraction_residue(self):
        d=np.array([1e-14,-1e-14,0.,1.,-1.,2.,-2.,3.,-3.])
        result=run.paired_summary(d)
        self.assertEqual((result['pos'],result['zero'],result['neg']),(3,3,3))
        self.assertEqual(result['delta'],float(d.mean()))
        self.assertAlmostEqual(result['ci95_high']-result['delta'],
                               run.student_t.ppf(.975,8)*d.std(ddof=1)/3)

    def test_metrics_not_pooled_or_mislabeled(self):
        y=np.array([0,0,0,1]); z=np.array([[1,0]]*4)
        self.assertEqual(run.metric(y,z),dict(accuracy=75.,balanced_accuracy=50.))

    def test_only_idle_allowed_gpu_and_memory_guard(self):
        self.assertTrue(run.idle(dict(utilization=0,free_mib=8192,compute_process_present=False)))
        for s in [dict(utilization=1,free_mib=20000,compute_process_present=False),
                  dict(utilization=0,free_mib=8191,compute_process_present=False),
                  dict(utilization=0,free_mib=20000,compute_process_present=True)]: self.assertFalse(run.idle(s))


if __name__=='__main__': unittest.main()
