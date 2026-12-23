"""Unit tests for the fixed CSP mutual objective. No model training."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import math
import unittest
import numpy as np
import torch
from torch.nn import functional as F
from experiments.bidir import mi001_csp_mutual as m

torch.set_num_threads(1)
if torch.get_num_interop_threads()!=1: torch.set_num_interop_threads(1)

class MutualTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(30)
        self.y=torch.tensor([0,1,0,1])
        self.z=torch.randn(4,8,requires_grad=True)
        self.bl=torch.randn(4,2,requires_grad=True)
        self.sl=torch.randn(4,2,requires_grad=True)
        self.bc=torch.randn(4,8,requires_grad=True)
        self.sc=torch.randn(4,8,requires_grad=True)
        self.bs=(torch.randn(4,2,requires_grad=True),torch.randn(4,8,requires_grad=True))
        self.ss=(torch.randn(4,2,requires_grad=True),torch.randn(4,8,requires_grad=True))
    def call(self,g,epoch=10):
        return m.mutual_losses(g,big_logits=self.bl,small_logits=self.sl,big_csp=self.bc,
            small_csp=self.sc,target=self.z,labels=self.y,big_snapshot=self.bs,
            small_snapshot=self.ss,epoch=epoch)
    def test_schedule(self):
        np.testing.assert_allclose([m.alpha(e) for e in range(1,13)],
            [0,0,0,0,0,.1,.2,.3,.4,.5,.5,.5])
        with self.assertRaises(ValueError): m.alpha(0)
    def test_native_and_supervised(self):
        b,s,d=self.call("A")
        torch.testing.assert_close(b,F.cross_entropy(self.bl,self.y))
        torch.testing.assert_close(s,F.cross_entropy(self.sl,self.y))
        self.assertEqual(d,{})
        b,s,d=self.call("B")
        torch.testing.assert_close(b,F.cross_entropy(self.bl,self.y)+.1*F.mse_loss(self.bc,self.z))
        torch.testing.assert_close(s,F.cross_entropy(self.sl,self.y)+.1*F.mse_loss(self.sc,self.z))
    def test_directions(self):
        for group,bactive,sactive in (("C",False,True),("D",True,False),("E",True,True)):
            _,_,d=self.call(group)
            self.assertEqual(bool(d["big_weights"].any()),bactive)
            self.assertEqual(bool(d["small_weights"].any()),sactive)
    def test_detach(self):
        b,s,_=self.call("E")
        b.backward()
        self.assertIsNotNone(self.bl.grad); self.assertIsNotNone(self.bc.grad)
        for t in (self.sl,self.sc,self.z,*self.bs,*self.ss): self.assertIsNone(t.grad)
        s.backward()
        self.assertIsNotNone(self.sl.grad); self.assertIsNotNone(self.sc.grad)
        for t in (self.z,*self.bs,*self.ss): self.assertIsNone(t.grad)
    def test_gate(self):
        receiver=torch.tensor([[2.,3.,4.],[2.,3.,4.],[.1,.1,.1]])
        donor=torch.tensor([[1.,1.,1.],[1.,1.,1.],[.2,.2,.2]])
        baseline=torch.tensor([[3.,4.,5.],[.5,.5,.5],[1.,1.,1.]])
        w=m._direction_weights(receiver,donor,baseline)
        torch.testing.assert_close(w[0],torch.tensor([1/3,1/2,3/5]))
        self.assertFalse(bool(w[1:].any()))
        self.assertFalse(bool(m._direction_weights(donor,receiver,baseline)[0].any()))
        q,b=m._quality(torch.zeros(4,2),torch.zeros(4,8),self.z,self.y)
        torch.testing.assert_close(q[:,0],torch.full((4,),math.log(2)))
        torch.testing.assert_close(q[:,1:],b[:,1:])
    def test_transfer_formula(self):
        w=torch.tensor([[.1,.2,.3]]).expand(4,-1)
        val=m._transfer(self.bl,self.bc,self.bs,w)
        kl=F.kl_div(F.log_softmax(self.bl/4,1),F.softmax(self.bs[0].detach()/4,1),
                    reduction="none").sum(1)*16
        mse=(self.bc-self.bs[1].detach()).square().reshape(4,2,4).mean(-1)
        expected=(.1*kl).mean()+.1*(w[:,1:]*mse).mean()
        torch.testing.assert_close(val,expected)
    def test_head_rng(self):
        before=torch.random.get_rng_state().clone()
        a=m.make_csp_head(12,777,"cpu")
        self.assertTrue(torch.equal(before,torch.random.get_rng_state()))
        b=m.make_csp_head(12,777,"cpu")
        torch.testing.assert_close(a.weight,b.weight)
        self.assertEqual(a(torch.zeros(3,12)).shape,(3,8))
    def test_csp_train_only(self):
        rng=np.random.default_rng(42)
        x=rng.normal(size=(12,22,1000)); y=np.arange(12)%2
        state=m.fit_csp(x,y)
        z=m.transform_csp(state,x)
        np.testing.assert_allclose(z.mean(0),0,atol=1e-10)
        np.testing.assert_allclose(z.std(0),1,atol=1e-10)
        old=state["mean"].copy()
        m.transform_csp(state,rng.normal(size=(3,22,1000)))
        np.testing.assert_array_equal(old,state["mean"])

if __name__=="__main__": unittest.main()
