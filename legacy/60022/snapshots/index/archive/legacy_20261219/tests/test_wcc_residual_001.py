"""Small checks of residual target definitions and linear folding."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import unittest
import torch
from torch.nn import functional as F
from experiments.bidir import run_wcc_residual_001 as r

class ResidualTests(unittest.TestCase):
    def test_targets(self):
        t=torch.tensor([[.9,.1],[.2,.8],[.3,.7],[.7,.3]])
        s=torch.tensor([[.6,.4],[.8,.2],[.1,.9],[.8,.2]])
        y=torch.tensor([0,1,0,0])
        q,a=r.target("E",t,s,y)
        torch.testing.assert_close(a,torch.tensor([.3,.6,0.,0.]))
        torch.testing.assert_close(q,(1-a[:,None])*s+a[:,None]*t)
        h,ha=r.target("H",t,s,y)
        torch.testing.assert_close(ha,a)
        torch.testing.assert_close(h,(1-a[:,None])*s+a[:,None]*F.one_hot(y,2))
        torch.testing.assert_close(r.target("D",t,s,y)[0],t)
        torch.testing.assert_close(r.target("F",t,s,y)[0],F.one_hot(y,2).float())
    def test_oof_assessment_keeps_full_student(self):
        t=torch.tensor([[.9,.1],[.1,.9]])
        s=torch.tensor([[.8,.2],[.2,.8]])
        so=torch.tensor([[.3,.7],[.8,.2]])
        y=torch.tensor([0,1])
        q,a=r.target("E",t,s,y,so)
        torch.testing.assert_close(a,torch.tensor([.6,.7]))
        torch.testing.assert_close(q,(1-a[:,None])*s+a[:,None]*t)
    def test_fold(self):
        g=torch.Generator().manual_seed(2)
        h=torch.randn(14,23,generator=g)
        w=torch.randn(2,23,generator=g);b=torch.randn(2,generator=g)
        rw=torch.randn(2,23,generator=g);rb=torch.randn(2,generator=g)
        torch.testing.assert_close(F.linear(h,w,b)+F.linear(h,rw,rb),
                                   F.linear(h,w+rw,b+rb),atol=1e-5,rtol=1e-5)
if __name__=="__main__": unittest.main()

