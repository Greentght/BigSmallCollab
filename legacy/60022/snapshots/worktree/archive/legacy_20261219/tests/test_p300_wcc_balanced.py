import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
import torch
import torch.nn.functional as F
from collab.window_class_cam_kd import WindowClassCAMKDLoss
from collab.wcc_class_weighted_kd import ClassWeightedWindowClassCAMKDLoss

def test_weighted_onewin():
    gen=torch.Generator().manual_seed(666)
    teacher=torch.randn(6,2,4,generator=gen,requires_grad=True)
    student=torch.randn(6,2,7,generator=gen,requires_grad=True)
    labels=torch.tensor([0,1,1,1,0,1])
    weights=torch.tensor([3.,.6])
    t=teacher.mean(-1,keepdim=True)
    s=student.mean(-1,keepdim=True)
    original,_=WindowClassCAMKDLoss(4,1,True)(t,s,compute_diagnostics=False)
    ones,_=ClassWeightedWindowClassCAMKDLoss(4,1,True)(t,s,sample_weight=torch.ones(6),compute_diagnostics=False)
    torch.testing.assert_close(original,ones)
    a=torch.autograd.grad(original,student,retain_graph=True)[0]
    b=torch.autograd.grad(ones,student,retain_graph=True)[0]
    torch.testing.assert_close(a,b)
    actual,_=ClassWeightedWindowClassCAMKDLoss(4,1,True)(t,s,sample_weight=weights[labels],compute_diagnostics=False)
    pt=t.detach().squeeze(-1).softmax(1)
    gate=(1+(pt*pt.clamp_min(1e-12).log()).sum(1)/torch.log(torch.tensor(2.))).clamp(0,1)
    kl=F.kl_div(F.log_softmax(s.squeeze(-1)/4,1),F.softmax(t.detach().squeeze(-1)/4,1),reduction="none").sum(1)*16
    w=gate*weights[labels]
    torch.testing.assert_close(actual,(w*kl).sum()/(w.sum()+1e-8))
    actual.backward()
    assert teacher.grad is None and student.grad is not None
