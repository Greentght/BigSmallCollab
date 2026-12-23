import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import torch
from collab.window_class_cam_kd import WindowClassCAMKDLoss

def test_one_window_equivalence_and_gradients():
    gen = torch.Generator().manual_seed(11)
    teacher = torch.randn(7, 3, 4, generator=gen, requires_grad=True)
    student = torch.randn(7, 3, 9, generator=gen, requires_grad=True)
    t = teacher.mean(-1, keepdim=True)
    s = student.mean(-1, keepdim=True)
    loss, _ = WindowClassCAMKDLoss(4, 1, True)(t, s, compute_diagnostics=False)
    grad = torch.autograd.grad(loss, student, retain_graph=True)[0]
    repeated, _ = WindowClassCAMKDLoss(4, 4, True)(t.expand(-1,-1,4), s.expand(-1,-1,4), compute_diagnostics=False)
    ref_grad = torch.autograd.grad(repeated, student)[0]
    torch.testing.assert_close(loss, repeated, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(grad, ref_grad, atol=1e-6, rtol=1e-5)
    assert teacher.grad is None
    target = torch.softmax(t.detach().squeeze(-1)/4, 1)
    prob = torch.softmax(t.detach().squeeze(-1), 1)
    gate = (1 + (prob * prob.clamp_min(1e-12).log()).sum(1)/torch.log(torch.tensor(3.))).clamp(0,1)
    bins = torch.nn.functional.kl_div(torch.log_softmax(s.squeeze(-1)/4,1),target,reduction="none").sum(1)*16
    torch.testing.assert_close(loss, (gate*bins).sum()/(gate.sum()+1e-8))
