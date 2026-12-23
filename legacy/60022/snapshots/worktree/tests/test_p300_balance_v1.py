import unittest
import torch
from torch.nn import functional as F
from collab.direct_fc_kd import DirectFCKDLoss
from collab.readout import Aggregate, post_loss
from collab.window_class_cam_kd import WindowClassCAMKDLoss
from experiments.erp import class_weights


class BalanceTests(unittest.TestCase):
    def test_counts(self):
        self.assertTrue((class_weights([0, 0, 0, 1], 2, True) == [2/3, 2]).all())
        with self.assertRaises(ValueError):
            class_weights([0, 0], 2, True)
        self.assertIsNone(class_weights([0, 1], 2, False))

    def test_losses(self):
        torch.manual_seed(7)
        s = torch.randn(4, 2, 4, requires_grad=True)
        t = torch.randn(4, 2, 4)
        w = torch.tensor([2/3, 2/3, 2/3, 2.])
        direct, _ = DirectFCKDLoss(2, False)(s[:,:,0], t[:,:,0], w)
        per = F.kl_div((s[:,:,0]/2).log_softmax(1), (t[:,:,0]/2).softmax(1), reduction="none").sum(1)*4
        torch.testing.assert_close(direct, (per*w).sum()/w.sum())
        window, _ = WindowClassCAMKDLoss(temperature=2, use_entropy_gate=False)(t,s,sample_weight=w)
        per = F.kl_div((s/2).log_softmax(1), (t/2).softmax(1), reduction="none").sum(1)*4
        torch.testing.assert_close(window, (per*w[:,None]).sum()/(4*w.sum()))
        a, b = Aggregate(2), Aggregate(2)
        post = post_loss(t,s,a,b,2,sample_weight=w)
        prob=t.softmax(1)
        gate=(1+(prob*prob.log()).sum(1)/torch.log(torch.tensor(2.))).clamp(0,1).sum(-1)*w
        per=F.kl_div((b(s)/2).log_softmax(1),(a(t)/2).softmax(1),reduction="none").sum(1)*4
        torch.testing.assert_close(post,(gate*per).sum()/gate.sum())
        (direct+window+post).backward()
        self.assertTrue(torch.isfinite(s.grad).all())

    def test_default_and_shape(self):
        s,t=torch.randn(3,2),torch.randn(3,2)
        crit=DirectFCKDLoss(2,False)
        torch.testing.assert_close(crit(s,t)[0],F.kl_div((s/2).log_softmax(1),(t/2).softmax(1),reduction="batchmean")*4)
        with self.assertRaises(ValueError):
            crit(s,t,torch.ones(3,1))
