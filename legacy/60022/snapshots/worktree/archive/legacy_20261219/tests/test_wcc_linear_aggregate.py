import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import unittest
import torch
from torch import nn
from torch.nn import functional as F
from experiments.bidir.wcc_linear_aggregate import Aggregate
from collab.unified_pack4_probe import UnifiedPack4TeacherProbe


class AggregateTests(unittest.TestCase):
    def test_mean_initialization_and_class_shift(self):
        x = torch.randn(5, 3, 4)
        layer = Aggregate(3)
        torch.testing.assert_close(layer(x), (x - x.mean(1, keepdim=True)).mean(-1))
        shifts = torch.randn(5, 1, 4)
        torch.testing.assert_close(layer(x), layer(x + shifts))

    def test_frozen_layer_keeps_input_gradient(self):
        x = torch.randn(5, 3, 4, requires_grad=True)
        layer = Aggregate(3).requires_grad_(False)
        before = layer.weight.detach().clone()
        F.cross_entropy(layer(x), torch.tensor([0, 1, 2, 0, 1])).backward()
        self.assertIsNotNone(x.grad)
        self.assertGreater(x.grad.abs().sum().item(), 0)
        self.assertIsNone(layer.weight.grad)
        torch.testing.assert_close(layer.weight, before)

    def test_teacher_probe_detaches_backbone(self):
        teacher = nn.Module()
        teacher.encoder = nn.Linear(40, 40)
        probe = UnifiedPack4TeacherProbe(teacher, "neurogpt", 3, 2, 666)
        features = teacher.encoder(torch.randn(10, 27, 40))
        _, maps = probe.take(5)
        self.assertEqual(tuple(maps.shape), (5, 3, 4))
        F.cross_entropy(Aggregate(3)(maps), torch.tensor([0, 1, 2, 0, 1])).backward()
        self.assertIsNone(teacher.encoder.weight.grad)
        self.assertIsNotNone(probe.readout.weight.grad)
        probe.close()

