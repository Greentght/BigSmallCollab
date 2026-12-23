"""Unit tests for Stage 1B (IFNet, EEGNet, ADFCNN x 5 datasets)."""
from __future__ import annotations

import torch

from collab.cam_small_all5 import SmallCNNAuxHead
from experiments.bidir import cam_small_all5_protocol as protocol
from models.adfcnn.adfcnn import ADFCNN_Net
from models.eegnet.residual_eegnet import ResidualEEGNet
from models.ifnet.ifnet import IFNet


def test_adfcnn_ifnet_eegnet_aux_heads_and_gradients():
    cases = [
        ('adfcnn', ADFCNN_Net(in_channels=22, samples=1000, num_classes=4), torch.randn(4, 22, 1000), 4),
        ('ifnet', IFNet(in_channels=22, samples=1000, num_classes=4, use_filter_bank=True), torch.randn(4, 44, 1000), 4),
        ('eegnet', ResidualEEGNet(in_channels=3, samples=1000, num_classes=2), torch.randn(4, 3, 1000), 2),
    ]
    for arch, model, x, classes in cases:
        for cond in ('dual_flatten_ce', 'cam_ce'):
            aux = SmallCNNAuxHead(model, arch, classes=classes, condition=cond)
            try:
                logits = model(x)
                aux_logits, maps = aux.take(4)
                assert logits.shape == aux_logits.shape == (4, classes)
                if cond == 'dual_flatten_ce':
                    assert maps is None
                else:
                    assert maps is not None and maps.ndim == 3 and maps.shape[:2] == (4, classes)
                loss = torch.nn.functional.cross_entropy(logits, torch.zeros(4, dtype=torch.long)) + \
                       torch.nn.functional.cross_entropy(aux_logits, torch.zeros(4, dtype=torch.long))
                loss.backward()
                assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in aux.parameters())
                assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
                model.zero_grad(set_to_none=True)
            finally:
                aux.close()


def test_stage1b_protocol_yaml_valid():
    params = protocol.load_parameters()
    assert set(params['models']) == {'ifnet', 'eegnet', 'adfcnn'}
    assert len(params['datasets']) == 5
    assert sum(int(d['subjects']) for d in params['datasets']) == 47
