"""Unit tests for Stage 1 CAM mechanism heads, protocol validation, and RNG isolation."""
from __future__ import annotations

import torch
from torch import nn

from collab.cam_mechanism import Stage1AuxHead
from experiments.bidir import cam_stage1_protocol as protocol
from experiments.bidir import fixed_fewshot as fixed
from models.eegnet.residual_eegnet import ResidualEEGNet
from models.ifnet.ifnet import IFNet


class _DummyCBraMod(nn.Module):
    def __init__(self, c_elec: int = 22, classes: int = 2):
        super().__init__()
        self.backbone = nn.Identity()
        self.classifier = nn.Linear(c_elec * 4 * 200, classes)

    def forward(self, x):
        h = self.backbone(x)
        return h.flatten(1), self.classifier(h.flatten(1))


def test_cbramod_spatial_preserving_cam_keeps_electrode_sensitivity():
    model = _DummyCBraMod(c_elec=22, classes=2)
    aux_preserve = Stage1AuxHead(model, 'cbramod', classes=2, condition='cam_spatial_preserve', in_channels=22)
    aux_mean = Stage1AuxHead(model, 'cbramod', classes=2, condition='cam_spatial_mean', in_channels=22)
    try:
        # Construct an input with pure antisymmetric C3 vs C4 signal (mean over electrodes == 0!).
        x = torch.zeros(4, 22, 4, 200, requires_grad=True)
        with torch.no_grad():
            x[:, 0, :, :] = 1.0
            x[:, 1, :, :] = -1.0
        _, _ = model(x)
        logits_preserve, maps_preserve = aux_preserve.take(4)
        logits_mean, maps_mean = aux_mean.take(4)
        assert logits_preserve.shape == (4, 2)
        assert maps_preserve.shape == (4, 2, 4)
        assert logits_mean.shape == (4, 2)
        assert maps_mean.shape == (4, 2, 4)
        # Spatial-mean CAM destroys the antisymmetric signal completely (all entries identical to bias).
        assert torch.allclose(maps_mean, aux_mean.readout.bias.view(1, 2, 1).expand_as(maps_mean), atol=1e-6)
        # Spatial-preserving CAM retains non-zero electrode-dependent response!
        assert not torch.allclose(maps_preserve, aux_preserve.readout.bias.view(1, 2, 1).expand_as(maps_preserve), atol=1e-5)
    finally:
        aux_preserve.close()
        aux_mean.close()


def test_ifnet_and_eegnet_controls_shapes_and_gradients():
    for arch, model, x in [
        ('ifnet', IFNet(in_channels=22, samples=1000, num_classes=2, use_filter_bank=True), torch.randn(4, 44, 1000)),
        ('eegnet', ResidualEEGNet(in_channels=3, samples=1000, num_classes=2), torch.randn(4, 3, 1000)),
    ]:
        for cond in ('dual_flatten_ce', 'cam_ce'):
            aux = Stage1AuxHead(model, arch, classes=2, condition=cond)
            try:
                logits = model(x)
                aux_logits, maps = aux.take(4)
                assert aux_logits.shape == logits.shape == (4, 2)
                if cond == 'dual_flatten_ce':
                    assert maps is None
                else:
                    assert maps is not None and maps.ndim == 3 and maps.shape[:2] == (4, 2)
                loss = aux_logits.sum()
                loss.backward()
                assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in aux.parameters())
                model.zero_grad(set_to_none=True)
            finally:
                aux.close()


def test_stage1_parameter_yaml_and_rng_isolation():
    params = protocol.load_parameters()
    assert len(params['groups']) == 9
    # Adding auxiliary head in isolated RNG scope must not alter model init or subsequent RNG draws.
    dev = torch.device('cpu')
    with fixed.initialization_rng(666, dev):
        a1 = torch.randn(8)
        with fixed.initialization_rng(910673, dev):
            _ = nn.Linear(64, 2)
        a2 = torch.randn(8)
    with fixed.initialization_rng(666, dev):
        b1 = torch.randn(8)
        b2 = torch.randn(8)
    assert torch.equal(a1, b1) and torch.equal(a2, b2)
