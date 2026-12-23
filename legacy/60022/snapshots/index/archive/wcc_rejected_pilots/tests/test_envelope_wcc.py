"""Unit tests for Route B Envelope-WCC across IFNet, EEGNet, and ADFCNN."""
from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from collab.envelope_wcc import (
    EnvelopeWCCReceiver,
    compute_envelope_mechanistic_summary,
    dual_moment_window_pool,
)
from models.adfcnn.adfcnn import ADFCNN_Net
from models.eegnet.residual_eegnet import ResidualEEGNet
from models.ifnet.ifnet import IFNet


def _build_student(arch: str, num_classes: int, samples: int = 1000):
    torch.manual_seed(42)
    if arch == 'ifnet':
        return IFNet(in_channels=22, samples=samples, num_classes=num_classes, use_filter_bank=False)
    if arch == 'eegnet':
        return ResidualEEGNet(in_channels=22, samples=samples, num_classes=num_classes)
    if arch == 'adfcnn':
        return ADFCNN_Net(in_channels=22, samples=samples, num_classes=num_classes)
    raise ValueError(arch)


def test_dual_moment_window_pool_eliminates_phase_cancellation():
    # Pure alternating sine-like wave (+A, -A) with amplitude A=2 vs A=0.5:
    # Mean cancels to 0 for both, while LogPower cleanly separates them!
    t = torch.arange(248, dtype=torch.float32)
    wave_hi = (2.0 * torch.sin(2.0 * torch.pi * 10.0 * t / 62.5)).view(1, 1, -1)
    wave_lo = (0.5 * torch.sin(2.0 * torch.pi * 10.0 * t / 62.5)).view(1, 1, -1)
    env_hi = dual_moment_window_pool(wave_hi, target_steps=4)
    env_lo = dual_moment_window_pool(wave_lo, target_steps=4)
    assert env_hi.shape == (1, 2, 4)
    # Mean channel cancels near 0, LogPower channel differs by ~2*log(4) = 2.77
    assert float((env_hi[:, 0] - env_lo[:, 0]).abs().max()) < 0.05
    assert float((env_hi[:, 1] - env_lo[:, 1]).mean()) > 2.5


@pytest.mark.parametrize('arch', ['ifnet', 'eegnet', 'adfcnn'])
@pytest.mark.parametrize('num_classes', [2, 4])
def test_envelope_receiver_shapes_rng_and_backprop(arch, num_classes):
    model = _build_student(arch, num_classes=num_classes).train()
    cpu_before = torch.get_rng_state().clone()
    head = EnvelopeWCCReceiver(model, arch, classes=num_classes, seed=910007)
    assert torch.equal(cpu_before, torch.get_rng_state())

    x = torch.randn(6, 22, 1000)
    _ = model(x)
    logits, maps = head.take(6)
    assert logits.shape == (6, num_classes)
    assert maps.shape == (6, num_classes, 4)
    assert torch.allclose(logits, maps.mean(dim=-1), atol=1e-6)

    # Verify gradients reach the very first trainable convolutional layer of each student!
    loss = F.cross_entropy(logits, torch.zeros(6, dtype=torch.long))
    loss.backward()
    first_name, first_param = next(
        (n, v) for n, v in model.named_parameters() if v.requires_grad and v.ndim >= 2
    )
    assert first_param.grad is not None, f'Missing grad on {arch}.{first_name}'
    assert float(first_param.grad.abs().sum()) > 0.0
    head.close()


@pytest.mark.parametrize('arch', ['ifnet', 'eegnet', 'adfcnn'])
def test_eval_determinism_and_sample_independence(arch):
    model = _build_student(arch, num_classes=2).eval()
    head = EnvelopeWCCReceiver(model, arch, classes=2, seed=910007).eval()
    x = torch.randn(5, 22, 1000)
    with torch.no_grad():
        _ = model(x)
        z_batch, _ = head.take(5)
        _ = model(x[:1])
        z_single, _ = head.take(1)
    assert torch.allclose(z_batch[:1], z_single, atol=1e-5)
    head.close()


def test_adfcnn_dynamic_branch_split_nondefault_length():
    # Ensure ADFCNN split boundary works dynamically even if samples != 1000 (e.g. 750).
    model = _build_student('adfcnn', num_classes=2, samples=750).eval()
    head = EnvelopeWCCReceiver(model, 'adfcnn', classes=2, seed=910007).eval()
    x = torch.randn(4, 22, 750)
    with torch.no_grad():
        _ = model(x)
        logits, maps = head.take(4)
    assert logits.shape == (4, 2)
    assert maps.shape == (4, 2, 4)
    head.close()


def test_envelope_mechanistic_summary():
    zm = torch.tensor([[2.0, 0.0], [0.0, 1.0], [1.0, 0.2], [0.2, 1.0]])
    ze = torch.tensor([[0.1, 0.5], [2.5, 0.1], [2.5, 0.0], [0.0, 2.5]])
    y = torch.tensor([0, 0, 0, 1])
    out = compute_envelope_mechanistic_summary(zm, ze, y, beta_scale=1.0)
    assert out['dual_rescued'] == 1
    assert out['dual_harmed'] == 0
    assert out['dual_net_rescue'] == 1
    assert 0.0 <= out['ece_dual'] <= 1.0
