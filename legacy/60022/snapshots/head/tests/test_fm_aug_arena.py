"""Unit tests for the 3-route Large-Model Augmentation Arena."""
from __future__ import annotations

import pytest
import torch

from collab.fm_aug_arena import (
    _smooth_patch_blend_mask,
    fft_resample_1d,
    gather_selected_view,
    make_paired_mixup,
    preserve_bn_running_stats,
    sample_route1_pool,
    select_route1_indices,
)
from models.adfcnn.adfcnn import ADFCNN_Net
from models.eegnet.residual_eegnet import ResidualEEGNet
from models.ifnet.ifnet import IFNet


def test_fft_resample_roundtrip_preserves_low_frequency_signal():
    t = torch.arange(1000, dtype=torch.float32) / 250.0
    x = (torch.sin(2 * torch.pi * 10.0 * t) + 0.5 * torch.cos(2 * torch.pi * 22.0 * t)).view(1, 1, 1000)
    x_200 = fft_resample_1d(x, 800)
    x_back = fft_resample_1d(x_200, 1000)
    assert x_200.shape == (1, 1, 800)
    assert x_back.shape == (1, 1, 1000)
    assert torch.allclose(x, x_back, atol=1e-4)


def test_route1_fm_hard_selection_respects_safety_set():
    # Candidate 0: unsafe (KL=5.0) & huge CE=9.0 -> MUST be rejected by fm_hard, picked by blind_hard!
    # Candidate 1: safe (KL=0.1) & medium CE=2.0 -> MUST be picked by fm_hard!
    # Candidate 2: safe (KL=0.2) & tiny CE=0.3
    # Candidate 3: unsafe (KL=4.0) & tiny CE=0.1
    ce = torch.tensor([[9.0, 2.0, 0.3, 0.1]])
    kl = torch.tensor([[5.0, 0.1, 0.2, 4.0]])
    idx_fm, _ = select_route1_indices(ce, kl, mode='fm_hard', safe_fraction=0.5)
    idx_blind, _ = select_route1_indices(ce, kl, mode='blind_hard')
    assert int(idx_fm[0]) == 1
    assert int(idx_blind[0]) == 0


def test_route1_pool_and_gather_shapes():
    gen = torch.Generator().manual_seed(0)
    xt = torch.randn(4, 22, 4, 200)
    xs = torch.randn(4, 22, 1000)
    t_pool, s_pool = sample_route1_pool(xt, xs, num_candidates=8, generator=gen)
    assert len(t_pool) == 8 and len(s_pool) == 8
    idx = torch.tensor([0, 3, 5, 7])
    picked = gather_selected_view(s_pool, idx)
    assert picked.shape == xs.shape
    assert torch.equal(picked[2], s_pool[5][2])


def test_smooth_patch_blend_mask_bounds():
    mask = torch.tensor([[[1, 0, 1, 0], [0, 0, 0, 1]]])  # [1, 2, 4]
    blend = _smooth_patch_blend_mask(mask, patch_len=250, taper_samples=12)
    assert blend.shape == (1, 2, 1000)
    assert float(blend.min()) >= 0.0 and float(blend.max()) <= 1.0
    # Interior of masked patch 0 is 1.0, interior of unmasked patch 1 is 0.0
    assert abs(float(blend[0, 0, 125]) - 1.0) < 1e-5
    assert abs(float(blend[0, 0, 375])) < 1e-5


def test_paired_mixup_consistency():
    gen = torch.Generator().manual_seed(42)
    xs = torch.randn(6, 22, 1000)
    xt = torch.randn(6, 22, 4, 200)
    y = torch.tensor([0, 1, 0, 1, 0, 1])
    xs_m, xt_m, y_p, lam = make_paired_mixup(xs, y, xt, alpha=0.4, generator=gen)
    assert xs_m.shape == xs.shape and xt_m.shape == xt.shape
    assert y_p.shape == y.shape and lam.shape == (6,)
    assert float(lam.min()) >= 0.0 and float(lam.max()) <= 1.0


@pytest.mark.parametrize('arch', ['ifnet', 'eegnet', 'adfcnn'])
def test_all_students_zero_hook_bn_safe(arch):
    torch.manual_seed(0)
    model = {
        'ifnet': IFNet(in_channels=22, samples=1000, num_classes=2, use_filter_bank=False),
        'eegnet': ResidualEEGNet(in_channels=22, samples=1000, num_classes=2),
        'adfcnn': ADFCNN_Net(in_channels=22, samples=1000, num_classes=2),
    }[arch].train()
    x = torch.randn(6, 22, 1000)
    _ = model(x)
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    before = [(m.running_mean.clone(), m.running_var.clone()) for m in bns]
    with preserve_bn_running_stats(model):
        out = model(x * 0.5)
    for m, (rm, rv) in zip(bns, before):
        assert torch.equal(m.running_mean, rm)
        assert torch.equal(m.running_var, rv)
    out.sum().backward()
