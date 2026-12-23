"""Unit tests for 100% architecture-agnostic NeuroTF-KD."""
from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from collab.neuro_tf_kd import (
    apply_spectral_band_surrogate,
    apply_zero_phase_bandpass_rms_matched,
    build_smooth_window_masks,
    compute_neuro_tf_kd_loss,
    make_neuro_views,
    preserve_bn_running_stats,
    sample_shared_phases,
)
from models.adfcnn.adfcnn import ADFCNN_Net
from models.eegnet.residual_eegnet import ResidualEEGNet
from models.ifnet.ifnet import IFNet


def _build_student(arch: str, num_classes: int = 2):
    torch.manual_seed(42)
    if arch == 'ifnet':
        return IFNet(in_channels=22, samples=1000, num_classes=num_classes, use_filter_bank=False)
    if arch == 'eegnet':
        return ResidualEEGNet(in_channels=22, samples=1000, num_classes=num_classes)
    if arch == 'adfcnn':
        return ADFCNN_Net(in_channels=22, samples=1000, num_classes=num_classes)
    raise ValueError(arch)


def test_multivariate_surrogate_preserves_psd_energy_and_spatial_covariance():
    gen = torch.Generator().manual_seed(123)
    x = torch.randn(4, 22, 1000, generator=gen)
    surr = apply_spectral_band_surrogate(x, duration_sec=4.0, keep_band_hz=None, generator=gen)
    assert surr.shape == x.shape

    # Parseval exact: per-channel amplitude spectrum identical
    amp_orig = torch.fft.rfft(x, dim=-1).abs()
    amp_surr = torch.fft.rfft(surr, dim=-1).abs()
    assert torch.allclose(amp_orig, amp_surr, atol=1e-4, rtol=1e-4)

    # Prichard-Theiler exact: cross-channel spatial covariance preserved!
    cov_orig = torch.einsum('bct,bdt->bcd', x, x) / x.shape[-1]
    cov_surr = torch.einsum('bct,bdt->bcd', surr, surr) / surr.shape[-1]
    assert torch.allclose(cov_orig, cov_surr, atol=1e-3, rtol=1e-3)


def test_band_surrogate_preserves_exact_target_band_and_randomizes_outside():
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(3, 8, 1000, generator=gen)
    x_ind = apply_spectral_band_surrogate(x, duration_sec=4.0, keep_band_hz=(8.0, 30.0), generator=gen)
    xf_orig = torch.fft.rfft(x, dim=-1)
    xf_ind = torch.fft.rfft(x_ind, dim=-1)
    freqs = torch.arange(xf_orig.shape[-1], dtype=torch.float32) / 4.0
    in_band = (freqs >= 8.0) & (freqs <= 30.0)
    out_band = (freqs > 0.0) & (freqs < 8.0)
    assert torch.allclose(xf_orig[:, :, in_band], xf_ind[:, :, in_band], atol=1e-5)
    assert float((xf_orig[:, :, out_band] - xf_ind[:, :, out_band]).abs().mean()) > 1.0


def test_smooth_window_masks_partition_unity():
    for length in (800, 1000):
        masks = build_smooth_window_masks(length, num_windows=4)
        assert masks.shape == (4, length)
        assert torch.allclose(masks.sum(dim=0), torch.ones(length), atol=1e-6)
        assert float(masks.min()) >= 0.0 and float(masks.max()) <= 1.0


def test_teacher_student_cross_rate_alignment():
    gen = torch.Generator().manual_seed(99)
    xt = torch.randn(4, 22, 4, 200)  # 200 Hz CBraMod layout
    xs = torch.randn(4, 22, 1000)    # 250 Hz student layout
    t_views, s_views = make_neuro_views(xt, xs, generator=gen)
    assert t_views['induced'].shape == xt.shape
    assert s_views['induced'].shape == xs.shape
    assert len(t_views['windows']) == 4 and len(s_views['windows']) == 4
    assert all(v.shape == xt.shape for v in t_views['windows'])
    assert all(v.shape == xs.shape for v in s_views['windows'])


def test_zero_phase_bandpass_rms_matched():
    x = torch.randn(4, 22, 1000)
    bp = apply_zero_phase_bandpass_rms_matched(x, (8.0, 30.0))
    assert bp.shape == x.shape
    rms_orig = x.pow(2).mean(dim=-1).sqrt()
    rms_bp = bp.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms_orig, rms_bp, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize('arch', ['ifnet', 'eegnet', 'adfcnn'])
def test_bn_preservation_and_identical_blackbox_backprop(arch):
    model = _build_student(arch, num_classes=2).train()
    x = torch.randn(6, 22, 1000)
    # Warm up BN stats on broadband once
    _ = model(x)
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    before = [(m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone()) for m in bns]

    gen = torch.Generator().manual_seed(55)
    _, s_views = make_neuro_views(x, x, generator=gen)
    with preserve_bn_running_stats(model):
        s_ind = model(s_views['induced'])
        s_evk = model(s_views['evoked'])
        s_wins = [model(v) for v in s_views['windows']]

    for m, (rm, rv, nbt) in zip(bns, before):
        assert torch.equal(m.running_mean, rm)
        assert torch.equal(m.running_var, rv)
        assert torch.equal(m.num_batches_tracked, nbt)

    # Identical black-box loss works cleanly across ALL 3 architectures with zero hooks
    s_broad = model(x)
    t_dummy = torch.randn_like(s_broad)
    loss, diag = compute_neuro_tf_kd_loss(
        t_broad=t_dummy, s_broad=s_broad,
        t_ind=t_dummy, s_ind=s_ind,
        t_evk=t_dummy, s_evk=s_evk,
        t_wins=[t_dummy] * 4, s_wins=s_wins,
    )
    loss.backward()
    first_param = next(v for v in model.parameters() if v.requires_grad and v.ndim >= 2)
    assert first_param.grad is not None and float(first_param.grad.abs().sum()) > 0.0
    assert 'loss_broad' in diag and 'loss_spec' in diag and 'loss_temp' in diag
