"""Unit tests for Coherence-Gated WCC (CG-WCC) and exact zero-overhead folding."""
from __future__ import annotations

import pytest
import torch

from collab.all45_nocam_vs_kd import classifier as native_classifier, ensemble_scores
from collab.coherence_gated_wcc import (
    CoherenceGatedWCCReceiver,
    coherence_gate_value,
    fold_coherence_gated_wcc,
    temporal_coherence_ratio,
)
from models.adfcnn.adfcnn import ADFCNN_Net
from models.eegnet.residual_eegnet import ResidualEEGNet
from models.ifnet.ifnet import IFNet


def _build_student(arch: str, num_classes: int):
    torch.manual_seed(2026)
    if arch == 'ifnet':
        return IFNet(in_channels=22, samples=1000, num_classes=num_classes, use_filter_bank=False)
    if arch == 'eegnet':
        return ResidualEEGNet(in_channels=22, samples=1000, num_classes=num_classes)
    if arch == 'adfcnn':
        return ADFCNN_Net(in_channels=22, samples=1000, num_classes=num_classes)
    raise ValueError(arch)


def test_temporal_coherence_ratio_extremes():
    # Perfectly constant over time -> rho_DC == 1.0
    const = torch.ones(10, 8, 31) * torch.randn(10, 8, 1)
    assert abs(temporal_coherence_ratio(const) - 1.0) < 1e-5
    # Alternating +1/-1 over even time length -> exact zero mean -> rho_DC == 0.0
    alt = torch.tensor([1.0, -1.0] * 16).view(1, 1, 32).expand(10, 8, 32).clone()
    assert temporal_coherence_ratio(alt) < 1e-5


def test_coherence_gate_monotonicity():
    g_eeg = coherence_gate_value(0.257)
    g_adf = coherence_gate_value(0.277)
    g_mid = coherence_gate_value(0.500)
    g_if4 = coherence_gate_value(0.721)
    g_if2 = coherence_gate_value(0.980)
    assert g_eeg < 0.10
    assert g_adf < 0.12
    assert abs(g_mid - 0.5) < 1e-9
    assert g_if4 > 0.88
    assert g_if2 > 0.99


@pytest.mark.parametrize('arch', ['ifnet', 'eegnet', 'adfcnn'])
def test_init_preserves_rng_and_calibrates_gate(arch):
    model = _build_student(arch, num_classes=2).eval()
    cpu_before = torch.get_rng_state().clone()
    head = CoherenceGatedWCCReceiver(model, arch, seed=910007)
    assert torch.equal(cpu_before, torch.get_rng_state())
    assert not head.gate_calibrated

    x = torch.randn(6, 22, 1000)
    with torch.no_grad():
        _ = model(x)
        feats = head.take_raw_feature(6)
    rho, g = head.set_gate_from_features(feats)
    assert 0.0 <= rho <= 1.0
    assert 0.0 < g < 1.0
    assert head.gate_calibrated
    head.close()


@pytest.mark.parametrize('arch', ['ifnet', 'eegnet', 'adfcnn'])
@pytest.mark.parametrize('num_classes', [2, 4])
@pytest.mark.parametrize('gamma_target', [0.08, 0.50, 0.99])
def test_exact_linear_folding_all_architectures_and_gates(arch, num_classes, gamma_target):
    model = _build_student(arch, num_classes=num_classes)
    head = CoherenceGatedWCCReceiver(model, arch, seed=910007, match_native_max_norm=True)

    with torch.no_grad():
        head.wcc_readout.weight.normal_(0.0, 0.4)
        head.aux_fc.weight.normal_(0.0, 0.5)
        if head.wcc_readout.bias is not None:
            head.wcc_readout.bias.normal_(0.0, 0.2)
            head.aux_fc.bias.normal_(0.0, 0.2)
        head.gamma.fill_(gamma_target)
        head.project_aux_norm()

    if arch == 'ifnet':
        norms = head.aux_fc.weight.norm(p=2, dim=1)
        assert float(norms.max()) <= 0.5 + 1e-5

    model.eval()
    head.eval()
    folded = fold_coherence_gated_wcc(model, head, arch, alpha=0.5)

    assert sum(p.numel() for p in folded.parameters()) == sum(p.numel() for p in model.parameters())
    assert [type(m) for m in folded.modules()] == [type(m) for m in model.modules()]
    hooks = sum(
        len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks)
        for m in folded.modules()
    )
    assert hooks == 0
    assert [(k, tuple(v.shape)) for k, v in folded.state_dict().items()] == [
        (k, tuple(v.shape)) for k, v in model.state_dict().items()
    ]

    x = torch.randn(8, 22, 1000)
    raw = {}
    handles = []
    if arch == 'adfcnn':
        handles = [
            native_classifier(model, arch).register_forward_hook(lambda _m, _i, z: raw.update(main=z.detach().flatten(1))),
            native_classifier(folded, arch).register_forward_hook(lambda _m, _i, z: raw.update(folded=z.detach().flatten(1))),
        ]
    with torch.no_grad():
        main_out = model(x)
        aux_z = head.take(len(x))['comb_logits']
        avg_out = ensemble_scores(main_out, aux_z, arch, alpha=0.5)
        folded_out = folded(x)

        assert float((folded_out - avg_out).abs().max()) < 1e-4
        assert torch.equal(folded_out.argmax(-1), avg_out.argmax(-1))
        if arch == 'adfcnn':
            linear_avg = 0.5 * raw['main'] + 0.5 * aux_z
            assert float((raw['folded'] - linear_avg).abs().max()) < 1e-4
    for h in handles:
        h.remove()
    head.close()
