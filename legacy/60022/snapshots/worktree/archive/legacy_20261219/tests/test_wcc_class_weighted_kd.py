"""Unit tests for collab.wcc_class_weighted_kd (parity when unweighted + exact class weighting)."""
from __future__ import annotations

import torch
import pytest

from collab.direct_fc_kd import DirectFCKDLoss
from collab.window_class_cam_kd import WindowClassCAMKDLoss
from collab.wcc_class_weighted_kd import (
    ClassWeightedDirectFCKDLoss,
    ClassWeightedWindowClassCAMKDLoss,
)


def test_unweighted_exact_parity():
    torch.manual_seed(42)
    t_maps = torch.randn(16, 4, 4)
    s_maps = torch.randn(16, 4, 12, requires_grad=True)
    s_maps_ref = s_maps.detach().clone().requires_grad_(True)

    ref_wcc = WindowClassCAMKDLoss(temperature=4.0, target_steps=4, use_entropy_gate=True)
    new_wcc = ClassWeightedWindowClassCAMKDLoss(temperature=4.0, target_steps=4, use_entropy_gate=True)

    loss_ref, diag_ref = ref_wcc(t_maps, s_maps_ref, compute_diagnostics=True)
    loss_new, diag_new = new_wcc(t_maps, s_maps, compute_diagnostics=True, sample_weight=None)
    assert float((loss_ref - loss_new).abs()) == 0.0
    loss_ref.backward()
    loss_new.backward()
    assert float((s_maps_ref.grad - s_maps.grad).abs().max()) == 0.0
    for k in ("real_loss", "shuffled_loss", "mean_gate", "teacher_win_entropy", "student_win_entropy"):
        assert diag_ref[k] == diag_new[k]

    t_logits = torch.randn(16, 2)
    s_logits = torch.randn(16, 2, requires_grad=True)
    s_logits_ref = s_logits.detach().clone().requires_grad_(True)
    ref_direct = DirectFCKDLoss(temperature=4.0, use_entropy_gate=True)
    new_direct = ClassWeightedDirectFCKDLoss(temperature=4.0, use_entropy_gate=True)
    l_ref, _ = ref_direct(s_logits_ref, t_logits)
    l_new, _ = new_direct(s_logits, t_logits, sample_weight=None)
    assert float((l_ref - l_new).abs()) == 0.0
    l_ref.backward()
    l_new.backward()
    assert float((s_logits_ref.grad - s_logits.grad).abs().max()) == 0.0


def test_class_weight_rebalances_imbalanced_batch():
    # 1 Target (y=0) + 5 NonTarget (y=1) with identical confidence magnitude
    t_maps = torch.zeros(6, 2, 4)
    t_maps[0, 0, :] = 4.0
    t_maps[0, 1, :] = -4.0
    t_maps[1:, 0, :] = -4.0
    t_maps[1:, 1, :] = 4.0
    y = torch.tensor([0, 1, 1, 1, 1, 1])
    cw = torch.tensor([3.0, 0.6])  # exact 5:1 inverse-frequency weights

    # Constant student logit shift [b0, b1]: with balanced 5:1 weights, optimal bias is symmetric (b0 == b1)
    bias = torch.zeros(2, requires_grad=True)
    s_maps = bias.view(1, 2, 1).expand(6, 2, 4)
    crit = ClassWeightedWindowClassCAMKDLoss(temperature=4.0, target_steps=4, use_entropy_gate=True)
    loss, _ = crit(t_maps, s_maps, sample_weight=cw[y])
    loss.backward()
    assert abs(float(bias.grad[0] - bias.grad[1])) < 1e-5

    # Without class weights, gradient strongly pushes toward majority NonTarget (class 1)
    bias_unw = torch.zeros(2, requires_grad=True)
    s_maps_unw = bias_unw.view(1, 2, 1).expand(6, 2, 4)
    loss_unw, _ = crit(t_maps, s_maps_unw, sample_weight=None)
    loss_unw.backward()
    assert float(bias_unw.grad[1]) < float(bias_unw.grad[0]) - 0.1

    # DirectFCKDLoss also stays symmetric under exact 5:1 class weights
    b_dir = torch.zeros(2, requires_grad=True)
    s_dir = b_dir.view(1, 2).expand(6, 2)
    crit_dir = ClassWeightedDirectFCKDLoss(temperature=4.0, use_entropy_gate=True)
    ld, _ = crit_dir(s_dir, t_maps[:, :, 0], sample_weight=cw[y])
    ld.backward()
    assert abs(float(b_dir.grad[0] - b_dir.grad[1])) < 1e-5


def test_invalid_sample_weight_rejected():
    crit = ClassWeightedWindowClassCAMKDLoss()
    with pytest.raises(ValueError):
        crit(torch.randn(4, 2, 4), torch.randn(4, 2, 4), sample_weight=torch.ones(3))
    with pytest.raises(ValueError):
        crit(torch.randn(4, 2, 4), torch.randn(4, 2, 4), sample_weight=torch.tensor([1., -1., 1., 1.]))
