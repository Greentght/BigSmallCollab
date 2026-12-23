"""Unit tests for Kendall learnable uncertainty and GradNorm auto-balanced WCC."""
from __future__ import annotations

import torch

from diagnostics.wcc_learnable_kdw_experiment import (
    backward_decoupled_head_kd,
    compute_gradnorm_auto_weight,
)


def test_gradnorm_auto_weight_balances_backbone_gradients():
    torch.manual_seed(42)
    backbone = torch.nn.Linear(8, 4, bias=False)
    main_head = torch.nn.Linear(4, 2)
    aux_head = torch.nn.Linear(4, 2)

    x = torch.randn(6, 8)
    feat = backbone(x)
    main_ce = main_head(feat).pow(2).mean()
    # Make KD gradient 4x larger than CE gradient
    kd = (aux_head(feat).pow(2).mean()) * 10.0

    w_auto, n_ce, n_kd = compute_gradnorm_auto_weight(main_ce, kd, list(backbone.parameters()))
    assert 0.0 < w_auto < 1.0
    # Effective KD gradient norm `w_auto * n_kd` must equal `(n_ce * n_kd) / (n_ce + n_kd) < n_ce`
    assert w_auto * n_kd < n_ce + 1e-6
    assert abs(w_auto - (n_ce / (n_ce + n_kd + 1e-8))) < 1e-7


def test_decoupled_head_backward_exact_gradients():
    torch.manual_seed(7)
    backbone = torch.nn.Linear(6, 4)
    main_head = torch.nn.Linear(4, 2)
    aux_head = torch.nn.Linear(4, 2)

    x = torch.randn(5, 6)
    feat = backbone(x)
    main_ce = main_head(feat).sum()
    kd = (aux_head(feat) ** 2).sum()

    w_back = 0.20
    w_head = 1.00

    # Reference gradients computed separately
    g_back_ref = torch.autograd.grad(main_ce + w_back * kd, list(backbone.parameters()), retain_graph=True)
    g_main_ref = torch.autograd.grad(main_ce, list(main_head.parameters()), retain_graph=True)
    g_aux_ref = torch.autograd.grad(w_head * kd, list(aux_head.parameters()), retain_graph=True)

    for m in (backbone, main_head, aux_head):
        m.zero_grad()

    backward_decoupled_head_kd(
        main_ce=main_ce,
        kd=kd,
        backbone_weight=w_back,
        head_weight=w_head,
        head_params=list(aux_head.parameters()),
    )

    for p_actual, g_expected in zip(backbone.parameters(), g_back_ref):
        torch.testing.assert_close(p_actual.grad, g_expected, rtol=1e-6, atol=1e-6)
    for p_actual, g_expected in zip(main_head.parameters(), g_main_ref):
        torch.testing.assert_close(p_actual.grad, g_expected, rtol=1e-6, atol=1e-6)
    for p_actual, g_expected in zip(aux_head.parameters(), g_aux_ref):
        torch.testing.assert_close(p_actual.grad, g_expected, rtol=1e-6, atol=1e-6)
