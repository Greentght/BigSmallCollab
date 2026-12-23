"""Unit tests for WCCBasisReceiver and exact zero-overhead linear folding."""
from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from collab.all45_nocam_vs_kd import classifier as native_classifier, ensemble_scores
from collab.wcc_basis import (
    WCCBasisReceiver,
    adaptive_avg_pool_matrix,
    compute_mechanistic_summary,
    dct_zero_mean_basis,
    default_basis_rank,
    fold_wcc_basis,
    materialize_native_weight,
)
from models.adfcnn.adfcnn import ADFCNN_Net
from models.eegnet.residual_eegnet import ResidualEEGNet
from models.ifnet.ifnet import IFNet


def _build_student(arch: str, num_classes: int):
    torch.manual_seed(1234)
    if arch == 'ifnet':
        return IFNet(in_channels=22, samples=1000, num_classes=num_classes, use_filter_bank=False)
    if arch == 'eegnet':
        return ResidualEEGNet(in_channels=22, samples=1000, num_classes=num_classes)
    if arch == 'adfcnn':
        return ADFCNN_Net(in_channels=22, samples=1000, num_classes=num_classes)
    raise ValueError(arch)


@pytest.mark.parametrize('steps', [8, 31, 69])
def test_adaptive_avg_pool_matrix_exact(steps):
    h0 = adaptive_avg_pool_matrix(steps, 4)
    assert h0.shape == (4, steps)
    x = torch.randn(5, 7, steps)
    lhs = torch.einsum('mt,bdt->bdm', h0, x)
    rhs = F.adaptive_avg_pool1d(x, 4)
    assert torch.allclose(lhs, rhs, atol=1e-6)
    assert torch.allclose(h0.sum(dim=1), torch.ones(4), atol=1e-6)


@pytest.mark.parametrize('steps,rank', [(8, 2), (31, 4), (69, 4)])
def test_dct_zero_mean_orthonormal(steps, rank):
    basis = dct_zero_mean_basis(steps, rank)
    assert basis.shape == (rank, steps)
    assert torch.allclose(basis.mean(dim=1), torch.zeros(rank), atol=1e-6)
    gram = basis @ basis.T
    assert torch.allclose(gram, torch.eye(rank), atol=1e-5)


def test_default_basis_rank():
    assert default_basis_rank(8, max_rank=4) == 2
    assert default_basis_rank(31, max_rank=4) == 4
    assert default_basis_rank(69, max_rank=4) == 4


@pytest.mark.parametrize('arch', ['ifnet', 'eegnet', 'adfcnn'])
def test_init_reduces_to_pure_dc_and_preserves_rng(arch):
    model = _build_student(arch, num_classes=4).eval()
    cpu_before = torch.get_rng_state().clone()
    head = WCCBasisReceiver(model, arch, seed=910007)
    assert torch.equal(cpu_before, torch.get_rng_state())
    assert torch.all(head.ac_u == 0)

    x = torch.randn(4, 22, 1000)
    with torch.no_grad():
        _ = model(x)
        aux_logits, maps = head.take(4)
        w_dc_eff, w_ac_eff = head.effective_components()
        assert float(w_ac_eff.abs().max()) == 0.0
        # Verify aux_logits equals pure DC linear projection.
        head.close()
        head2 = WCCBasisReceiver(model, arch, seed=910007).eval()
        _ = model(x)
        aux2, maps2 = head2.take(4)
        assert torch.allclose(aux_logits, aux2, atol=1e-6)
        assert torch.allclose(maps, maps2, atol=1e-6)
        head2.close()


@pytest.mark.parametrize('arch', ['ifnet', 'eegnet', 'adfcnn'])
@pytest.mark.parametrize('num_classes', [2, 4])
def test_exact_linear_folding_after_training_steps(arch, num_classes):
    model = _build_student(arch, num_classes=num_classes)
    head = WCCBasisReceiver(model, arch, seed=910007, match_native_max_norm=True)

    # Simulate non-trivial trained AC basis + DC weights + max_norm enforcement.
    with torch.no_grad():
        head.dc_weight.normal_(0.0, 0.4)
        head.ac_u.normal_(0.0, 0.3)
        head.ac_v.add_(torch.randn_like(head.ac_v) * 0.1)
        if head.bias is not None:
            head.bias.normal_(0.0, 0.2)
        head.project_norm()

    if arch == 'ifnet':
        w_eff = head.effective_weight()
        norms = w_eff.reshape(num_classes, -1).norm(p=2, dim=1)
        assert float(norms.max()) <= 0.5 + 1e-5

    model.eval()
    head.eval()
    folded = fold_wcc_basis(model, head, arch, alpha=0.5)

    # Structural zero-overhead checks.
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

    # Numerical logit & output equivalence check.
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
        aux_z, _ = head.take(len(x))
        avg_out = ensemble_scores(main_out, aux_z, arch, alpha=0.5)
        folded_out = folded(x)

        assert float((folded_out - avg_out).abs().max()) < 1e-5
        assert torch.equal(folded_out.argmax(-1), avg_out.argmax(-1))
        if arch == 'adfcnn':
            linear_avg = 0.5 * raw['main'] + 0.5 * aux_z
            assert float((raw['folded'] - linear_avg).abs().max()) < 1e-5
    for h in handles:
        h.remove()
    head.close()


@pytest.mark.parametrize('arch', ['ifnet', 'eegnet', 'adfcnn'])
def test_detached_warmup_prealign_isolates_student_and_activates_basis(arch):
    model = _build_student(arch, num_classes=2).train()
    head = WCCBasisReceiver(model, arch, seed=910007)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2)
    x = torch.randn(6, 22, 1000)
    target = torch.randn(6, 2, 4)

    # Step 1: ac_u starts at 0 -> must receive non-zero gradient while student gets ZERO gradient.
    _ = model(x)
    _, maps1 = head.take(6, detach_input=True)
    loss1 = F.mse_loss(maps1, target) + 0.1 * head.ac_regularization()
    loss1.backward()
    assert all(p.grad is None for p in model.parameters())
    assert head.dc_weight.grad is not None and float(head.dc_weight.grad.abs().sum()) > 0
    assert head.ac_u.grad is not None and float(head.ac_u.grad.abs().sum()) > 0
    opt.step()
    opt.zero_grad(set_to_none=True)
    head.project_norm()

    # Step 2: once ac_u is non-zero, ac_v must also receive non-zero gradient cleanly.
    _ = model(x)
    _, maps2 = head.take(6, detach_input=True)
    loss2 = F.mse_loss(maps2, target) + 0.1 * head.ac_regularization()
    loss2.backward()
    assert all(p.grad is None for p in model.parameters())
    assert head.ac_v.grad is not None and float(head.ac_v.grad.abs().sum()) > 0
    head.close()


def test_mechanistic_summary_fields():
    model = _build_student('eegnet', num_classes=2).eval()
    head = WCCBasisReceiver(model, 'eegnet', seed=910007).eval()
    with torch.no_grad():
        head.ac_u.normal_(0.0, 0.05)
    w_main = materialize_native_weight(model, 'eegnet')
    w_dc, w_ac = head.effective_components()
    zm = torch.tensor([[2.0, 0.0], [0.0, 1.0], [1.0, 0.2], [0.2, 1.0]])
    za = torch.tensor([[0.1, 0.5], [2.5, 0.1], [2.5, 0.0], [0.0, 2.5]])
    zf = 0.5 * (zm + za)
    y = torch.tensor([0, 0, 0, 1])
    out = compute_mechanistic_summary(zm, za, zf, y, w_main, w_dc, w_ac)
    assert out['rescued_count'] == 1
    assert out['harmed_count'] == 0
    assert out['net_rescue_count'] == 1
    assert 0.0 <= out['ece_folded'] <= 1.0
    assert 0.0 < out['ac_energy_fraction'] < 1.0
    head.close()
