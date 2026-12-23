"""Unit tests for CBraMod TASTEFUL two-level student alignment."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
             'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'

import numpy as np
import pytest
import torch
from torch import nn

from collab.tasteful_align import (
    CBraModLayerCapture,
    CBraModTASTEFULHead,
    StudentSpatialSaliencyHook,
    StudentTemporalFeatureHead,
    TwoLevelTASTEFULAlignLoss,
    extract_tasteful_saliency,
)
from models.adfcnn.adfcnn import ADFCNN_Net
from models.cbramod.cbramod import CBraMod
from models.eegnet.residual_eegnet import ResidualEEGNet
from models.ifnet.ifnet import IFNet


class _MiniCBraModTeacher(nn.Module):
    def __init__(self, n_ch=22, n_classes=2):
        super().__init__()
        self.backbone = CBraMod(
            in_dim=200, out_dim=200, d_model=200,
            dim_feedforward=800, seq_len=30, n_layer=12, nhead=8,
        )
        self.backbone.proj_out = nn.Identity()
        self.head = nn.Linear(n_ch * 4 * 200, n_classes)

    def forward(self, x):
        h = self.backbone(x)
        return h.flatten(1), self.head(h.flatten(1))


def test_cbramod_hook_and_tasteful_saliency_simplex():
    torch.manual_seed(0)
    teacher = _MiniCBraModTeacher(n_ch=22, n_classes=2).eval()
    capture = CBraModLayerCapture(teacher)
    x = torch.randn(3, 22, 4, 200)
    with torch.no_grad():
        teacher(x)
    feats = capture.take(3)
    assert len(feats) == 12
    assert all(f.shape == (3, 22, 4, 200) and not f.requires_grad for f in feats)

    head = CBraModTASTEFULHead(num_classes=2, in_channels=22, depth=12, kv_dim=200, q_dim=40, num_heads=8, num_prompts=5)
    logits, z_tf, attn_maps = head(feats)
    assert logits.shape == (3, 2)
    assert z_tf.shape == (3, 40)
    assert attn_maps.shape == (12, 3, 8, 5, 22, 4)
    p_ct, p_ch, p_t = extract_tasteful_saliency(attn_maps)
    assert p_ct.shape == (3, 22, 4)
    assert p_ch.shape == (3, 22)
    assert p_t.shape == (3, 4)
    assert torch.allclose(p_ct.sum(dim=(-2, -1)), torch.ones(3), atol=1e-5)
    assert torch.allclose(p_ch.sum(dim=-1), torch.ones(3), atol=1e-5)
    assert torch.allclose(p_t.sum(dim=-1), torch.ones(3), atol=1e-5)
    capture.close()
    assert sum(len(m._forward_pre_hooks) for m in teacher.modules()) == 0


@pytest.mark.parametrize('arch,use_fb', [('eegnet', False), ('ifnet', True), ('ifnet', False), ('adfcnn', False)])
def test_student_two_level_alignment_grads_and_zero_inference_overhead(arch, use_fb):
    torch.manual_seed(1)
    n_ch, samples, batch, classes, d_q = 22, 1000, 4, 2, 40
    if arch == 'eegnet':
        model = ResidualEEGNet(in_channels=n_ch, samples=samples, num_classes=classes)
        x = torch.randn(batch, 1, n_ch, samples)
        spatial_param = model.conv2.weight
    elif arch == 'ifnet':
        model = IFNet(in_channels=n_ch, samples=samples, num_classes=classes, use_filter_bank=use_fb)
        x = torch.randn(batch, n_ch * (2 if use_fb else 1), samples)
        spatial_param = model.stem.sconv.conv.weight
    else:
        model = ADFCNN_Net(in_channels=n_ch, samples=samples, num_classes=classes)
        x = torch.randn(batch, 1, n_ch, samples)
        spatial_param = model.backbone.spatial_1[0].weight

    native_params_before = sum(p.numel() for p in model.parameters())
    cpu_before = torch.get_rng_state().clone()
    spatial_hook = StudentSpatialSaliencyHook(model, arch, n_channels=n_ch, tau_s=1.0)
    aux_head = StudentTemporalFeatureHead(model, arch, target_dim=d_q, seed=12345, target_steps=4, hidden_dim=64, tau_t=1.0)
    assert torch.equal(cpu_before, torch.get_rng_state())

    logits = model(x)
    log_p_ch, p_ch_hat = spatial_hook.take_log_probs(batch)
    log_p_t, p_t_hat, proj = aux_head.take(batch)
    assert p_ch_hat.shape == (batch, n_ch)
    assert p_t_hat.shape == (batch, 4)
    assert proj.shape == (batch, d_q)
    assert torch.allclose(p_ch_hat.sum(-1), torch.ones(batch), atol=1e-5)
    assert torch.allclose(p_t_hat.sum(-1), torch.ones(batch), atol=1e-5)

    if arch == 'adfcnn':
        assert (aux_head._branch1_steps, aux_head._branch2_steps) == (31, 38)

    z_tf = torch.randn(batch, d_q)
    p_ch = torch.softmax(torch.randn(batch, n_ch), dim=-1)
    p_t = torch.softmax(torch.randn(batch, 4), dim=-1)
    gate = torch.rand(batch).clamp(0.2, 1.0)

    crit = TwoLevelTASTEFULAlignLoss(target_mode='real', use_entropy_gate=True)
    loss, diag = crit(proj, log_p_ch, log_p_t, z_tf, p_ch, p_t, gate, 0.5, 0.5, 0.5)
    assert torch.isfinite(loss)
    assert 'space_spearman' in diag

    # Verify spatial gradient reaches the student's first spatial convolution directly.
    model.zero_grad(set_to_none=True)
    loss_space_only, _ = crit(proj, log_p_ch, log_p_t, z_tf, p_ch, p_t, gate, 0.0, 0.5, 0.0, compute_diagnostics=False)
    loss_space_only.backward(retain_graph=True)
    assert spatial_param.grad is not None and float(spatial_param.grad.abs().sum()) > 0.0

    # Verify full alignment loss backpropagates cleanly into both student and aux head.
    model.zero_grad(set_to_none=True)
    aux_head.zero_grad(set_to_none=True)
    loss.backward()
    assert spatial_param.grad is not None and float(spatial_param.grad.abs().sum()) > 0.0
    assert aux_head.temporal_scorer.weight.grad is not None
    assert aux_head.projector[0].weight.grad is not None

    spatial_hook.close()
    aux_head.close()
    assert sum(p.numel() for p in model.parameters()) == native_params_before
    assert sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules()) == 0


def test_uniform_and_shuffled_control_modes():
    torch.manual_seed(2)
    b, c, d_q = 6, 22, 40
    proj = torch.randn(b, d_q)
    log_ch = torch.log_softmax(torch.randn(b, c), dim=-1)
    log_t = torch.log_softmax(torch.randn(b, 4), dim=-1)
    z_tf = proj.clone()  # perfectly aligned with real z_tf
    p_ch = log_ch.exp().clone()
    p_t = log_t.exp().clone()
    gate = torch.full((b,), 0.8)

    real_loss, real_diag = TwoLevelTASTEFULAlignLoss('real', True)(proj, log_ch, log_t, z_tf, p_ch, p_t, gate, 0.5, 0.5, 0.5)
    shuf_loss, shuf_diag = TwoLevelTASTEFULAlignLoss('shuffled', True)(proj, log_ch, log_t, z_tf, p_ch, p_t, gate, 0.5, 0.5, 0.5)
    unif_loss, unif_diag = TwoLevelTASTEFULAlignLoss('uniform', True)(proj, log_ch, log_t, z_tf, p_ch, p_t, gate, 0.0, 0.5, 0.5)

    assert float(real_loss) < 1e-4
    assert float(shuf_loss) > 0.5
    assert float(unif_loss) > 0.1
    assert np.isclose(unif_diag['mean_gate'], 1.0)
    assert real_diag['real_feat_cos'] > 0.999 and shuf_diag['real_feat_cos'] > 0.999
