"""Unit checks for the isolated shared-base/residual WCC implementation."""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from collab.unified_pack4_probe import UnifiedPack4TeacherProbe
from collab.wcc_class_weighted_kd import ClassWeightedWindowClassCAMKDLoss
from collab.wcc_per_window_head import PerWindowPack4TeacherProbe, PerWindowStudentHead
from collab.wcc_shared_residual import (
    DisjointSharedStudentHead,
    PooledSharedStudentHead,
    SharedResidualPack4TeacherProbe,
    SharedResidualStudentHead,
    fold_shared_residual_student,
)
from experiments.bidir import wcc_stage1_shared_residual_protocol as stage1_protocol


ROOT = Path(__file__).resolve().parents[1]


def _student(name):
    if name == "ifnet":
        from models.ifnet.ifnet import IFNet
        return IFNet(4, 500, 3, patch_size=125).eval(), torch.randn(3, 4, 500)
    if name == "eegnet":
        from models.eegnet.residual_eegnet import ResidualEEGNet
        return ResidualEEGNet(4, 500, 3).eval(), torch.randn(3, 4, 500)
    from models.adfcnn.adfcnn import ADFCNN_Net
    return ADFCNN_Net(4, 250, 3).eval(), torch.randn(3, 4, 250)


@pytest.mark.parametrize("architecture", ["ifnet", "eegnet", "adfcnn"])
def test_student_zero_init_matches_disjoint_shared_and_preserves_rng(architecture):
    model, x = _student(architecture)
    before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state().clone() if torch.cuda.is_available() else None
    shared = DisjointSharedStudentHead(model, architecture, 3, 127, x.shape[-1])
    residual = SharedResidualStudentHead(model, architecture, 3, 127, x.shape[-1])
    assert torch.equal(before, torch.get_rng_state())
    if cuda_before is not None:
        assert torch.equal(cuda_before, torch.cuda.get_rng_state())
    with torch.no_grad():
        model(x)
        _, want = shared.take(len(x))
        model(x)
        _, got = residual.take(len(x))
    assert torch.equal(got, want)
    assert torch.count_nonzero(torch.cat([p.flatten() for p in residual.residuals.parameters()])) == 0
    shared.close()
    residual.close()


@pytest.mark.parametrize("architecture", ["ifnet", "eegnet", "adfcnn"])
@pytest.mark.parametrize("trained", [False, True])
def test_student_fold_is_zero_overhead_and_matches_logits(architecture, trained):
    torch.manual_seed(19)
    model, x = _student(architecture)
    if trained:
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        y = torch.tensor([0, 1, 2])
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(model(x), y).backward()
        optimizer.step()
        model.eval()
    head = SharedResidualStudentHead(model, architecture, 3, 127, x.shape[-1])
    # Nonzero residuals exercise the full algebra rather than only the zero-init path.
    with torch.no_grad():
        for layer in head.residuals:
            layer.weight.normal_(0, 0.005)
            layer.bias.normal_(0, 0.005)
    with torch.no_grad():
        native = model(x)
        aux, _ = head.take(len(x))
        expected = 0.5 * native + 0.5 * aux
        if architecture == "adfcnn":
            expected = F.log_softmax(expected, dim=1)
    folded = fold_shared_residual_student(model, head, architecture, alpha=0.5)
    with torch.no_grad():
        got = folded(x)
    max_diff = float((got - expected).abs().max())
    assert max_diff < 1e-5
    assert torch.equal(got.argmax(1), expected.argmax(1))
    assert sum(p.numel() for p in folded.parameters()) == sum(p.numel() for p in model.parameters())
    assert sum(len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks)
               for m in folded.modules()) == 0
    assert [(type(m), tuple(m.weight.shape) if hasattr(m, "weight") else None)
            for m in model.modules() if isinstance(m, (nn.Linear, nn.Conv2d))] == [
        (type(m), tuple(m.weight.shape) if hasattr(m, "weight") else None)
        for m in folded.modules() if isinstance(m, (nn.Linear, nn.Conv2d))
    ]
    head.close()


@pytest.mark.parametrize("architecture", ["ifnet", "eegnet", "adfcnn"])
@pytest.mark.parametrize("head_type", ["disjoint", "pooled"])
def test_shared_w_controls_fold_exactly(architecture, head_type):
    torch.manual_seed(37)
    model, x = _student(architecture)
    cls = PooledSharedStudentHead if head_type == "pooled" else DisjointSharedStudentHead
    head = cls(model, architecture, 3, 83, x.shape[-1])
    with torch.no_grad():
        native = model(x)
        aux, _maps = head.take(len(x))
        expected = 0.5 * native + 0.5 * aux
        if architecture == "adfcnn":
            expected = F.log_softmax(expected, dim=1)
    folded = fold_shared_residual_student(model, head, architecture)
    with torch.no_grad():
        actual = folded(x)
    assert float((actual - expected).abs().max()) < 1e-5
    assert torch.equal(actual.argmax(1), expected.argmax(1))
    head.close()


@pytest.mark.parametrize("architecture", ["ifnet", "eegnet", "adfcnn"])
def test_residual_regularizer_gradients_only_residual_weights(architecture):
    model, x = _student(architecture)
    head = SharedResidualStudentHead(model, architecture, 3, 127, x.shape[-1])
    head.residual_reg_loss().backward()
    assert head.shared.weight.grad is None
    assert head.shared.bias.grad is None
    assert all(layer.weight.grad is not None for layer in head.residuals)
    assert all(layer.bias.grad is None for layer in head.residuals)
    head.close()


class _Teacher(nn.Module):
    def __init__(self, architecture, channels=2, dim=7):
        super().__init__()
        self.backbone = nn.Identity()
        self.fc_norm = nn.Identity()
        self.transformer = nn.Identity()
        self.encoder = nn.Identity()
        self.clshead = SimpleNamespace(in_features=dim)
        self.architecture = architecture

    def forward(self, x):
        return self.__getattr__({
            "cbramod": "backbone", "labram": "fc_norm",
            "mirepnet": "transformer", "neurogpt": "encoder",
        }[self.architecture])(x)


@pytest.mark.parametrize("architecture", ["cbramod", "labram", "mirepnet", "neurogpt"])
def test_teacher_zero_residual_matches_unified_for_all_architectures(architecture):
    teacher = _Teacher(architecture)
    seed = 512
    before = torch.get_rng_state().clone()
    seq_tokens = {"mirepnet": 61, "neurogpt": 54}.get(architecture)
    shared = UnifiedPack4TeacherProbe(
        teacher, architecture, 3, 2, seed, target_steps=4, seq_tokens=seq_tokens,
    )
    residual = SharedResidualPack4TeacherProbe(
        teacher, architecture, 3, 2, seed, target_steps=4, seq_tokens=seq_tokens,
    )
    per_window = PerWindowPack4TeacherProbe(
        teacher, architecture, 3, 2, seed + 1, target_steps=4, seq_tokens=seq_tokens,
    )
    assert torch.equal(before, torch.get_rng_state())
    if architecture == "cbramod":
        x = torch.randn(2, 2, 4, 200)
    elif architecture == "labram":
        # LaBraM receives CLS followed by four channel-major patch tokens.
        x = torch.randn(2, 1 + 2 * 4, 200)
    elif architecture == "mirepnet":
        x = torch.randn(2, seq_tokens, teacher.clshead.in_features)
    else:
        # NeuroGPT exposes two 27-token chunks per trial.
        x = torch.randn(2 * 2, 27, 40)
    assert residual.shared.in_features == shared.readout.in_features
    assert all(layer.in_features == shared.readout.in_features for layer in residual.residuals)
    assert per_window.win_dim == shared.readout.in_features
    assert all(layer.in_features == shared.readout.in_features for layer in per_window.readouts)
    assert torch.equal(residual.shared.weight, shared.readout.weight)
    assert torch.equal(residual.shared.bias, shared.readout.bias)
    assert all(torch.count_nonzero(layer.weight) == 0 for layer in residual.residuals)
    assert all(torch.count_nonzero(layer.bias) == 0 for layer in residual.residuals)
    with torch.no_grad():
        teacher(x)
        want, want_maps = shared.take(2)
        teacher(x)
        got, got_maps = residual.take(2)
    torch.testing.assert_close(got, want, atol=1e-6, rtol=0)
    torch.testing.assert_close(got_maps, want_maps, atol=1e-6, rtol=0)

    # A shared base plus an unconstrained per-window residual can represent
    # each independent PerWindowPack4TeacherProbe readout exactly.
    with torch.no_grad():
        for base, residual_layer, independent in zip(
            [residual.shared] * residual.target_steps, residual.residuals, per_window.readouts,
        ):
            residual_layer.weight.copy_(independent.weight - base.weight)
            residual_layer.bias.copy_(independent.bias - base.bias)
        teacher(x)
        want, want_maps = per_window.take(2)
        teacher(x)
        got, got_maps = residual.take(2)
    torch.testing.assert_close(got, want, atol=1e-6, rtol=0)
    torch.testing.assert_close(got_maps, want_maps, atol=1e-6, rtol=0)
    shared.close()
    residual.close()
    per_window.close()


def test_p300_sample_weights_are_applied_to_shared_residual_kd_loss():
    torch.manual_seed(29)
    model, x = _student("eegnet")
    sample_weight = torch.tensor([0.5, 1.0, 1.5])
    criterion = ClassWeightedWindowClassCAMKDLoss(temperature=4, target_steps=4, use_entropy_gate=True)
    teacher = torch.randn(3, 3, 4)
    heads = [
        PooledSharedStudentHead(model, "eegnet", 3, 7, x.shape[-1]),
        PerWindowStudentHead(model, "eegnet", 3, 7, input_samples=x.shape[-1], mode="pack"),
        SharedResidualStudentHead(model, "eegnet", 3, 7, x.shape[-1]),
    ]
    for head in heads:
        model(x)
        _trial, maps = head.take(len(x))
        weighted, _ = criterion(teacher, maps, sample_weight=sample_weight)
        unweighted, _ = criterion(teacher, maps)
        assert torch.isfinite(weighted)
        assert not torch.equal(weighted, unweighted)
        weighted.backward()
        assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                   for parameter in head.parameters())
        head.close()


def test_stage1_folding_gate_records_float32_near_tie_prediction_flip():
    avg_z = np.asarray([[1.0, 0.999999, -0.25]], dtype=np.float64)
    folded_z = np.asarray([[0.999999, 1.0, -0.25]], dtype=np.float64)
    folding = stage1_protocol.make_folding_record(
        folded_z, avg_z, max_abs_native_output_diff=1e-6,
        extra_parameters=0, extra_inference_flops=0, hooks=0,
        same_native_module_types=True, same_native_parameter_shapes=True,
    )
    assert folding["differing_predictions"] == 1
    assert folding["non_tie_differing_predictions"] == 0
    assert folding["tie_flipped_predictions"] == 1
    assert folding["max_tie_flip_margin"] == pytest.approx(1e-6)
    assert stage1_protocol.folding_gate_errors(folding, allow_legacy_zero_disagreements=False) == []


def test_stage1_folding_gate_rejects_a_non_tie_disagreement():
    counts = stage1_protocol.classify_folding_disagreements(
        np.asarray([3e-4]), diff=1e-6, output_diff=1e-6,
    )
    assert counts["non_tie_differing_predictions"] == 1
    assert counts["tie_flipped_predictions"] == 0
    folding = {
        "max_abs_logit_diff": 1e-6,
        "max_abs_native_output_diff": 1e-6,
        "differing_predictions": 1,
        **counts,
        "extra_parameters": 0,
        "extra_inference_flops": 0,
        "hooks": 0,
        "same_native_module_types": True,
        "same_native_parameter_shapes": True,
    }
    assert "non-tie argmax differences are present" in stage1_protocol.folding_gate_errors(folding)


def test_stage1_report_accepts_only_legacy_strict_zero_difference_records():
    legacy = {
        "max_abs_logit_diff": 1e-6,
        "max_abs_native_output_diff": 1e-6,
        "differing_predictions": 0,
        "extra_parameters": 0,
        "extra_inference_flops": 0,
        "hooks": 0,
        "same_native_module_types": True,
        "same_native_parameter_shapes": True,
    }
    assert stage1_protocol.folding_gate_errors(legacy) == []
    legacy["differing_predictions"] = 1
    assert stage1_protocol.folding_gate_errors(legacy)


def test_calibration_runner_never_names_outer_test_arrays():
    paths = [
        ROOT / "experiments/bidir/wcc_stage1_shared_residual_protocol.py",
        ROOT / "experiments/bidir/run_wcc_stage1_shared_residual.py",
    ]
    forbidden = {"x_test_raw", "y_test"}
    for path in paths:
        if not path.exists():
            continue
        tree = ast.parse(path.read_text())
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        subscripts = {
            node.slice.value for node in ast.walk(tree)
            if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        }
        assert not (forbidden & names)
        assert not (forbidden & subscripts)
