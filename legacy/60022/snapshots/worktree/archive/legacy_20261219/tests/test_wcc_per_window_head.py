"""Unit tests for collab.wcc_per_window_head: folding parity across all students & lengths."""
from __future__ import annotations

import pytest
import torch

from collab.all45_nocam_vs_kd import classifier, ensemble_scores
from collab.wcc_per_window_head import (
    PerWindowPack4TeacherProbe,
    PerWindowStudentHead,
    fold_per_window_student,
)
from models.adfcnn.adfcnn import ADFCNN_Net
from models.eegnet.residual_eegnet import ResidualEEGNet
from models.ifnet.ifnet import IFNet


@pytest.mark.parametrize("samples,channels,classes", [(200, 16, 2), (250, 8, 2), (1000, 8, 12), (1000, 22, 4)])
@pytest.mark.parametrize("arch", ["ifnet", "eegnet", "adfcnn"])
@pytest.mark.parametrize("mode", ["pack", "pool"])
def test_student_per_window_exact_folding(samples, channels, classes, arch, mode):
    torch.manual_seed(123)
    if arch == "ifnet":
        patch = 125 if samples == 1000 else 25
        model = IFNet(channels, samples, classes, use_filter_bank=True, patch_size=patch).eval()
        x = torch.randn(6, channels * 2, samples)
    elif arch == "eegnet":
        model = ResidualEEGNet(channels, samples, classes).eval()
        x = torch.randn(6, channels, samples)
    else:
        model = ADFCNN_Net(channels, samples, classes).eval()
        x = torch.randn(6, channels, samples)

    cpu_before = torch.get_rng_state().clone()
    head = PerWindowStudentHead(model, arch, classes, seed=999, input_samples=samples, mode=mode).eval()
    assert torch.equal(cpu_before, torch.get_rng_state()), "Head init must not perturb native RNG"

    with torch.no_grad():
        main_z = model(x)
        aux_z, maps = head.take(len(x))
        assert tuple(maps.shape) == (len(x), classes, 4)
        assert torch.allclose(aux_z, maps.mean(dim=-1), atol=1e-6)
        expected = ensemble_scores(main_z, aux_z, arch, alpha=0.5)

        folded = fold_per_window_student(model, head, arch, alpha=0.5)
        assert sum(v.numel() for v in folded.parameters()) == sum(v.numel() for v in model.parameters())
        assert sum(
            len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks)
            for m in folded.modules()
        ) == 0
        out = folded(x)
        max_diff = float((out - expected).abs().max())
        assert max_diff < 1e-4, f"{arch} {mode} samples={samples} max_diff={max_diff}"
        assert int((out.argmax(1) != expected.argmax(1)).sum()) == 0
    head.close()


def test_teacher_probe_per_window_shapes_and_independence():
    class DummyCBraMod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Identity()

        def forward(self, x):
            return self.backbone(x)

    m = DummyCBraMod()
    probe = PerWindowPack4TeacherProbe(m, "cbramod", num_classes=12, in_channels=8, seed=77)
    # 4 identical-magnitude patches with 90-degree phase flips (+v, +u, -v, -u)
    x = torch.randn(4, 8, 4, 200)
    m(x)
    z, maps = probe.take(4)
    assert tuple(z.shape) == (4, 12)
    assert tuple(maps.shape) == (4, 12, 4)
    # Distinct weights across windows
    assert not torch.allclose(probe.readouts[0].weight, probe.readouts[1].weight)
    probe.close()
