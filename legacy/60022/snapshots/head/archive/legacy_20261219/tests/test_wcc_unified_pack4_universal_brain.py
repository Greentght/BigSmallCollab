"""Unit tests for Universal Brain UnifiedPack4 probe, epoch mapping, protocol YAML, and GPU eligibility."""
from __future__ import annotations

import torch
from torch import nn

from collab.unified_pack4_probe import UnifiedPack4TeacherProbe
from experiments.bidir import dispatch_wcc_unified_pack4_universal_brain as dispatch
from experiments.bidir import wcc_unified_pack4_universal_brain_protocol as proto


class _MockUBMEncoder(nn.Module):
    def __init__(self, channels: int, patches: int = 8, emb_dim: int = 16, bf16: bool = False):
        super().__init__()
        self.channels = channels
        self.patches = patches
        self.emb_dim = emb_dim
        self.bf16 = bf16
        self.proj = nn.Linear(1, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, P] -> build channel-major [B, C, P, D] flattened to [B, C*P, D]
        out = self.proj(x.unsqueeze(-1)).reshape(x.shape[0], self.channels * self.patches, self.emb_dim)
        return out.bfloat16() if self.bf16 else out


class _MockUBMClassifier(nn.Module):
    def __init__(self, channels: int, patches: int = 8, emb_dim: int = 16, num_classes: int = 2, bf16: bool = False):
        super().__init__()
        self.emb_dim = emb_dim
        self.encoder = _MockUBMEncoder(channels, patches, emb_dim, bf16=bf16)
        self.head = nn.Linear(emb_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        toks = self.encoder(x)
        return self.head(toks.float().mean(dim=1))


def test_ubm_probe_axis_order_bf16_detachment_and_rng_isolation():
    b, c, p_len, d, k = 3, 5, 8, 16, 4
    teacher = _MockUBMClassifier(c, p_len, d, k, bf16=True)
    cpu_before = torch.get_rng_state().clone()
    probe = UnifiedPack4TeacherProbe(teacher, "universal_brain", k, c, seed=12345, target_steps=4, seq_tokens=p_len)
    assert torch.equal(cpu_before, torch.get_rng_state())
    assert probe.win_dim == 2 * c * d

    x = torch.randn(b, c, p_len)
    _ = teacher(x)
    logits, maps = probe.take(b)
    assert logits.shape == (b, k)
    assert maps.shape == (b, k, 4)
    assert logits.dtype == torch.float32 and maps.dtype == torch.float32
    assert torch.isfinite(logits).all() and torch.isfinite(maps).all()

    # Verify strict channel-major [B, C, P, D] -> window time isolation:
    # Perturbing ONLY temporal patches 0..1 must ONLY affect window 0 of maps!
    with torch.no_grad():
        x2 = x.clone()
        x2[:, :, :2] += 10.0
        _ = teacher(x2)
        _, maps2 = probe.take(b)
    assert not torch.allclose(maps[:, :, 0], maps2[:, :, 0])
    torch.testing.assert_close(maps[:, :, 1:], maps2[:, :, 1:], rtol=0, atol=0)

    # Verify probe backward never creates gradients on teacher parameters.
    _ = teacher(x)
    p_logits, _ = probe.take(b)
    p_logits.sum().backward()
    assert all(param.grad is None for param in teacher.parameters())
    assert probe.readout.weight.grad is not None
    probe.close()


def test_progress_epoch_mapping_bounds_and_monotonicity():
    mapped = [proto.map_teacher_epoch(ep, teacher_epochs=40, student_epochs=100) for ep in range(100)]
    assert mapped[0] == 0
    assert mapped[-1] == 39
    assert all(0 <= a <= b <= 39 for a, b in zip(mapped, mapped[1:]))
    assert len(set(mapped)) == 40


def test_parameter_yaml_and_gpu_policy():
    cfg = proto.load_parameters()
    assert cfg["teacher"]["per_dataset_preprocessing"]["BNCI2014001"]["reference"] == "car"
    assert cfg["teacher"]["per_dataset_preprocessing"]["BNCI2014001"]["bandpass_hz"] == [4.0, 40.0]
    assert cfg["arms"]["wcc_unified_pack4_v4_folded"]["student_head_lr_mult"] == {
        "ifnet": 0.4, "eegnet": 20.0, "adfcnn": 20.0
    }
    assert len(proto.groups()) == 141

    devices = [
        dict(gpu=0, utilization_pct=0, free_mib=24000, total_processes=0),
        dict(gpu=1, utilization_pct=100, free_mib=20000, total_processes=3),
        dict(gpu=2, utilization_pct=100, free_mib=20000, total_processes=2),
        dict(gpu=3, utilization_pct=80, free_mib=20000, total_processes=4),
        dict(gpu=4, utilization_pct=50, free_mib=5999, total_processes=0),
        dict(gpu=5, utilization_pct=40, free_mib=18000, total_processes=1),
    ]
    ranked = [d["gpu"] for d in dispatch.eligible_devices(devices, set())]
    assert ranked == [5, 2, 3]
