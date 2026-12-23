"""Unit tests for unified 4-window-packed shared-linear WCC 45-pairing pipeline."""
from __future__ import annotations

from copy import deepcopy
import pytest
import torch
from torch import nn

from collab.unified_pack4_probe import UnifiedPack4TeacherProbe, pack_4_windows
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import wcc_unified_pack4_all45_protocol as p


class _DummyTeacher(nn.Module):
    def __init__(self, arch: str):
        super().__init__()
        self.arch = arch
        if arch == "cbramod":
            self.backbone = nn.Identity()
        elif arch == "mirepnet":
            self.transformer = nn.Identity()
            self.clshead = nn.Linear(256, 2)
        elif arch == "neurogpt":
            self.encoder = nn.Identity()

    def forward(self, x):
        if self.arch == "cbramod":
            return self.backbone(x)
        if self.arch == "mirepnet":
            return self.transformer(x)
        return self.encoder(x)


def test_pack_4_windows_and_unified_probe_all_teachers() -> None:
    torch.manual_seed(0)
    # 1. CBraMod [B, 22, 4, 200] -> [B, 4, 4400] -> [B, K, 4]
    t_cb = _DummyTeacher("cbramod")
    pr_cb = UnifiedPack4TeacherProbe(t_cb, "cbramod", num_classes=4, in_channels=22, seed=11)
    x_cb = torch.randn(3, 22, 4, 200, requires_grad=True)
    t_cb(x_cb)
    logits, maps = pr_cb.take(3)
    assert tuple(logits.shape) == (3, 4) and tuple(maps.shape) == (3, 4, 4)
    logits.sum().backward()
    assert x_cb.grad is None
    pr_cb.close()

    # 2. MIRepNet [B, 61, 256] -> pad to 64 -> [B, 4, 4096] -> [B, K, 4]
    t_mi = _DummyTeacher("mirepnet")
    pr_mi = UnifiedPack4TeacherProbe(t_mi, "mirepnet", num_classes=4, in_channels=22, seed=22)
    x_mi = torch.randn(3, 61, 256, requires_grad=True)
    t_mi(x_mi)
    logits, maps = pr_mi.take(3)
    assert pr_mi.win_dim == 16 * 256
    assert tuple(logits.shape) == (3, 4) and tuple(maps.shape) == (3, 4, 4)
    logits.sum().backward()
    assert x_mi.grad is None
    pr_mi.close()

    # 3. NeuroGPT [2*B, 27, 40] -> [B, 54, 40] -> pad to 56 -> [B, 4, 560] -> [B, K, 4]
    t_ng = _DummyTeacher("neurogpt")
    pr_ng = UnifiedPack4TeacherProbe(t_ng, "neurogpt", num_classes=4, in_channels=22, seed=33)
    x_ng = torch.randn(6, 27, 40, requires_grad=True)
    t_ng(x_ng)
    logits, maps = pr_ng.take(3)
    assert pr_ng.win_dim == 14 * 40
    assert tuple(logits.shape) == (3, 4) and tuple(maps.shape) == (3, 4, 4)
    logits.sum().backward()
    assert x_ng.grad is None
    pr_ng.close()

    # Direct pack_4_windows zero-pad check
    z = torch.ones(2, 54, 40)
    packed = pack_4_windows(z, 4)
    assert tuple(packed.shape) == (2, 4, 560)
    assert float(packed[:, 3, -80:].abs().sum()) == 0.0
    assert float(packed[:, 3, :-80].min()) == 1.0


def test_unified_pack4_all45_config_invariants() -> None:
    path = p.write_config_yaml(p.PARAMETERS)
    assert path.exists()
    loaded = f.parameter_yaml(path)
    ce = f.parameter_yaml(p.CE_PARAMETERS)
    assert loaded == p.parameter_entries(ce)
    count = 0
    for ds, pairs_map in loaded.items():
        assert len(pairs_map) == 9
        for pair_name, arm_map in pairs_map.items():
            mod = arm_map[p.ARM]["module"]
            assert mod == p.GLOBAL_FIXED_MODULE_RECIPE
            assert mod["teacher_probe_type"] == "unified_pack4_shared_linear"
            assert float(mod["aux_ce_weight"]) == 0.0
            assert float(mod["kd_weight"]) == 0.50
            count += 1
    assert count == 45
    assert len(p.all_jobs()) == 1269
    assert len(p.all_teacher_groups()) == 423
    assert len(p.parity_jobs()) == 9

    bad = deepcopy(loaded)
    bad["AlexMI"]["neurogpt_eegnet"][p.ARM]["module"]["teacher_probe_type"] = "other"
    with pytest.raises(ValueError, match="teacher_probe_type"):
        p.validate_parameter_rules(bad)
