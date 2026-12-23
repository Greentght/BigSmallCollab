"""Unit tests for reproducible 45-cell tuned WCC config, rules, and LR schedule."""
from __future__ import annotations

from copy import deepcopy
import pytest
import torch

from experiments.bidir import fixed_fewshot as f
from experiments.bidir import wcc_tuned_all45_protocol as p
from experiments.bidir.run_wcc_tuned_all45 import apply_cosine_lr


def test_config_entries_strict_rules_and_channel_independence(tmp_path):
    cfg_path = tmp_path / "wcc_no_cam_tuned_all45.yaml"
    p.write_config_yaml(cfg_path)
    loaded = f.parameter_yaml(cfg_path)
    p.validate_parameter_rules(loaded)

    # All 5 datasets x 9 pairs = 45 entries must exist with aux_ce_weight == 0.0
    count = 0
    for ds, pairs_map in loaded.items():
        mods = []
        for pair_name, arm_map in pairs_map.items():
            count += 1
            mod = arm_map[p.ARM]["module"]
            assert mod["aux_ce_weight"] == 0.0
            assert "cam_weight" not in mod
            mods.append(mod)
        # All 9 teacher-student pairs in a dataset must share identical module parameters
        for m in mods[1:]:
            assert m == mods[0]
    assert count == 45

    # Injecting non-zero aux_ce_weight must fail validation
    bad_cam = deepcopy(loaded)
    bad_cam["BNCI2014001"]["cbramod_ifnet"][p.ARM]["module"]["aux_ce_weight"] = 0.5
    with pytest.raises(ValueError, match="strictly 0.0"):
        p.validate_parameter_rules(bad_cam)

    # Injecting architecture/channel-specific head_lr_mult within a dataset must fail validation
    bad_arch = deepcopy(loaded)
    bad_arch["BNCI2014001"]["cbramod_eegnet"][p.ARM]["module"]["head_lr_mult"] = 10.0
    with pytest.raises(ValueError, match="independent of student channels"):
        p.validate_parameter_rules(bad_arch)


def test_apply_cosine_lr_preserves_head_lr_ratio():
    p_main = torch.nn.Parameter(torch.ones(2, 2))
    p_head = torch.nn.Parameter(torch.ones(2, 2))
    opt = torch.optim.AdamW([
        {"params": [p_main], "lr": 0.001, "base_lr": 0.001},
        {"params": [p_head], "lr": 0.020, "base_lr": 0.020},
    ])
    fac = apply_cosine_lr(opt, 50, 100)
    assert abs(fac - 0.5) < 1e-9
    assert abs(opt.param_groups[0]["lr"] - 0.0005) < 1e-9
    assert abs(opt.param_groups[1]["lr"] - 0.0100) < 1e-9
