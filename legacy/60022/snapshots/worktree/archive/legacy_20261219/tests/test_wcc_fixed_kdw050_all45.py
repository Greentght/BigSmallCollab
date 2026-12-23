"""Unit tests for global-fixed (`kdw=0.50`, `aux_ce_weight=0.0`) 45-pairing WCC protocol."""
from __future__ import annotations

from copy import deepcopy
import pytest

from experiments.bidir import fixed_fewshot as f
from experiments.bidir import wcc_fixed_kdw050_all45_protocol as p


def test_global_fixed_all45_config_invariants() -> None:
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
            assert float(mod["aux_ce_weight"]) == 0.0
            assert float(mod["kd_weight"]) == 0.50
            assert float(mod["head_lr_mult"]) == 20.0
            assert float(mod["alpha"]) == 0.50
            count += 1
    assert count == 45
    assert len(p.all_jobs()) == 1269
    assert len(p.all_teacher_groups()) == 423
    assert len(p.parity_jobs()) == 9


def test_global_fixed_rejects_any_cheating_or_divergence() -> None:
    ce = f.parameter_yaml(p.CE_PARAMETERS)
    base = p.parameter_entries(ce)

    # 1. Reject non-zero aux_ce_weight (cam_weight)
    bad_cam = deepcopy(base)
    for ds in bad_cam:
        for pair in bad_cam[ds]:
            bad_cam[ds][pair][p.ARM]["module"]["aux_ce_weight"] = 0.1
    with pytest.raises(ValueError, match="aux_ce_weight"):
        p.validate_parameter_rules(bad_cam)

    # 2. Reject modified kd_weight != 0.50
    bad_kdw = deepcopy(base)
    for ds in bad_kdw:
        for pair in bad_kdw[ds]:
            bad_kdw[ds][pair][p.ARM]["module"]["kd_weight"] = 0.35
    with pytest.raises(ValueError, match="kd_weight"):
        p.validate_parameter_rules(bad_kdw)

    # 3. Reject per-dataset divergence
    bad_ds = deepcopy(base)
    for pair in bad_ds["AlexMI"]:
        bad_ds["AlexMI"][pair][p.ARM]["module"]["head_lr_mult"] = 15.0
    with pytest.raises(ValueError, match="global fixed"):
        p.validate_parameter_rules(bad_ds)

    # 4. Reject per-student / channel divergence
    bad_st = deepcopy(base)
    bad_st["BNCI2014001"]["cbramod_eegnet"][p.ARM]["module"]["head_lr_mult"] = 25.0
    with pytest.raises(ValueError, match="global fixed"):
        p.validate_parameter_rules(bad_st)
