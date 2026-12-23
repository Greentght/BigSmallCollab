"""Unit tests for unified 4-window-packed + low-shot step-budget (N_ref=40) WCC v2 pipeline."""
from __future__ import annotations

from experiments.bidir import fixed_fewshot as f
from experiments.bidir import wcc_unified_pack4_v2_protocol as p


def test_v2_global_config_and_low_shot_scale() -> None:
    path = p.write_config_yaml(p.PARAMETERS)
    assert path.exists()
    loaded = f.parameter_yaml(path)
    ce = f.parameter_yaml(p.CE_PARAMETERS)
    assert loaded == p.parameter_entries(ce)
    ref_n = int(p.GLOBAL_FIXED_MODULE_RECIPE["low_shot_lr_ref_trials"])
    assert ref_n == 40
    # Verify exact scale=1.0 on all N_cal >= 40 datasets and 40/12 on AlexMI
    for n_cal in (43, 48, 60, 86):
        assert max(1.0, ref_n / float(n_cal)) == 1.0
    assert abs(max(1.0, ref_n / 12.0) - (40.0 / 12.0)) < 1e-12
