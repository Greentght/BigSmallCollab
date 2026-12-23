"""Unit tests for clean formula-free per-dataset LR WCC Unified-Pack4 (Final)."""
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import wcc_unified_pack4_final_protocol as p


def test_final_per_dataset_lr_rules():
    ce = f.parameter_yaml(p.CE_PARAMETERS)
    entries = p.parameter_entries(ce)
    p.validate_parameter_rules(entries)
    frozen_stub = {"parameters": entries}
    for ds in p.DATASETS:
        for st in p.STUDENTS:
            m = p.expected_module(frozen_stub, p.job(f"mirepnet_{st}", ds, p.ARM, 0, 666, False))
            assert "low_shot_lr_ref_trials" not in m
            assert m["aux_ce_weight"] == 0.0
            assert m["kd_weight"] == 0.50
            assert m["alpha"] == 0.50
            assert m["probe_lr"] == p.DATASET_PROBE_LR[ds]
            assert m["head_lr_mult"] == p.DATASET_STUDENT_HEAD_LR_MULT[ds][st]
