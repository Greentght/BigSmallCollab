"""Unit tests for best-block vs last-block/main-head KD experiment."""
from __future__ import annotations

from diagnostics.best_block_kd_experiment import (
    BEST_FLATTEN_IDX,
    KD_MODULE,
    LAST_FLATTEN_IDX,
    paired_subject_ci,
)


def test_selected_block_indices_and_kd_recipe():
    # MIRepNet: Block 1 (0) vs Block 6 (5)
    assert BEST_FLATTEN_IDX['mirepnet'] == 0 and LAST_FLATTEN_IDX['mirepnet'] == 5
    # CBraMod: Block 3 (2) vs Block 12 (11)
    assert BEST_FLATTEN_IDX['cbramod'] == 2 and LAST_FLATTEN_IDX['cbramod'] == 11
    # NeuroGPT: Block 1 (0) vs Block 6 (5)
    assert BEST_FLATTEN_IDX['neurogpt'] == 0 and LAST_FLATTEN_IDX['neurogpt'] == 5

    assert KD_MODULE['temperature'] == 4.0
    assert KD_MODULE['kd_weight'] == 0.5
    assert KD_MODULE['warmup_epochs'] == 10
    assert KD_MODULE['ramp_epochs'] == 10
    assert KD_MODULE['use_entropy_gate'] is True
    assert KD_MODULE['alpha'] == 0.5


def test_paired_subject_ci_averages_seeds_within_subject_first():
    records = {}
    for s in range(9):
        for sd in (666, 667, 668):
            records[('cbramod', s, sd)] = {
                'students': {
                    'ifnet': {
                        'arm_a': {'accuracy': 75.0 + s * 0.5},
                        'arm_b': {'accuracy': 73.0 + s * 0.5},
                    }
                }
            }
    ci = paired_subject_ci(records, 'cbramod', 'ifnet', 'arm_a', 'arm_b', range(9), (666, 667, 668))
    assert abs(ci['mean_delta_pp'] - 2.0) < 1e-9
    assert abs(ci['ci95_low_pp'] - 2.0) < 1e-9
    assert abs(ci['ci95_high_pp'] - 2.0) < 1e-9
    assert ci['pos_zero_neg'] == '9/0/0'
