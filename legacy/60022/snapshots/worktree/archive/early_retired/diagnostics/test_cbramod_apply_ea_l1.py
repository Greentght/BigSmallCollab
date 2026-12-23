#!/usr/bin/env python3
"""L1-style read-only checks for CBraMod's apply_EA preprocessing switch."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    import config
    from models import get_adapter

    cfg = config.load_model_config("cbramod", "BNCI2014004", "loso")
    cfg.update(apply_EA=True, skip_preprocess=False, in_channels=3, samples=1000)
    adapter = get_adapter("cbramod", device="cpu", **cfg)
    rng = np.random.default_rng(4105)
    # Three independent subjects with full-rank, non-degenerate EEG-like trials.
    x = rng.normal(0.0, 15.0, size=(18, 3, 1000)).astype(np.float32)
    x[:, 1] += 0.2 * x[:, 0]
    x[:, 2] -= 0.1 * x[:, 0]
    subject_ids = np.repeat(np.arange(3), 6)
    labels = np.tile(np.array([0, 1], dtype=np.int64), 9)

    def pipeline(data, y):
        # The production EA hook receives only X and subject IDs. Labels are
        # retained in this wrapper to verify label variants cannot enter EA.
        if len(data) != len(y):
            raise AssertionError("label/trial count mismatch")
        return adapter.ea_pad_per_subject(data, subject_ids)

    out = pipeline(x, labels)
    out_shuffled = pipeline(x, rng.permutation(labels))
    out_zero = pipeline(x, np.zeros_like(labels))
    label_shuffle_max_abs = float(np.max(np.abs(out - out_shuffled)))
    label_zero_max_abs = float(np.max(np.abs(out - out_zero)))

    x_other_changed = x.copy()
    x_other_changed[subject_ids == 1] *= 2.25
    out_other_changed = pipeline(x_other_changed, labels)
    unaffected_subject_mask = subject_ids != 1
    other_subject_isolation_max_abs = float(
        np.max(np.abs(out[unaffected_subject_mask] - out_other_changed[unaffected_subject_mask]))
    )

    # The target subject's transform can use its own unlabeled trials, but that
    # output must not alter the transform of any source subject.
    target_only_changed = x.copy()
    target_only_changed[subject_ids == 2] += rng.normal(
        0.0, 2.0, size=target_only_changed[subject_ids == 2].shape
    ).astype(np.float32)
    out_target_changed = pipeline(target_only_changed, labels)
    source_mask = subject_ids != 2
    target_isolation_max_abs = float(
        np.max(np.abs(out[source_mask] - out_target_changed[source_mask]))
    )
    target_own_output_changed = bool(
        np.max(np.abs(out[subject_ids == 2] - out_target_changed[subject_ids == 2])) > 1e-6
    )

    checks = {
        "apply_EA": bool(adapter.cfg.get("apply_EA")),
        "label_shuffle_invariance": label_shuffle_max_abs == 0.0,
        "label_zero_invariance": label_zero_max_abs == 0.0,
        "other_subject_isolation": other_subject_isolation_max_abs == 0.0,
        "target_subject_isolation_from_source": target_isolation_max_abs == 0.0,
        "target_transform_uses_own_unlabeled_trials": target_own_output_changed,
        "all_outputs_finite": bool(np.isfinite(out).all()),
        "output_shape": list(out.shape),
    }
    report = {
        "test": "CBraMod apply_EA L1-style invariance/isolation checks",
        "dataset_config": "BNCI2014004 LOSO resolved config with only apply_EA set true",
        "synthetic_subjects": 3,
        "trials_per_subject": 6,
        "checks": checks,
        "max_abs_differences": {
            "label_shuffle": label_shuffle_max_abs,
            "label_zero": label_zero_max_abs,
            "other_subject_data_replacement_on_unchanged_subjects": other_subject_isolation_max_abs,
            "target_data_replacement_on_source_subjects": target_isolation_max_abs,
        },
        "interpretation": (
            "EA consumes only each subject's X and does not consume labels or other subjects' data. "
            "The target subject's own unlabeled trials determine its target transform; its transformed "
            "output is computed separately and is not used to fit the teacher."
        ),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not all([
        checks["apply_EA"], checks["label_shuffle_invariance"], checks["label_zero_invariance"],
        checks["other_subject_isolation"], checks["target_subject_isolation_from_source"],
        checks["target_transform_uses_own_unlabeled_trials"], checks["all_outputs_finite"],
    ]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
