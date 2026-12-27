"""No-training real-input smoke through MIRepNet KD, CG-TKD, and CSP boundaries."""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch
from scipy.signal import butter, filtfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from collab import cg_tkd as cg_kd
from experiments import cg_tkd, tkd
from experiments.native_core import Native
from experiments.registry import require
from experiments.storage import RESULTS_ROOT

from . import kd_baselines, recipe
from .plan import STUDENT_LABELS, TEACHER_LABELS, _csp_plan, key_tuple
from .runner import _make_task, preflight


def run_smoke(dataset="BNCI2014001", subject=1, seed=666):
    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        os.setpriority(os.PRIO_PROCESS, 0, 10)
    device = torch.device("cpu")
    pair = "mirepnet_eegnet"
    cgt_plan = recipe.plan("cg_tkd", dataset, pair, subject, seed)
    cgt_plan.update(
        suite_id="cgtkd-loso-main-v1",
        display_method="CG-TKD",
        primary_output="fused",
        main_table_key=(
            dataset,
            str(subject),
            str(seed),
            TEACHER_LABELS["mirepnet"],
            STUDENT_LABELS["eegnet"],
            "CG-TKD",
            "fused",
        ),
    )
    packages = preflight(cgt_plan, "cpu")
    task = _make_task(cgt_plan, device)
    van_plan = recipe.plan("vanilla_kd", dataset, pair, subject, seed)
    require(
        cgt_plan["native"] == van_plan["native"],
        "Vanilla KD and CG-TKD do not share the approved teacher/student recipes",
    )

    teacher = Native(task, "mirepnet")
    student = Native(task, "eegnet")
    teacher_cal = teacher.scores(teacher.train[:1])[0]
    teacher_test = teacher.scores(teacher.test[:1])[0]
    student_cal = student.scores(student.train[:1])[0]
    student_test = student.scores(student.test[:1])[0]
    for name, scores in (
        ("teacher_cal", teacher_cal),
        ("teacher_test", teacher_test),
        ("student_cal", student_cal),
        ("student_test", student_test),
    ):
        require(scores.shape == (1, task.classes), name + " shape mismatch")
        require(bool(torch.isfinite(scores).all()), name + " is nonfinite")
    vanilla_loss = kd_baselines.kd_loss(
        student_cal, teacher_cal, van_plan["params"]["temperature"]
    )
    require(bool(torch.isfinite(vanilla_loss)), "Vanilla KD objective is nonfinite")

    probe = tkd.make_probe(task, teacher)
    try:
        teacher.scores(teacher.train[:1])
        _pooled, teacher_maps = probe.take(1)
        head = tkd.receiver(
            student.net,
            "eegnet",
            "cam",
            task.classes,
            seed + cgt_plan["params"]["head_seed_offset"]
            + cgt_plan["params"]["head_model_seed_offset"],
            student.train.shape[-1],
            cgt_plan["params"]["target_steps"],
        ).to(device)
        try:
            main = student.scores(student.train[:1])[0]
            auxiliary, student_maps = tkd.take(head, 1)
            csp_probabilities = torch.as_tensor(
                np.asarray(task.split["csp_prob"][:1], dtype=np.float32),
                dtype=torch.float32,
                device=device,
            )
            temporal_loss = cg_kd.loss(
                teacher_maps,
                student_maps,
                task.y[:1],
                csp_probabilities,
                temperature=cgt_plan["params"]["temperature"],
                strength=cgt_plan["params"]["csp_strength"],
            )
            require(bool(torch.isfinite(temporal_loss)), "CG-TKD objective is nonfinite")
            main_test, auxiliary_test = student.scores(
                student.test, lambda size: tkd.take(head, size)[0]
            )
            fused, fold_error = cg_tkd.folded_scores(
                student, head, main_test, auxiliary_test
            )
            require(
                fused.shape == (len(student.test), task.classes),
                "CG-TKD fused shape mismatch",
            )
            require(bool(torch.isfinite(fused).all()), "CG-TKD fused output is nonfinite")
        finally:
            head.close()
    finally:
        probe.close()

    csp_row = {
        "dataset": dataset,
        "held_out_subject": subject,
        "seed": None,
        "teacher": "",
        "student": "",
        "method": "CSP+LDA",
        "primary_output": "lda",
    }
    csp_plan = _csp_plan(csp_row)
    csp_packages = preflight(csp_plan, "cpu")
    csp_task = _make_task(csp_plan, device)
    reference = (
        RESULTS_ROOT
        / "bidir"
        / "wcc_p_loso_v1"
        / "runs"
        / dataset
        / f"{subject - 1}_666"
        / "cbramod"
        / "eegnet"
        / "wcc"
        / "scores.npz"
    )
    with np.load(reference, allow_pickle=False) as archive:
        require(
            np.array_equal(np.asarray(archive["val"], dtype=str),
                           np.asarray(csp_task.trace["test_uids"], dtype=str)),
            "CSP held-out UID order differs from verified v1",
        )
        require(
            np.array_equal(np.asarray(archive["y_val"], dtype=np.int64),
                           np.asarray(csp_task.split["y_test"], dtype=np.int64)),
            "CSP held-out labels differ from verified v1",
        )
    b, a = butter(4, [8, 32], btype="bandpass", fs=250)
    filtered = filtfilt(
        b, a, np.asarray(csp_task.split["x_cal_raw"][:1], dtype=np.float64), axis=-1
    )
    from mne.decoding import CSP

    csp_estimator = CSP()
    lda_estimator = LinearDiscriminantAnalysis()
    require(filtered.shape == (1, csp_task.split["x_cal_raw"].shape[1], 1000),
            "CSP input preprocessing shape mismatch")
    require(csp_estimator.n_components == 4, "MNE CSP default component count changed")
    require(lda_estimator.solver == "svd", "LDA defaults changed")

    return {
        "status": "PASS",
        "trained": False,
        "device": "cpu",
        "dataset": dataset,
        "subject": subject,
        "seed": seed,
        "csp_support_seed": 666,
        "source_trials": len(task.split["y_cal"]),
        "held_out_trials": len(task.split["y_test"]),
        "mne_version": csp_packages["mne"],
        "teacher_preprocessing": teacher.trace.get("preprocessing"),
        "vanilla_kd_loss_finite": True,
        "cg_tkd_loss_finite": True,
        "cg_tkd_folded_max_abs_error": fold_error,
        "held_out_uid_order_match": True,
        "held_out_label_match": True,
        "csp_fit_called": False,
        "lda_fit_called": False,
        "package_count": len(packages),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m experiments.loso.smoke")
    parser.add_argument("--dataset", default="BNCI2014001")
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--seed", type=int, default=666)
    args = parser.parse_args(argv)
    result = run_smoke(args.dataset, args.subject, args.seed)
    import json

    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
