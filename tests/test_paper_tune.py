import pytest

from experiments.registry import digest
from experiments.paper_tune.plan import (
    AUX_BASELINES,
    AUX_CANDIDATES,
    DATASETS,
    STUDENTS,
    build_campaign_plan,
    resolved_job_plan,
    split_inner_calibration,
    select_inner_grid,
    summarize_aux_lr_review,
    validate_resolved_plan,
)


def _seal(value):
    value["selection_sha256"] = digest(value)
    return value


def test_inner_grid_count_and_calibration_only_split():
    plan = build_campaign_plan("inner_grid", "tune-inner-test")
    assert plan["fit_count"] == 7371
    assert sum(job["dataset"] == "BNCI2015001" for job in plan["jobs"]) == 12 * 3 * 3 * 3 * 7
    assert {job["seed"] for job in plan["jobs"] if job["dataset"] == "BNCI2015001"} == {666, 667, 668}
    train, hold, counts = split_inner_calibration([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], list("abcdefghijkl"))
    assert list(train) == [0, 1, 2, 3, 4, 5, 6, 7]
    assert list(hold) == [8, 9, 10, 11]
    assert counts == {"0": {"calibration": 6, "inner_train": 4, "inner_validation": 2},
                      "1": {"calibration": 6, "inner_train": 4, "inner_validation": 2}}


def test_outer_plan_refuses_incomplete_pair_selection():
    selection = _seal({"schema": "paper_cg_tkd_tune_selection_v1", "kind": "inner_grid", "pairs": {}})
    with pytest.raises(ValueError, match="incomplete"):
        build_campaign_plan("outer_locked", "tune-outer-test", selection)


def test_aux_review_plan_marker_round_trip():
    students = {}
    for student in STUDENTS:
        baseline = AUX_CANDIDATES[student].index(AUX_BASELINES[student])
        students[student] = {"selected_candidate_index": baseline,
                             "selected_aux_head_lr": AUX_BASELINES[student],
                             "baseline_candidate_index": baseline,
                             "baseline_aux_head_lr": AUX_BASELINES[student]}
    selection = _seal({"schema": "paper_cg_tkd_tune_selection_v1", "kind": "aux_lr_screen", "students": students})
    plan = build_campaign_plan("aux_lr_review", "tune-review-test", selection)
    assert plan["fit_count"] == 702
    resolved = resolved_job_plan(plan["jobs"][0])
    assert validate_resolved_plan(resolved) is resolved


def test_review_requires_both_seed_gates_and_three_positive_tasks():
    students = {}
    for student in STUDENTS:
        baseline = AUX_CANDIDATES[student].index(AUX_BASELINES[student])
        selected = baseline + 1 if student == "ifnet" else baseline
        students[student] = {"selected_candidate_index": selected,
                             "selected_aux_head_lr": AUX_CANDIDATES[student][selected],
                             "baseline_candidate_index": baseline,
                             "baseline_aux_head_lr": AUX_BASELINES[student]}
    selection = _seal({"schema": "paper_cg_tkd_tune_selection_v1", "kind": "aux_lr_screen", "students": students})
    plan = build_campaign_plan("aux_lr_review", "tune-review-gates-test", selection)
    results = {}
    for job in plan["jobs"]:
        if job["student"] == "ifnet":
            delta = -2.0 if job["dataset"] == DATASETS[-1] else 1.0
            value = 50.0 if "baseline" in job["comparison_roles"] else 50.0 + delta
        else:
            value = 50.0
        results[job["run_id"]] = {"ours": value}
    report = summarize_aux_lr_review(plan, results, selection)
    assert report["students"]["ifnet"]["positive_task_count"] == 3
    assert report["students"]["ifnet"]["review_gate_passed"] is True
    assert report["students"]["eegnet"]["review_gate_passed"] is False


def test_end_to_end_inner_selection_locks_1053_outer_without_training():
    from experiments.paper_tune.plan import BETAS, beta_key

    plan = build_campaign_plan("inner_grid", "tune-e2e-inner")
    metrics = {}
    for job in plan["jobs"]:
        metrics[job["run_id"]] = {
            beta_key(beta): 50.0 + 0.1 * job["candidate_index"] + float(beta)
            for beta in BETAS
        }
    selection = select_inner_grid(plan, metrics)
    assert all(item["selected"]["candidate_index"] == 6 for item in selection["pairs"].values())
    assert all(item["selected"]["beta"] == 0.75 for item in selection["pairs"].values())
    outer = build_campaign_plan("outer_locked", "tune-e2e-outer", selection)
    assert outer["fit_count"] == 1053
    outer_samples = (outer["jobs"][0], outer["jobs"][1], outer["jobs"][-1])
    inner_5001 = next(job for job in plan["jobs"] if job["dataset"] == "BNCI2015001")
    for job in (plan["jobs"][0], inner_5001, *outer_samples):
        resolved = resolved_job_plan(job)
        assert validate_resolved_plan(resolved) is resolved
    assert outer["selection_sha256"] == selection["selection_sha256"]
    assert all(job["candidate_index"] == 6 and job["beta"] == 0.75 for job in outer["jobs"])
    configs = {job["config_sha256"] for job in plan["jobs"] if job["dataset"] == DATASETS[0]
               and job["teacher"] == "mirepnet" and job["student"] == "ifnet" and job["subject"] == 1}
    namespaces = {resolved_job_plan(job)["paper_tune"]["cache_namespace"] for job in plan["jobs"]
                  if job["dataset"] == DATASETS[0] and job["teacher"] == "mirepnet"
                  and job["student"] == "ifnet" and job["subject"] == 1}
    assert len(configs) == 21 and len(namespaces) == 21


def test_inner_loader_excludes_outer_test_and_preserves_method_route(monkeypatch):
    import numpy as np
    import torch
    from types import SimpleNamespace
    from experiments import native_core, runtime
    from experiments.paper_tune.runner import _execution_hooks

    marker = {"kind": "inner_grid"}
    base = SimpleNamespace(
        split={"y_cal": np.array([0, 1] * 6),
               "x_cal_raw": np.arange(24, dtype=np.float32).reshape(12, 2),
               "x_test_raw": np.full((2, 2), 99, dtype=np.float32),
               "y_test": np.array([1, 0])},
        trace={"calibration_uids": list("abcdefghijkl"), "source": "source-sha"},
    )
    class CapturedTask:
        def __init__(self, plan, split, device):
            self.plan, self.split, self.device = plan, split, device
            self.trace = {"models": {}}
    monkeypatch.setattr(native_core, "load_task", lambda plan, device: base)
    monkeypatch.setattr(native_core, "Task", CapturedTask)
    main = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    auxiliary = torch.tensor([[0.0, 2.0], [2.0, 0.0]])
    monkeypatch.setattr(runtime, "run_method", lambda task: {"main": main, "aux": auxiliary})
    plan = {"paper_tune": marker}
    with _execution_hooks():
        task = native_core.load_task(plan, torch.device("cpu"))
        outputs = runtime.run_method(SimpleNamespace(plan=plan, names=["mirepnet", "ifnet"]))
    assert task.trace["outer_test_used_for_fitting_or_metric"] is False
    assert task.trace["inner_class_counts"]["0"]["inner_train"] == 4
    assert set(task.split) == {"y_cal", "x_cal_raw", "x_test_raw", "y_test"}
    assert not np.any(task.split["x_test_raw"] == 99)
    assert outputs["beta_050"].shape == (2, 2)
    assert outputs["beta_025"].shape == (2, 2)
    assert outputs["beta_075"].shape == (2, 2)
    assert torch.equal(outputs["ours"], outputs["beta_050"])


def test_review_rejects_missing_fit_record_and_insufficient_seed_gate():
    students = {}
    for student in STUDENTS:
        baseline = AUX_CANDIDATES[student].index(AUX_BASELINES[student])
        selected = baseline + 1 if student == "ifnet" else baseline
        students[student] = {"selected_candidate_index": selected,
                             "selected_aux_head_lr": AUX_CANDIDATES[student][selected],
                             "baseline_candidate_index": baseline,
                             "baseline_aux_head_lr": AUX_BASELINES[student]}
    selection = _seal({"schema": "paper_cg_tkd_tune_selection_v1", "kind": "aux_lr_screen", "students": students})
    plan = build_campaign_plan("aux_lr_review", "tune-review-incomplete", selection)
    results = {job["run_id"]: {"ours": 50.0} for job in plan["jobs"]}
    with pytest.raises(ValueError, match="missing metric|missing locked run"):
        summarize_aux_lr_review(plan, {key: value for key, value in list(results.items())[1:]}, selection)
    for job in plan["jobs"]:
        if job["student"] == "ifnet" and job["seed"] == 667 and "selected" in job["comparison_roles"]:
            results[job["run_id"]] = {"ours": 51.0}
        elif job["student"] == "ifnet" and job["seed"] == 667:
            results[job["run_id"]] = {"ours": 50.0}
        elif job["student"] == "ifnet" and job["seed"] == 668 and "selected" in job["comparison_roles"]:
            results[job["run_id"]] = {"ours": 49.0}
        elif job["student"] == "ifnet" and job["seed"] == 668:
            results[job["run_id"]] = {"ours": 50.0}
    report = summarize_aux_lr_review(plan, results, selection)
    assert report["students"]["ifnet"]["review_gate_passed"] is False
    assert report["students"]["ifnet"]["recommended_aux_head_lr"] == AUX_BASELINES["ifnet"]
