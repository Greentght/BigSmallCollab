"""Execution and audit loading for run-id based paper tuning campaigns."""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

from experiments.registry import digest, require
from experiments.storage import PROJECT_ROOT, require_external_output

from .plan import BETAS, INNER_SPLIT, beta_key, resolved_job_plan, split_inner_calibration, validate_campaign_plan


def _project_report_root():
    return PROJECT_ROOT / "results" / "paper_tune"


def _report_path(run_id):
    return _project_report_root() / "runs" / f"{run_id}.json"


def _json_file(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), f"missing or linked JSON file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def _execution_hooks():
    """Narrowly adapt the shared runtime for calibration-only tuning runs."""
    from collab.temporal_heads import ensemble_scores
    from experiments import native_core, records, runtime

    old_load = native_core.load_task
    old_run = runtime.run_method
    old_reports = runtime.REPORTS
    old_new_record = records.new_run_record

    def load_tuning_task(plan, device):
        task = old_load(plan, device)
        marker = plan["paper_tune"]
        stage = marker["kind"]
        task.trace["tuning_stage"] = stage
        if stage in ("inner_grid", "aux_lr_screen", "aux_lr_review"):
            import numpy as np

            train, hold, class_counts = split_inner_calibration(
                task.split["y_cal"], task.trace["calibration_uids"]
            )
            split = {
                "y_cal": np.asarray(task.split["y_cal"])[train],
                "x_cal_raw": np.asarray(task.split["x_cal_raw"])[train],
                "x_test_raw": np.asarray(task.split["x_cal_raw"])[hold],
                "y_test": np.asarray(task.split["y_cal"])[hold],
            }
            inner = native_core.Task(plan, split, device)
            from experiments.mi import array_sha

            cal_uids = list(task.trace["calibration_uids"])
            inner.trace.update(
                source=task.trace["source"],
                calibration_uids=[cal_uids[i] for i in train],
                test_uids=[cal_uids[i] for i in hold],
                arrays={key: array_sha(value) for key, value in split.items()},
                tuning_stage=stage,
                calibration_split_kind=INNER_SPLIT,
                inner_class_counts=class_counts,
                official_calibration_trial_count=len(cal_uids),
                outer_test_used_for_fitting_or_metric=False,
                outer_test_used_for_selection=False,
            )
            return inner
        task.trace["outer_test_used_for_selection"] = False
        task.trace["outer_test_used_for_final_reporting"] = True
        return task

    def run_tuning_method(task):
        outputs = dict(old_run(task))
        marker = task.plan["paper_tune"]
        if "main" not in outputs or "aux" not in outputs:
            raise ValueError("CG-TKD tuning requires raw main and auxiliary scores")
        stage = marker["kind"]
        if stage == "inner_grid":
            alphas = BETAS
            primary = 0.50
        elif stage == "outer_locked":
            alphas = (float(marker["beta"]),)
            primary = float(marker["beta"])
        else:
            alphas = (0.50,)
            primary = 0.50
        for alpha in alphas:
            scores = ensemble_scores(outputs["main"], outputs["aux"], task.names[1], alpha=alpha)
            outputs[beta_key(alpha)] = scores
            if alpha == primary:
                outputs["ours"] = scores
        return outputs

    def new_run_record(run_id, *args, **kwargs):
        record = old_new_record(run_id, *args, **kwargs)
        record["output"]["report_relative_path"] = f"paper_tune/runs/{run_id}.json"
        return record

    native_core.load_task = load_tuning_task
    runtime.run_method = run_tuning_method
    runtime.REPORTS = old_reports / "paper_tune"
    records.new_run_record = new_run_record
    try:
        yield runtime
    finally:
        native_core.load_task = old_load
        runtime.run_method = old_run
        runtime.REPORTS = old_reports
        records.new_run_record = old_new_record


def _check_existing(job, resolved):
    from experiments import records, runtime

    folder = runtime.ARTIFACTS / "runs" / job["run_id"]
    report = _report_path(job["run_id"])
    if not folder.exists():
        require(not report.exists(), f"orphan tuning report exists; refusing overwrite: {report}")
        return False
    require(folder.is_dir() and not folder.is_symlink(), f"unsafe existing run path: {folder}")
    record = records.read_run_record(folder)
    require(record["status"] == "succeeded", f"existing tuning run is not successful: {job['run_id']}")
    saved = _json_file(folder / "plan.json")
    require(digest(saved) == digest(resolved), f"existing tuning run has a different resolved plan: {job['run_id']}")
    completed = _json_file(folder / "completed.json")
    require(completed.get("config_sha256") == resolved["config_sha256"], "existing completed config mismatch")
    require(completed.get("run_id") == job["run_id"], "existing completed run-id mismatch")
    require(report.is_file() and _json_file(report) == completed, "isolated tuning report missing or mismatched")
    return True


def run_campaign(plan, *, gpu=0, confirm=False):
    """Run or resume only exact plan entries; never overwrite a run directory."""
    from experiments import runtime

    validate_campaign_plan(plan)
    require(confirm is True, "run requires --confirm-train")
    require(bool(__import__("os").environ.get("TMUX")), "training requires a named tmux session")
    require(not __import__("os").environ.get("CUDA_VISIBLE_DEVICES"), "use physical GPU numbering without CUDA_VISIBLE_DEVICES")
    finished = skipped = 0
    with _execution_hooks() as hooked_runtime:
        for job in plan["jobs"]:
            resolved = resolved_job_plan(job)
            require(resolved["config_sha256"] == job["config_sha256"], "job resolved-plan checksum mismatch")
            if _check_existing(job, resolved):
                skipped += 1
                continue
            hooked_runtime.execute(resolved, job["run_id"], int(gpu), True)
            finished += 1
    return {"campaign_run_id": plan["campaign_run_id"], "stage": plan["stage"],
            "newly_completed": finished, "already_complete": skipped, "fit_count": len(plan["jobs"])}


def load_exact_results(plan):
    """Read only expected run IDs from this plan, validating provenance and checksums."""
    from experiments import records, runtime

    validate_campaign_plan(plan)
    results, audit = {}, []
    for job in plan["jobs"]:
        resolved = resolved_job_plan(job)
        folder = runtime.ARTIFACTS / "runs" / job["run_id"]
        record = records.read_run_record(folder)
        require(record["status"] == "succeeded", f"run not successful: {job['run_id']}")
        saved = _json_file(folder / "plan.json")
        require(digest(saved) == digest(resolved), f"resolved plan mismatch: {job['run_id']}")
        completed = _json_file(folder / "completed.json")
        require(completed.get("run_id") == job["run_id"], "completed run-id mismatch")
        require(completed.get("config_sha256") == job["config_sha256"], "completed config mismatch")
        require(isinstance(completed.get("metrics"), dict), "completed run has no metrics")
        report = _report_path(job["run_id"])
        require(report.is_file() and _json_file(report) == completed, "paper_tune report mismatch")
        results[job["run_id"]] = completed["metrics"]
        audit.append({"run_id": job["run_id"], "config_sha256": job["config_sha256"],
                      "run_record_sha256": records.sha256_file(folder / "run_record.json"),
                      "metrics": completed["metrics"]})
    require(set(results) == {job["run_id"] for job in plan["jobs"]}, "run result coverage mismatch")
    return results, audit


def campaign_dir(campaign_run_id):
    from experiments import runtime

    return require_external_output(runtime.ARTIFACTS / "paper_tune" / "campaigns" / campaign_run_id)
