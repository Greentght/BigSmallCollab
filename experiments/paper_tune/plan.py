"""Immutable plan construction and selection rules for isolated CG-TKD tuning."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from functools import lru_cache
from typing import Any

from experiments.registry import digest, require

SCHEMA = "paper_cg_tkd_tune_plan_v1"
RESOLVED_SCHEMA = "cg_tkd_tune_resolved_v1"
DATASETS = ("BNCI2014001", "BNCI2014001-4", "BNCI2014004", "BNCI2015001")
TEACHERS = ("mirepnet", "cbramod", "neurogpt")
STUDENTS = ("ifnet", "eegnet", "adfcnn")
SEEDS = (666, 667, 668)
REVIEW_SEEDS = (667, 668)
GRID = (
    (4.0, 0.50, 2.0),
    (4.0, 0.25, 2.0),
    (4.0, 0.75, 2.0),
    (2.0, 0.50, 2.0),
    (8.0, 0.50, 2.0),
    (4.0, 0.50, 1.0),
    (4.0, 0.50, 4.0),
)
BETAS = (0.50, 0.25, 0.75)
AUX_BASELINES = {"ifnet": 0.0004, "eegnet": 0.02, "adfcnn": 0.02}
AUX_CANDIDATES = {
    "ifnet": (0.0001, 0.0002, 0.0004, 0.0008, 0.0016),
    "eegnet": (0.005, 0.01, 0.02, 0.04, 0.08),
    "adfcnn": (0.005, 0.01, 0.02, 0.04, 0.08),
}
INNER_SPLIT = "per_class_last_ceil_one_third_of_official_calibration"
PAPER_SEED_OVERRIDE = "ordered_search_seed_override_666_667_668"
STAGES = ("inner_grid", "outer_locked", "aux_lr_screen", "aux_lr_review")
PAIR_NAMES = tuple(f"{teacher}_{student}" for teacher in TEACHERS for student in STUDENTS)


def _hash_without(value: dict, key: str) -> str:
    payload = copy.deepcopy(value)
    payload.pop(key, None)
    return digest(payload)


def _seal_resolved(plan: dict) -> dict:
    result = copy.deepcopy(plan)
    result["config_sha256"] = _hash_without(result, "config_sha256")
    return result


def _valid_id(value: str) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,59}", value) is not None


def pair_key(dataset: str, teacher: str, student: str) -> str:
    return f"{dataset}|{teacher}|{student}"


def beta_key(beta: float) -> str:
    return f"beta_{int(round(float(beta) * 100)):03d}"


def candidate_name(index: int) -> str:
    temperature, lam, strength = GRID[index]
    return f"c{index + 1:02d}_T{temperature:g}_L{lam:.2f}_A{strength:g}"


@lru_cache(maxsize=4096)
def _registry_base_serialized(dataset: str, key: str, subject: int, seed: int):
    from experiments.paper import resolve_registry_plan

    try:
        plan = resolve_registry_plan("cg_tkd", dataset, key, subject, seed)
        registry_seed = seed
        seed_override = False
    except ValueError as exc:
        if dataset != "BNCI2015001" or seed not in SEEDS or "invalid seed" not in str(exc).lower():
            raise
        plan = resolve_registry_plan("cg_tkd", dataset, key, subject, 0)
        plan["seed"] = seed
        plan["protocol"]["seeds"] = list(SEEDS)
        plan["protocol"]["ordered_search_seed_override"] = PAPER_SEED_OVERRIDE
        plan = _seal_resolved(plan)
        registry_seed = 0
        seed_override = True
    return json.dumps(plan, sort_keys=True, ensure_ascii=False, separators=(",", ":")), registry_seed, seed_override


def registry_base(dataset: str, key: str, subject: int, seed: int):
    serialized, registry_seed, seed_override = _registry_base_serialized(dataset, key, int(subject), int(seed))
    return json.loads(serialized), registry_seed, seed_override


def _baseline_triplet(plan: dict) -> None:
    params = plan["params"]
    expected = {"temperature": 4.0, "kd_weight": 0.50, "csp_strength": 2.0}
    for key, value in expected.items():
        require(float(params[key]) == value, f"versioned CG-TKD baseline changed: {key}")
    student = plan["key"].split("_")[1]
    require(
        float(params["aux_head_lr"]) == AUX_BASELINES[student],
        f"versioned auxiliary-head baseline changed for {student}; refusing to auto-fill",
    )


def _expected_parameters(job: dict, base: dict) -> dict:
    stage = job["stage"]
    student = job["student"]
    _baseline_triplet(base)
    if stage in ("inner_grid", "outer_locked"):
        index = job.get("candidate_index")
        require(type(index) is int and 0 <= index < len(GRID), "invalid grid candidate index")
        temperature, lam, strength = GRID[index]
        if stage == "outer_locked":
            require(job.get("selection_sha256"), "locked outer plan has no selection identity")
            require(float(job.get("beta")) in BETAS, "locked outer plan has invalid beta")
        else:
            require(job.get("beta") is None, "inner grid fits all fusion betas from one model fit")
        return {"temperature": temperature, "kd_weight": lam, "csp_strength": strength}
    if stage in ("aux_lr_screen", "aux_lr_review"):
        index = job.get("candidate_index")
        candidates = AUX_CANDIDATES[student]
        require(type(index) is int and 0 <= index < len(candidates), "invalid auxiliary LR candidate index")
        require(float(job.get("aux_head_lr")) == candidates[index], "auxiliary LR does not match frozen candidate list")
        require(float(job.get("beta", 0.50)) == 0.50, "auxiliary LR study uses fixed equal fusion")
        if stage == "aux_lr_review":
            require(job.get("selection_sha256"), "auxiliary LR review has no locked screen identity")
            require(job.get("comparison_roles") in (["baseline"], ["selected"], ["baseline", "selected"]),
                    "invalid auxiliary review role")
        return {"aux_head_lr": candidates[index]}
    raise ValueError(f"unknown tuning stage: {stage}")


def resolved_job_plan(job: dict) -> dict:
    """Rebuild one run plan from the shared versioned Registry, never from history."""
    require(job.get("stage") in STAGES, "invalid paper tuning stage")
    require(_valid_id(job.get("campaign_run_id")), "invalid tuning campaign run-id")
    require(_valid_id(job.get("run_id")), "invalid tuning fit run-id")
    require(job.get("dataset") in DATASETS, "unsupported tuning dataset")
    require(job.get("teacher") in TEACHERS and job.get("student") in STUDENTS, "invalid teacher/student")
    require(type(job.get("subject")) is int and job["subject"] > 0, "invalid 1-based subject")
    require(type(job.get("seed")) is int, "invalid seed")
    base, registry_seed, seed_override = registry_base(
        job["dataset"], f"{job['teacher']}_{job['student']}", job["subject"], job["seed"]
    )
    require(registry_seed == job.get("registry_seed"), "registry seed identity changed")
    require(seed_override is job.get("seed_override"), "seed override identity changed")
    require(digest(base) == job.get("base_registry_sha256"), "versioned base recipe changed after planning")
    expected = _expected_parameters(job, base)
    require(set(job.get("parameters", {})) == set(expected), "candidate parameter fields differ from stage")
    require(all(float(job["parameters"][k]) == float(v) for k, v in expected.items()),
            "candidate parameters differ from the frozen search specification")
    base["params"].update(expected)
    marker = {
        "schema": RESOLVED_SCHEMA,
        "kind": job["stage"],
        "campaign_run_id": job["campaign_run_id"],
        "fit_run_id": job["run_id"],
        "dataset": job["dataset"],
        "teacher": job["teacher"],
        "student": job["student"],
        "subject": job["subject"],
        "seed": job["seed"],
        "registry_seed": registry_seed,
        "seed_override": seed_override,
        "base_registry_sha256": job["base_registry_sha256"],
        "parameters": expected,
        "inner_split": INNER_SPLIT if job["stage"] in ("inner_grid", "aux_lr_screen", "aux_lr_review") else None,
        "outer_test_policy": "locked_test_only_after_selection" if job["stage"] == "outer_locked" else "not_used_for_selection",
        "cache_namespace": f"paper_tune/{job['campaign_run_id']}/{job['run_id']}",
    }
    for key in ("candidate_index", "beta", "selection_sha256", "comparison_roles", "aux_head_lr"):
        if key in job:
            marker[key] = job[key]
    base["paper_tune"] = marker
    return _seal_resolved(base)


def validate_resolved_plan(plan: dict) -> dict:
    """Validate plans routed by runtime.checked_plan and return the same plan."""
    require(isinstance(plan, dict), "paper tune resolved plan must be a mapping")
    marker = plan.get("paper_tune")
    require(isinstance(marker, dict), "missing paper_tune resolved marker")
    require(marker.get("schema") == RESOLVED_SCHEMA, "unknown paper_tune plan schema")
    job = {
        "stage": marker.get("kind"),
        "campaign_run_id": marker.get("campaign_run_id"),
        "run_id": marker.get("fit_run_id"),
        "dataset": marker.get("dataset"),
        "teacher": marker.get("teacher"),
        "student": marker.get("student"),
        "subject": marker.get("subject"),
        "seed": marker.get("seed"),
        "registry_seed": marker.get("registry_seed"),
        "seed_override": marker.get("seed_override"),
        "base_registry_sha256": marker.get("base_registry_sha256"),
        "parameters": marker.get("parameters"),
    }
    for key in ("candidate_index", "beta", "selection_sha256", "comparison_roles", "aux_head_lr"):
        if key in marker:
            job[key] = marker[key]
    expected = resolved_job_plan(job)
    require(digest(expected) == digest(plan), "paper_tune resolved plan changed")
    return plan


def _job_id(campaign: str, index: int) -> str:
    run_id = f"{campaign}-j{index:05d}"
    require(_valid_id(run_id), "derived fit run-id is invalid or too long")
    return run_id


def _subject_count(dataset: str) -> int:
    plan, _, _ = registry_base(dataset, f"mirepnet_ifnet", 1, SEEDS[0])
    count = int(plan["protocol"]["num_subjects"])
    expected = {"BNCI2014001": 9, "BNCI2014001-4": 9, "BNCI2014004": 9, "BNCI2015001": 12}[dataset]
    require(count == expected, f"versioned subject count changed for {dataset}: {count} != {expected}")
    return count


def _selection_payload(selection: dict, expected_kind: str) -> tuple[dict, str]:
    require(isinstance(selection, dict), "selection must be an object")
    require(selection.get("schema") == "paper_cg_tkd_tune_selection_v1", "unknown tuning selection schema")
    require(selection.get("kind") == expected_kind, f"expected {expected_kind} selection")
    sha = selection.get("selection_sha256")
    require(isinstance(sha, str) and sha == _hash_without(selection, "selection_sha256"),
            "selection checksum mismatch")
    return selection, sha


def build_campaign_plan(stage: str, campaign_run_id: str, selection: dict | None = None) -> dict:
    """Build a complete new plan; this function reads no existing run outputs."""
    require(stage in STAGES, f"unknown tuning stage: {stage}")
    require(_valid_id(campaign_run_id), "run-id must be 1-60 safe ASCII characters")
    selection_sha = None
    if stage == "outer_locked":
        selection, selection_sha = _selection_payload(selection, "inner_grid")
        required = {pair_key(d, t, s) for d in DATASETS for t in TEACHERS for s in STUDENTS}
        require(set(selection.get("pairs", {})) == required, "inner selection is incomplete; no outer plan created")
    elif stage == "aux_lr_review":
        selection, selection_sha = _selection_payload(selection, "aux_lr_screen")
        require(set(selection.get("students", {})) == set(STUDENTS), "aux LR selection is incomplete; no review plan created")
    else:
        require(selection is None, "this stage does not consume an upstream selection")

    jobs: list[dict[str, Any]] = []
    subject_counts = {dataset: _subject_count(dataset) for dataset in DATASETS}

    def add_job(dataset, teacher, student, subject, seed, candidate_index, parameters,
                *, beta=None, selection_hash=None, comparison_roles=None, aux_head_lr=None):
        key = f"{teacher}_{student}"
        base, registry_seed, seed_override = registry_base(dataset, key, subject, seed)
        job = {
            "stage": stage,
            "campaign_run_id": campaign_run_id,
            "run_id": _job_id(campaign_run_id, len(jobs)),
            "dataset": dataset,
            "teacher": teacher,
            "student": student,
            "subject": int(subject),
            "seed": int(seed),
            "registry_seed": int(registry_seed),
            "seed_override": bool(seed_override),
            "base_registry_sha256": digest(base),
            "candidate_index": int(candidate_index),
            "parameters": parameters,
        }
        if beta is not None:
            job["beta"] = float(beta)
        if selection_hash is not None:
            job["selection_sha256"] = selection_hash
        if comparison_roles is not None:
            job["comparison_roles"] = list(comparison_roles)
            job["aux_head_lr"] = float(aux_head_lr)
        resolved = resolved_job_plan(job)
        job["config_sha256"] = resolved["config_sha256"]
        job["job_index"] = len(jobs)
        job["job_sha256"] = _hash_without(job, "job_sha256")
        jobs.append(job)

    for dataset in DATASETS:
        for teacher in TEACHERS:
            for student in STUDENTS:
                n_subjects = subject_counts[dataset]
                if stage == "inner_grid":
                    for subject in range(1, n_subjects + 1):
                        for seed in SEEDS:
                            for index, (temperature, lam, strength) in enumerate(GRID):
                                add_job(dataset, teacher, student, subject, seed, index,
                                        {"temperature": temperature, "kd_weight": lam, "csp_strength": strength})
                elif stage == "outer_locked":
                    selected = selection["pairs"][pair_key(dataset, teacher, student)]["selected"]
                    index = int(selected["candidate_index"])
                    require(0 <= index < len(GRID), "invalid locked candidate; no outer plan created")
                    beta = float(selected["beta"])
                    require(beta in BETAS, "invalid locked beta; no outer plan created")
                    expected = GRID[index]
                    require((float(selected["temperature"]), float(selected["lambda_max"]),
                             float(selected["csp_strength"])) == expected,
                            "locked selection parameters disagree with candidate grid")
                    parameters = {"temperature": expected[0], "kd_weight": expected[1], "csp_strength": expected[2]}
                    for subject in range(1, n_subjects + 1):
                        for seed in SEEDS:
                            add_job(dataset, teacher, student, subject, seed, index, parameters,
                                    beta=beta, selection_hash=selection_sha)
                elif stage == "aux_lr_screen":
                    candidates = AUX_CANDIDATES[student]
                    for subject in range(1, n_subjects + 1):
                        for index, lr in enumerate(candidates):
                            add_job(dataset, teacher, student, subject, SEEDS[0], index,
                                    {"aux_head_lr": lr}, beta=0.50)
                elif stage == "aux_lr_review":
                    chosen = selection["students"][student]
                    baseline_index = AUX_CANDIDATES[student].index(AUX_BASELINES[student])
                    selected_index = int(chosen["selected_candidate_index"])
                    require(0 <= selected_index < len(AUX_CANDIDATES[student]), "invalid locked aux LR")
                    require(float(chosen["selected_aux_head_lr"]) == AUX_CANDIDATES[student][selected_index],
                            "selected aux LR differs from frozen candidate list")
                    indices = [baseline_index] if selected_index == baseline_index else [baseline_index, selected_index]
                    for subject in range(1, n_subjects + 1):
                        for seed in REVIEW_SEEDS:
                            for index in indices:
                                roles = []
                                if index == baseline_index: roles.append("baseline")
                                if index == selected_index: roles.append("selected")
                                lr = AUX_CANDIDATES[student][index]
                                add_job(dataset, teacher, student, subject, seed, index,
                                        {"aux_head_lr": lr}, beta=0.50, selection_hash=selection_sha,
                                        comparison_roles=roles, aux_head_lr=lr)
    fits = len(jobs)
    expected = {
        "inner_grid": 7371,
        "outer_locked": 1053,
        "aux_lr_screen": 1755,
    }
    if stage in expected:
        require(fits == expected[stage], f"unexpected {stage} fit count: {fits}, expected {expected[stage]}")
    if stage == "aux_lr_review":
        k = sum(selection["students"][student]["selected_candidate_index"] !=
                AUX_CANDIDATES[student].index(AUX_BASELINES[student]) for student in STUDENTS)
        require(fits == 702 + 234 * k, f"unexpected aux LR review fit count: {fits}")
    plan = {
        "schema": SCHEMA,
        "campaign_run_id": campaign_run_id,
        "stage": stage,
        "created_at_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "datasets": list(DATASETS),
        "teachers": list(TEACHERS),
        "students": list(STUDENTS),
        "seeds": list(SEEDS) if stage in ("inner_grid", "outer_locked") else ([SEEDS[0]] if stage == "aux_lr_screen" else list(REVIEW_SEEDS)),
        "subject_counts": subject_counts,
        "inner_split": INNER_SPLIT if stage != "outer_locked" else None,
        "selection_sha256": selection_sha,
        "grid": [dict(index=i, temperature=t, lambda_max=lam, csp_strength=a) for i, (t, lam, a) in enumerate(GRID)],
        "beta_grid": list(BETAS) if stage == "inner_grid" else ([0.50] if stage.startswith("aux_lr_") else None),
        "aux_lr_candidates": {k: list(v) for k, v in AUX_CANDIDATES.items()} if stage.startswith("aux_lr_") else None,
        "fit_count": fits,
        "fusion_score_count": fits * len(BETAS) if stage == "inner_grid" else fits,
        "outer_test_used_for_selection": False,
        "jobs": jobs,
    }
    plan["plan_sha256"] = _hash_without(plan, "plan_sha256")
    return plan


def validate_campaign_plan(plan: dict) -> dict:
    require(isinstance(plan, dict) and plan.get("schema") == SCHEMA, "invalid tuning campaign plan")
    require(_valid_id(plan.get("campaign_run_id")), "invalid campaign run-id")
    require(plan.get("stage") in STAGES, "invalid campaign stage")
    require(plan.get("plan_sha256") == _hash_without(plan, "plan_sha256"), "campaign plan checksum mismatch")
    jobs = plan.get("jobs")
    require(isinstance(jobs, list) and len(jobs) == plan.get("fit_count"), "campaign job list/count mismatch")
    require(len({job.get("run_id") for job in jobs}) == len(jobs), "duplicate fit run-id in campaign")
    require(plan.get("outer_test_used_for_selection") is False, "outer test must not enter tuning selection")
    for i, job in enumerate(jobs):
        require(job.get("job_index") == i, "campaign job order/index mismatch")
        require(job.get("campaign_run_id") == plan["campaign_run_id"] and job.get("stage") == plan["stage"],
                "campaign job identity mismatch")
        require(job.get("run_id") == _job_id(plan["campaign_run_id"], i), "derived fit run-id mismatch")
        require(job.get("job_sha256") == _hash_without(job, "job_sha256"), "campaign job checksum mismatch")
        require(job.get("config_sha256"), "campaign job has no resolved plan hash")
    return plan


def split_inner_calibration(y_cal, uids):
    """Return index arrays for per-class leading inner train and trailing holdout."""
    import numpy as np

    y = np.asarray(y_cal, dtype=np.int64).reshape(-1)
    uid_values = list(uids)
    require(len(y) == len(uid_values), "inner calibration labels/UIDs differ")
    train_mask = np.zeros(len(y), dtype=bool)
    hold_mask = np.zeros(len(y), dtype=bool)
    class_counts = {}
    for label in np.unique(y):
        indices = np.flatnonzero(y == label)
        hold_n = int(math.ceil(len(indices) / 3.0))
        require(hold_n >= 1 and len(indices) - hold_n >= 3, f"too few calibration trials for inner split class {label}")
        train_mask[indices[:-hold_n]] = True
        hold_mask[indices[-hold_n:]] = True
        class_counts[str(int(label))] = {
            "calibration": int(len(indices)),
            "inner_train": int(len(indices) - hold_n),
            "inner_validation": int(hold_n),
        }
    train = np.flatnonzero(train_mask)
    hold = np.flatnonzero(hold_mask)
    require(not np.intersect1d(train, hold).size and len(train) + len(hold) == len(y), "invalid inner calibration split")
    require(len(set(uid_values[i] for i in train)) == len(train), "duplicate inner train trial UID")
    require(len(set(uid_values[i] for i in hold)) == len(hold), "duplicate inner validation trial UID")
    require(not set(uid_values[i] for i in train) & set(uid_values[i] for i in hold), "inner train/validation UID overlap")
    return train, hold, class_counts


def _require_metric(results: dict, run_id: str, key: str) -> float:
    require(run_id in results, f"missing locked run record: {run_id}")
    metrics = results[run_id]
    require(key in metrics, f"missing metric {key} in run {run_id}")
    value = float(metrics[key])
    require(math.isfinite(value), f"nonfinite metric {key} in run {run_id}")
    return value


def select_inner_grid(plan: dict, results: dict) -> dict:
    validate_campaign_plan(plan)
    require(plan["stage"] == "inner_grid", "not an inner-grid campaign")
    pairs = {}
    for dataset in DATASETS:
        n_subjects = plan["subject_counts"][dataset]
        for teacher in TEACHERS:
            for student in STUDENTS:
                scored = []
                for candidate_index in range(len(GRID)):
                    for beta in BETAS:
                        seed_means = {}
                        for seed in SEEDS:
                            jobs = [j for j in plan["jobs"] if j["dataset"] == dataset and j["teacher"] == teacher
                                    and j["student"] == student and j["candidate_index"] == candidate_index and j["seed"] == seed]
                            require(len(jobs) == n_subjects, "incomplete inner subject set; selection is locked")
                            values = [_require_metric(results, j["run_id"], beta_key(beta)) for j in jobs]
                            seed_means[str(seed)] = float(sum(values) / len(values))
                        mean = float(sum(seed_means.values()) / len(SEEDS))
                        scored.append({
                            "candidate_index": candidate_index,
                            "candidate_name": candidate_name(candidate_index),
                            "temperature": GRID[candidate_index][0],
                            "lambda_max": GRID[candidate_index][1],
                            "csp_strength": GRID[candidate_index][2],
                            "beta": beta,
                            "mean_validation_accuracy": mean,
                            "seed_mean_validation_accuracy": seed_means,
                            "complete_subject_seed_count": n_subjects * len(SEEDS),
                        })
                best = scored[0]
                for item in scored[1:]:
                    if item["mean_validation_accuracy"] > best["mean_validation_accuracy"] + 1e-9:
                        best = item
                key = pair_key(dataset, teacher, student)
                pairs[key] = {
                    "dataset": dataset, "teacher": teacher, "student": student,
                    "subject_count": n_subjects, "expected_fit_count": n_subjects * len(SEEDS) * len(GRID),
                    "selected": {k: best[k] for k in ("candidate_index", "candidate_name", "temperature", "lambda_max",
                                                       "csp_strength", "beta", "mean_validation_accuracy",
                                                       "seed_mean_validation_accuracy")},
                    "candidates": scored,
                }
    result = {
        "schema": "paper_cg_tkd_tune_selection_v1",
        "kind": "inner_grid",
        "selection_boundary": "official calibration only; outer test not read for fitting or metric",
        "plan_sha256": plan["plan_sha256"],
        "seeds": list(SEEDS), "grid": plan["grid"], "beta_grid": list(BETAS),
        "tie_rule": "maximum mean validation accuracy; within 1e-9 percentage points keep candidate and beta list order",
        "pairs": pairs,
        "fit_records": [{"run_id": j["run_id"], "config_sha256": j["config_sha256"], "metrics": results[j["run_id"]]} for j in plan["jobs"]],
    }
    result["selection_sha256"] = _hash_without(result, "selection_sha256")
    return result


def select_aux_lr_screen(plan: dict, results: dict) -> dict:
    validate_campaign_plan(plan)
    require(plan["stage"] == "aux_lr_screen", "not an auxiliary-LR screening campaign")
    students = {}
    for student in STUDENTS:
        candidate_scores = []
        for candidate_index, lr in enumerate(AUX_CANDIDATES[student]):
            condition_means = {}
            for dataset in DATASETS:
                n_subjects = plan["subject_counts"][dataset]
                for teacher in TEACHERS:
                    jobs = [j for j in plan["jobs"] if j["dataset"] == dataset and j["teacher"] == teacher
                            and j["student"] == student and j["candidate_index"] == candidate_index]
                    require(len(jobs) == n_subjects, "incomplete auxiliary-LR screen; no selection created")
                    condition_means[f"{dataset}|{teacher}"] = float(sum(
                        _require_metric(results, j["run_id"], "ours") for j in jobs) / len(jobs))
            score = float(sum(condition_means.values()) / len(condition_means))
            candidate_scores.append({"candidate_index": candidate_index, "aux_head_lr": lr,
                                     "mean_condition_accuracy": score, "condition_means": condition_means})
        baseline_index = AUX_CANDIDATES[student].index(AUX_BASELINES[student])
        best_score = max(item["mean_condition_accuracy"] for item in candidate_scores)
        if candidate_scores[baseline_index]["mean_condition_accuracy"] == best_score:
            selected = candidate_scores[baseline_index]
        else:
            selected = next(item for item in candidate_scores if item["mean_condition_accuracy"] == best_score)
        students[student] = {
            "baseline_candidate_index": baseline_index,
            "baseline_aux_head_lr": AUX_BASELINES[student],
            "selected_candidate_index": selected["candidate_index"],
            "selected_aux_head_lr": selected["aux_head_lr"],
            "candidate_scores": candidate_scores,
            "selection_scope": "seed 666 inner calibration validation only",
        }
    result = {
        "schema": "paper_cg_tkd_tune_selection_v1",
        "kind": "aux_lr_screen",
        "plan_sha256": plan["plan_sha256"],
        "selection_boundary": "official calibration only; outer test not read for fitting or metric",
        "students": students,
        "fit_records": [{"run_id": j["run_id"], "config_sha256": j["config_sha256"], "metrics": results[j["run_id"]]} for j in plan["jobs"]],
        "tie_rule": "highest unrounded accuracy; keep baseline if exactly tied for highest, else candidate order",
    }
    result["selection_sha256"] = _hash_without(result, "selection_sha256")
    return result


def summarize_aux_lr_review(plan: dict, results: dict, selection: dict) -> dict:
    validate_campaign_plan(plan)
    selection, selection_sha = _selection_payload(selection, "aux_lr_screen")
    require(plan["stage"] == "aux_lr_review" and plan["selection_sha256"] == selection_sha,
            "review plan is not locked to this screening selection")
    out = {}
    for student in STUDENTS:
        chosen = selection["students"][student]
        selected_lr = float(chosen["selected_aux_head_lr"])
        baseline_lr = float(chosen["baseline_aux_head_lr"])
        by_seed = {}
        condition_diffs = {}
        for seed in REVIEW_SEEDS:
            condition_diffs[str(seed)] = {}
            for dataset in DATASETS:
                n_subjects = plan["subject_counts"][dataset]
                for teacher in TEACHERS:
                    jobs = [j for j in plan["jobs"] if j["dataset"] == dataset and j["teacher"] == teacher
                            and j["student"] == student and j["seed"] == seed]
                    require(len(jobs) == n_subjects * (1 if selected_lr == baseline_lr else 2),
                            "incomplete locked auxiliary review; no selection fallback is allowed")
                    subject_diffs = []
                    for job in jobs:
                        value = _require_metric(results, job["run_id"], "ours")
                        roles = job["comparison_roles"]
                        record = out.setdefault("_metric_index", {}).setdefault(
                            (dataset, teacher, student, int(job["subject"]), seed), {})
                        for role in roles:
                            record[role] = value
                    for subject in range(1, n_subjects + 1):
                        record = out["_metric_index"].get((dataset, teacher, student, subject, seed), {})
                        require("baseline" in record and "selected" in record,
                                "review role missing from a subject; no selection fallback is allowed")
                        subject_diffs.append(float(record["selected"] - record["baseline"]))
                    condition_diffs[str(seed)][f"{dataset}|{teacher}"] = float(sum(subject_diffs) / len(subject_diffs))
            by_seed[str(seed)] = float(sum(condition_diffs[str(seed)].values()) / len(condition_diffs[str(seed)]))
        task_means = {}
        for dataset in DATASETS:
            values = [condition_diffs[str(seed)][f"{dataset}|{teacher}"] for seed in REVIEW_SEEDS for teacher in TEACHERS]
            task_means[dataset] = float(sum(values) / len(values))
        positive_tasks = sum(value > 0 for value in task_means.values())
        changed = selected_lr != baseline_lr
        accepted = changed and all(value > 0 for value in by_seed.values()) and positive_tasks >= 3
        out[student] = {
            "baseline_aux_head_lr": baseline_lr,
            "screen_selected_aux_head_lr": selected_lr,
            "review_seed_mean_paired_differences_pp": by_seed,
            "task_teacher_seed_mean_paired_differences_pp": task_means,
            "positive_task_count": positive_tasks,
            "review_gate_passed": bool(accepted),
            "recommended_aux_head_lr": selected_lr if accepted else baseline_lr,
            "decision_scope": "calibration-internal only; outer test excluded",
        }
    out.pop("_metric_index", None)
    result = {
        "schema": "paper_cg_tkd_tune_review_v1",
        "kind": "aux_lr_review",
        "plan_sha256": plan["plan_sha256"],
        "selection_sha256": selection_sha,
        "outer_test_used_for_selection": False,
        "students": out,
    }
    result["report_sha256"] = _hash_without(result, "report_sha256")
    return result
