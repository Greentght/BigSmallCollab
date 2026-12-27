"""One-fold LOSO execution, memory-first GPU dispatch and durable provenance."""
from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import platform
import random
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments import baselines, cg_tkd, mi as fixed, tkd
from experiments.records import (
    ARTIFACTS,
    REPORTS,
    archive_sources,
    artifact_manifest,
    data_record,
    external_artifact,
    identity,
    measure,
    new_run_record,
    read_run_record,
    runtime_record,
    utc_now,
    write,
    write_run_record,
)
from experiments.registry import digest, require
from experiments.storage import RESULTS_ROOT, require_external_output, require_report_output
from experiments.native_core import Task

from . import kd_baselines, temporal_ce
from .data import SEEDS, load_split
from .plan import validate_envelope


RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")
GPU_MIN_FREE_MIB = 8192


def _package_versions(names):
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as error:
            raise RuntimeError(f"required Python package is not installed: {name}") from error
    return versions


def _needs_mirepnet_helper(plan):
    return (
        "mirepnet" in plan.get("native", {})
        and plan.get("method") not in ("student_ce", "temporal_ce")
    )


def preflight_many(plans, device_kind):
    require(plans, "run selection is empty")
    require(device_kind in ("cpu", "cuda"), "unsupported device kind")
    required = ["numpy", "scipy", "torch", "scikit-learn", "mne", "threadpoolctl"]
    missing = [
        name
        for name in required
        if importlib.util.find_spec("sklearn" if name == "scikit-learn" else name) is None
    ]
    require(not missing, "missing runtime packages: " + ", ".join(missing))
    if device_kind == "cuda":
        require(
            "CUDA_VISIBLE_DEVICES" not in os.environ,
            "use physical GPU IDs and unset CUDA_VISIBLE_DEVICES",
        )
        require(torch.cuda.is_available(), "CUDA is unavailable in the active interpreter")
    versions = _package_versions(required)
    if any(_needs_mirepnet_helper(plan) for plan in plans):
        helper = os.environ.get("MIREPNET_PYTHON")
        require(
            bool(helper),
            "MIREPNET_PYTHON must point to the retained MIRepNet input interpreter "
            "(the paper wrapper configures this)",
        )
        probe = (
            "import json,numpy,scipy,mne,sys;"
            "print(json.dumps({'python':sys.executable,'numpy':numpy.__version__,"
            "'scipy':scipy.__version__,'mne':mne.__version__},sort_keys=True))"
        )
        try:
            helper_info = json.loads(
                subprocess.check_output(
                    [helper, "-B", "-c", probe],
                    text=True,
                    stderr=subprocess.STDOUT,
                    timeout=30,
                )
            )
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            raise RuntimeError("MIREPNET_PYTHON preflight failed") from error
        expected = {"numpy": "1.24.4", "scipy": "1.11.4", "mne": "1.6.1"}
        actual = {name: helper_info.get(name) for name in expected}
        require(
            actual == expected,
            "MIREPNET_PYTHON package versions differ from retained MIRepNet numerics: "
            + json.dumps(actual, sort_keys=True),
        )
        for name, value in actual.items():
            versions["mirepnet_helper_" + name] = value
    return versions


def preflight(plan, device_kind):
    return preflight_many([plan], device_kind)


def _gpu_snapshot():
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    result = {}
    for line in output.splitlines():
        index, free = (piece.strip() for piece in line.split(",", 1))
        result[int(index)] = int(float(free))
    require(set(range(7)) <= set(result), "7002 GPU inventory does not include physical GPUs 0-6")
    return result


def choose_gpu(requested=None, *, wait=True, poll_seconds=30):
    require(type(poll_seconds) in (int, float) and poll_seconds > 0,
            "GPU polling interval must be positive")
    while True:
        free = _gpu_snapshot()
        primary = {index: free[index] for index in range(1, 7)}
        eligible = {index: value for index, value in primary.items()
                    if value >= GPU_MIN_FREE_MIB}
        fallback_allowed = not eligible and all(
            value < GPU_MIN_FREE_MIB for value in primary.values()
        )
        chosen = None
        if requested is None:
            if eligible:
                chosen = max(eligible, key=lambda index: free[index])
            elif fallback_allowed and free[0] >= GPU_MIN_FREE_MIB:
                chosen = 0
        else:
            require(type(requested) is int and 0 <= requested <= 6,
                    "GPU must be a physical ID 0-6")
            if requested == 0:
                if fallback_allowed and free[0] >= GPU_MIN_FREE_MIB:
                    chosen = 0
            elif free[requested] >= GPU_MIN_FREE_MIB:
                chosen = requested
        if chosen is not None:
            return chosen, {
                "policy": "memory_first_7002_loso",
                "selected_gpu": chosen,
                "free_memory_mib_at_dispatch": free[chosen],
                "gpu_free_memory_mib": {str(k): v for k, v in sorted(free.items())},
                "minimum_free_memory_mib": GPU_MIN_FREE_MIB,
                "gpu0_fallback_allowed": fallback_allowed,
            }
        message = (
            "no LOSO GPU currently satisfies the 8192 MiB dispatch rule"
            if requested is None
            else f"requested GPU{requested} is not currently eligible"
        )
        if not wait:
            raise RuntimeError(message + "; wait and retry")
        print(message + f"; checking again in {poll_seconds}s (Ctrl-C to stop)",
              file=sys.stderr, flush=True)
        time.sleep(poll_seconds)


def _make_task(plan, device):
    support_seed = plan["seed"] if plan["seed"] is not None else SEEDS[0]
    split, source_identity = load_split(
        plan["dataset"], int(plan["subject"]) - 1, int(support_seed)
    )
    arrays = {
        name: fixed.array_sha(np.asarray(split[name]))
        for name in ("x_cal_raw", "x_test_raw", "y_cal", "y_test")
    }
    trace = {
        "source": source_identity["source_manifest_sha256"],
        "calibration_uids": split["train"],
        "test_uids": split["val"],
        "arrays": arrays,
        "loso_source": source_identity,
        "support_cache_seed": support_seed,
    }
    if plan["method"] == "csp_lda":
        return SimpleNamespace(
            plan=plan,
            split=split,
            device=device,
            d=plan["dataset"],
            p=plan["params"],
            method=plan["method"],
            seed=plan["seed"],
            protocol=plan["protocol"],
            classes=int(plan["protocol"]["classes"]),
            names=(),
            y=torch.as_tensor(
                np.asarray(split["y_cal"], dtype=np.int64),
                dtype=torch.long,
                device=device,
            ),
            weight=None,
            trace=trace,
        )
    task = Task(plan, split, device)
    task.trace.update(trace)
    return task


def _dispatch(task):
    method = task.plan["method"]
    if method in ("student_ce", "teacher_ce_100"):
        return baselines.run(task)
    if method == "temporal_ce":
        return temporal_ce.run(task)
    if method in kd_baselines.METHODS:
        return kd_baselines.run(task)
    if method == "cg_tkd":
        return cg_tkd.run(task)
    if method == "tkd":
        return tkd.run(task)
    if method == "csp_lda":
        from . import csp_lda

        return csp_lda.run(task)
    raise ValueError("unsupported LOSO implementation: " + method)


def _primary_prediction_key(plan):
    display = plan["display_method"]
    if display in ("Student Only", "Teacher 100"):
        return plan["key"]
    if display == "CSP+LDA":
        return "lda"
    if display in ("CG-TKD", "Temporal-CE", "TKD"):
        return "fused"
    parts = str(plan["key"]).split("_")
    require(len(parts) == 2, "paired LOSO method has no student key")
    return parts[1]


def _environment(packages, device, schedule):
    env = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cpu_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "workers": 0,
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "numerics": {
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        },
    }
    return env, {
        "device": str(device),
        "scheduling": schedule,
    }


def _effective_entry(entry, attempt_suffix=None):
    if attempt_suffix is None:
        return entry
    require(
        isinstance(attempt_suffix, str)
        and RUN_ID_RE.fullmatch(attempt_suffix) is not None,
        "attempt suffix must be a nonempty run-ID-safe string",
    )
    effective = f"{entry['run_id']}-attempt-{attempt_suffix}"
    require(
        RUN_ID_RE.fullmatch(effective) is not None,
        "attempt run ID exceeds the 100-character limit",
    )
    return dict(entry, run_id=effective)


def _require_run_context(run_id, confirm):
    require(RUN_ID_RE.fullmatch(run_id) is not None, "invalid run ID")
    require(confirm, "run requires --confirm-train")
    require(bool(os.environ.get("TMUX")), "run requires a named tmux session")


class QueuePreflightError(ValueError):
    def __init__(self, summary):
        self.summary = summary
        super().__init__(json.dumps(summary, ensure_ascii=False, sort_keys=True))


def prepare_run_batch(
    entries,
    *,
    confirm,
    device_kind,
    requested_gpu=None,
    resume=False,
    attempt_suffix=None,
):
    """Validate the whole selected batch before the first run can reserve output."""
    require(entries, "run selection is empty")
    from .plan import validate_entry_recipe

    canonical_entries = list(entries)
    for entry in canonical_entries:
        plan = entry["resolved_plan"]
        require(entry["entry_sha256"] == digest(plan),
                f"selected plan entry checksum mismatch: {entry['run_id']}")
        validate_entry_recipe(entry, plan["suite_id"])
    effective_entries = [
        _effective_entry(entry, attempt_suffix) for entry in canonical_entries
    ]
    effective_ids = [entry["run_id"] for entry in effective_entries]
    require(len(effective_ids) == len(set(effective_ids)), "selected batch has duplicate run IDs")
    for entry in effective_entries:
        _require_run_context(entry["run_id"], confirm)

    packages = preflight_many(
        [entry["resolved_plan"] for entry in effective_entries], device_kind
    )
    if device_kind == "cpu":
        require(requested_gpu is None, "CPU run cannot specify a GPU")
        for entry in effective_entries:
            plan = entry["resolved_plan"]
            require(
                all(
                    spec.get("randomness", {}).get("implementation")
                    != "legacy_pair_global_stream_v1"
                    for spec in plan.get("native", {}).values()
                ),
                "legacy paired RNG replay requires CUDA for training; CPU is inference-only",
            )
    require(
        os.environ.get("BSC_DATA_ROOT")
        and os.environ.get("BSC_ARTIFACT_ROOT")
        and os.environ.get("BSC_PRETRAINED_WEIGHTS"),
        "set BSC_DATA_ROOT, BSC_ARTIFACT_ROOT and BSC_PRETRAINED_WEIGHTS before run",
    )

    runnable, skipped, blocked = [], [], []
    for entry in effective_entries:
        run_id = entry["run_id"]
        report_path = require_report_output(REPORTS / "runs" / (run_id + ".json"))
        folder = require_external_output(ARTIFACTS / "runs" / run_id)
        occupied = folder.exists() or report_path.exists()
        if not occupied:
            runnable.append(entry)
            continue
        if resume:
            try:
                verified = verify_entry(entry)
                skipped.append({"run_id": run_id, "state": "verified-success",
                                "primary_accuracy_percent": verified["primary_accuracy_percent"]})
            except Exception as error:
                blocked.append({
                    "run_id": run_id,
                    "state": "occupied-invalid-or-incomplete",
                    "error": f"{type(error).__name__}: {error}",
                })
        else:
            blocked.append({
                "run_id": run_id,
                "state": "already-exists",
                "folder_exists": folder.exists(),
                "report_exists": report_path.exists(),
            })
    if blocked:
        raise QueuePreflightError({
            "status": "blocked-before-run",
            "selected_count": len(effective_entries),
            "attempt_suffix": attempt_suffix,
            "resume": bool(resume),
            "skipped_verified": skipped,
            "blocked": blocked,
            "hint": (
                "Use --resume to skip verified successes. Preserve failed or damaged runs "
                "and retry them with a new --attempt-suffix."
            ),
        })
    return {"entries": runnable, "skipped_verified": skipped, "packages": packages}


def run_entry(
    entry,
    *,
    confirm=False,
    device_kind="cuda",
    requested_gpu=None,
    packages=None,
):
    run_id = entry["run_id"]
    plan = entry["resolved_plan"]
    _require_run_context(run_id, confirm)
    require(entry["entry_sha256"] == digest(plan), "selected plan entry checksum mismatch")
    if packages is None:
        packages = preflight(plan, device_kind)
    elif not _needs_mirepnet_helper(plan):
        packages = {
            key: value
            for key, value in packages.items()
            if not key.startswith("mirepnet_helper_")
        }
    if device_kind == "cpu":
        require(requested_gpu is None, "CPU run cannot specify a GPU")
        native_specs = plan.get("native", {}).values()
        require(
            all(
                spec.get("randomness", {}).get("implementation")
                != "legacy_pair_global_stream_v1"
                for spec in native_specs
            ),
            "legacy paired RNG replay requires CUDA for training; CPU is inference-only",
        )
        device = torch.device("cpu")
        schedule = {
            "policy": "cpu_single_thread",
            "selected_gpu": None,
            "free_memory_mib_at_dispatch": None,
        }
        require(
            os.environ.get("BSC_DATA_ROOT")
            and os.environ.get("BSC_ARTIFACT_ROOT")
            and os.environ.get("BSC_PRETRAINED_WEIGHTS"),
            "set BSC_DATA_ROOT, BSC_ARTIFACT_ROOT and BSC_PRETRAINED_WEIGHTS before run",
        )
        report_path = require_report_output(REPORTS / "runs" / (run_id + ".json"))
        folder = require_external_output(ARTIFACTS / "runs" / run_id)
        require(
            not folder.exists() and not report_path.exists(),
            "run or report already exists; use --resume only for verified success or --attempt-suffix for a new attempt",
        )
    else:
        require(
            os.environ.get("BSC_DATA_ROOT")
            and os.environ.get("BSC_ARTIFACT_ROOT")
            and os.environ.get("BSC_PRETRAINED_WEIGHTS"),
            "set BSC_DATA_ROOT, BSC_ARTIFACT_ROOT and BSC_PRETRAINED_WEIGHTS before run",
        )
        report_path = require_report_output(REPORTS / "runs" / (run_id + ".json"))
        folder = require_external_output(ARTIFACTS / "runs" / run_id)
        require(
            not folder.exists() and not report_path.exists(),
            "run or report already exists; use --resume only for verified success or --attempt-suffix for a new attempt",
        )
        require(torch.cuda.is_available(), "CUDA is unavailable in the active interpreter")
        chosen, schedule = choose_gpu(requested_gpu, wait=True)
        torch.cuda.set_device(chosen)
        device = torch.device("cuda", chosen)
    # Recheck after a possibly long GPU wait; another process may have reserved it.
    require(
        not folder.exists() and not report_path.exists(),
        "run or report appeared while waiting; it was left untouched",
    )
    folder.mkdir(parents=True, exist_ok=False)

    started_at = utc_now()
    started_clock = time.monotonic()
    run_record = new_run_record(
        run_id, plan, folder, report_path, started_at, identity().get("git", {})
    )
    if plan["method"] == "csp_lda":
        run_record["execution"]["teacher"] = None
        run_record["execution"]["student"] = None
        run_record["execution"]["protocol"] = {
            "scope": "leave_one_subject_out",
            "split": plan["protocol"]["split"],
            "few_shot": False,
            "loso": True,
        }
    write_run_record(folder, run_record, create=True)

    try:
        write(folder / "plan.json", plan)
        print(
            f"run {run_id}, configuration {plan['config_sha256']}",
            flush=True,
        )
        if os.getpriority(os.PRIO_PROCESS, 0) < 10:
            os.setpriority(os.PRIO_PROCESS, 0, 10)

        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        torch.backends.cudnn.deterministic = bool(
            plan["protocol"].get("cudnn_deterministic", False)
        )
        torch.backends.cudnn.benchmark = bool(plan["protocol"].get("cudnn_benchmark", False))
        numerics = plan["protocol"].get("numerics", {})
        if numerics:
            torch.backends.cudnn.allow_tf32 = bool(numerics["cudnn_allow_tf32"])
            torch.backends.cuda.matmul.allow_tf32 = bool(numerics["matmul_allow_tf32"])
        seed = plan["seed"]
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)

        code = identity()
        run_record["git"] = code.get("git", {})
        write_run_record(folder, run_record)
        source_archive = archive_sources(code)
        source_manifest = dict(code, source_archive=source_archive)
        write(folder / "sources.json", source_manifest)
        run_record["source"] = {
            "source_sha256": code["source_sha256"],
            "archive_manifest_sha256": code["archive_sha256"],
            "archive_path": source_archive["path"],
            "archive_relative_path": source_archive["relative_path"],
            "archive_sha256": source_archive["sha256"],
            "source_file_count": len(code["files"]),
        }
        write_run_record(folder, run_record)

        env, env_file = _environment(packages, device, schedule)
        write(folder / "runtime.json", {**env, **env_file})
        run_record["runtime"] = runtime_record(env, device)
        write_run_record(folder, run_record)

        task = _make_task(plan, device)
        run_record["data"] = data_record(task.trace, plan)
        write_run_record(folder, run_record)
        write(folder / "split.json", task.trace)
        outputs = _dispatch(task)
        metrics, prediction_sha256 = measure(task, outputs, folder)
        write(folder / "trace.json", task.trace)
        require(
            identity()["source_sha256"] == code["source_sha256"],
            "source changed during execution",
        )
        primary = _primary_prediction_key(plan)
        require(primary in metrics, f"primary output {primary} is missing")
        result = {
            "run_id": run_id,
            "suite_id": plan["suite_id"],
            "method": plan["method"],
            "display_method": plan["display_method"],
            "dataset": plan["dataset"],
            "key": plan["key"],
            "subject": plan["subject"],
            "seed": plan["seed"],
            "primary_output": plan["primary_output"],
            "primary_prediction_key": primary,
            "primary_accuracy_percent": metrics[primary],
            "metrics": metrics,
            "config_sha256": plan["config_sha256"],
            "runtime_sha256": digest(
                {
                    "source": code["source_sha256"],
                    "environment": env,
                    "weights": {
                        key: value.get("pretrained_sha256")
                        for key, value in task.trace.get("models", {}).items()
                    },
                }
            ),
            "data_sha256": digest(task.trace["arrays"]),
            "prediction_sha256": prediction_sha256,
            "metric": plan["protocol"]["metric"],
            "arm": plan.get("params", {}).get("default_arm", ""),
            "fusion_mode": plan.get("fusion", {}).get("mode", ""),
            "subjects": plan["protocol"]["num_subjects"],
            "seeds": plan["protocol"]["seeds"],
            "main_table_key": plan["main_table_key"],
        }
        write(folder / "completed.json", result)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        write(report_path, result)
        run_record["runtime"]["training_runtime_sha256"] = result["runtime_sha256"]
        run_record["status"] = "succeeded"
        run_record["finished_at_utc"] = utc_now()
        run_record["duration_seconds"] = round(time.monotonic() - started_clock, 6)
        run_record["artifacts"] = artifact_manifest(folder)
        report_artifact = external_artifact(report_path)
        run_record["external_artifacts"] = (
            {"report": report_artifact} if report_artifact is not None else {}
        )
        write_run_record(folder, run_record)
        return result
    except BaseException as error:
        failure_path = folder / "failure.json"
        if not failure_path.exists():
            write(failure_path, {"error": traceback.format_exc()})
        run_record["status"] = "failed"
        run_record["failure"] = {"type": type(error).__name__}
        run_record["finished_at_utc"] = utc_now()
        run_record["duration_seconds"] = round(time.monotonic() - started_clock, 6)
        run_record["artifacts"] = artifact_manifest(folder)
        report_artifact = external_artifact(report_path)
        run_record["external_artifacts"] = (
            {"report": report_artifact} if report_artifact is not None else {}
        )
        write_run_record(folder, run_record)
        raise


def verify_entry(entry):
    run_id = entry["run_id"]
    folder = require_external_output(ARTIFACTS / "runs" / run_id)
    record = read_run_record(folder)
    require(record.get("status") == "succeeded", f"run is not successful: {run_id}")
    completed_path = folder / "completed.json"
    completed = json.loads(completed_path.read_text(encoding="utf-8"))
    require(completed.get("run_id") == run_id, "completed record run ID mismatch")
    require(completed.get("main_table_key") == entry["resolved_plan"]["main_table_key"],
            "completed result key differs from plan")
    with np.load(folder / "predictions.npz", allow_pickle=False) as archive:
        require("y" in archive.files and "trial_uid" in archive.files,
                "prediction archive is missing labels or trial UIDs")
        labels = np.asarray(archive["y"], dtype=np.int64).reshape(-1)
        prediction_key = completed["primary_prediction_key"]
        require(prediction_key in archive.files, "primary prediction matrix is missing")
        scores = np.asarray(archive[prediction_key])
        require(scores.shape == (len(labels), int(entry["resolved_plan"]["protocol"]["classes"])),
                "primary prediction shape mismatch")
        accuracy = float((scores.argmax(axis=1) == labels).mean() * 100.0)
    require(
        abs(accuracy - float(completed["primary_accuracy_percent"])) <= 1e-10,
        "recomputed primary accuracy differs from completed result",
    )
    return {
        "run_id": run_id,
        "status": "succeeded",
        "primary_accuracy_percent": accuracy,
        "prediction_sha256": completed["prediction_sha256"],
    }
