"""Dispatch from the canonical method name, with no fallback trainer."""

import json
import os
import platform
import random
import re
import sys
import time
import traceback
from importlib import import_module
from pathlib import Path

from experiments.storage import require_external_output, require_report_output

from . import records
from .records import ARTIFACTS, REPORTS, archive_sources, identity, measure, write
from .registry import Registry, digest, require

HANDLERS = {
    "vanilla_kd": "kd3_final",
    "logit_std": "kd3_final",
    "fitnets": "kd3_final",
    "dlink": "kd3_final",
    "kd_offline": "offline",
    "teacher_ce_100": "baselines",
    "student_ce": "baselines",
    "tkd": "tkd",
    "cg_tkd": "cg_tkd",
    # Resolve pre-rename run plans and queued jobs through compatibility shims.
    "wcc": "tkd",
    "wcc_p": "cg_tkd",
}


def run_method(task):
    handler = HANDLERS[task.method]
    return import_module(f".{handler}", __package__).run(task)


def guard(plan, run_id, confirm):
    require(confirm, "train requires --confirm-train")
    require(re.fullmatch("[A-Za-z0-9][A-Za-z0-9._-]{0,99}", run_id), "invalid run id")
    require(os.environ.get("TMUX"), "training requires a named tmux session")
    require(
        not os.environ.get("CUDA_VISIBLE_DEVICES"),
        "use physical GPU numbering without CUDA_VISIBLE_DEVICES",
    )


def reserve(gpu):
    import fcntl

    import torch

    from .dispatch import (
        RESOURCE_LOCK,
        eligible_gpus,
        settings,
        shared_workers,
        snapshot,
    )

    policy = settings()
    RESOURCE_LOCK.parent.mkdir(exist_ok=True, parents=True)
    while True:
        with RESOURCE_LOCK.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            active = shared_workers()
            for f in (ARTIFACTS / "active").glob("*.json"):
                pid = int(f.stem)
                if Path(f"/proc/{pid}").exists():
                    active[pid] = json.loads(f.read_text())
                else:
                    f.unlink(missing_ok=True)
            choices = eligible_gpus(snapshot(), active, policy, gpu)
            if choices and len(active) < policy["shared_workers_limit"]:
                selected = choices[0]["gpu"]
                torch.cuda.set_device(selected)
                torch.empty(1, device=f"cuda:{selected}")
                write(ARTIFACTS / "active" / f"{os.getpid()}.json", dict(gpu=selected))
                return torch.device(f"cuda:{selected}")
        time.sleep(10)


def environment():
    """Record the modules actually imported, even with stale duplicate dist-info."""
    packages, locations = {}, {}
    for label, module in (
        ("torch", "torch"),
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("mne", "mne"),
        ("scikit-learn", "sklearn"),
        ("pyyaml", "yaml"),
        ("pandas", "pandas"),
    ):
        loaded = import_module(module)
        version = getattr(loaded, "__version__", None)
        require(bool(version), f"missing loaded version for {module}")
        packages[label] = str(version)
        locations[label] = str(Path(loaded.__file__).resolve())
    torch = import_module("torch")
    return dict(
        python=sys.version,
        executable=sys.executable,
        platform=platform.platform(),
        packages=packages,
        module_files=locations,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
    )


def checked_plan(plan):
    """Only an approved registry or versioned experiment recipe may supply parameters."""
    if plan.get("paper_tune") is not None:
        from .paper_tune import validate_resolved_plan
        return validate_resolved_plan(plan)
    if plan.get("paper_recipe") is not None:
        from .paper import validate_resolved_plan
        return validate_resolved_plan(plan)
    if plan["method"] in ("vanilla_kd", "logit_std", "fitnets", "dlink"):
        from .kd3_final import checked_plan as check_kd3_plan
        return check_kd3_plan(plan)
    selection = (plan["method"], plan["dataset"], plan["key"])
    current = Registry(selection=selection).plan(
        plan["method"],
        plan["dataset"],
        plan["key"],
        plan["subject"],
        plan["seed"],
        plan.get("fusion", {}).get("mode"),
    )
    require(
        digest(current) == digest(plan), "configuration differs from final or changed while queued"
    )
    return current


def execute(plan, run_id, gpu, confirm):
    guard(plan, run_id, confirm)
    plan = checked_plan(plan)
    folder = require_external_output(ARTIFACTS / "runs" / run_id)
    report_path = require_report_output(REPORTS / "runs" / (run_id + ".json"))
    require(not report_path.exists(), "report already exists")
    folder.mkdir(parents=True, exist_ok=False)

    started_at = records.utc_now()
    started_clock = time.monotonic()
    run_record = records.new_run_record(
        run_id, plan, folder, report_path, started_at, records.git_identity()
    )
    records.write_run_record(folder, run_record, create=True)
    try:
        write(folder / "plan.json", plan)
        print(f"run {run_id}, configuration {plan['config_sha256']}", flush=True)
        if os.getpriority(os.PRIO_PROCESS, 0) < 10:
            os.setpriority(os.PRIO_PROCESS, 0, 10)
        import numpy as np
        import torch

        from .native_core import load_task

        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        loaded = environment()
        if HANDLERS[plan["method"]] == "offline":
            from .offline import check_runtime

            check_runtime(plan["params"])
        device = reserve(gpu)
        plan = checked_plan(plan)
        torch.backends.cudnn.deterministic = plan["protocol"]["cudnn_deterministic"]
        torch.backends.cudnn.benchmark = plan["protocol"]["cudnn_benchmark"]
        torch.backends.cudnn.allow_tf32 = plan["protocol"]["numerics"]["cudnn_allow_tf32"]
        torch.backends.cuda.matmul.allow_tf32 = plan["protocol"]["numerics"]["matmul_allow_tf32"]
        seed = plan["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        code = identity()
        run_record["git"] = code.get("git", {})
        records.write_run_record(folder, run_record)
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
        records.write_run_record(folder, run_record)
        env = dict(
            **loaded,
            gpu=torch.cuda.get_device_name(device),
            cpu_threads=torch.get_num_threads(),
            interop_threads=torch.get_num_interop_threads(),
            workers=0,
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            numerics=dict(
                cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            ),
            cudnn_benchmark=torch.backends.cudnn.benchmark,
        )
        scheduling = {}
        write(folder / "runtime.json", dict(env, device=str(device), scheduling=scheduling))
        run_record["runtime"] = records.runtime_record(env, device)
        records.write_run_record(folder, run_record)

        task = load_task(plan, device)
        run_record["data"] = records.data_record(task.trace, plan)
        records.write_run_record(folder, run_record)
        write(folder / "split.json", task.trace)
        outputs = run_method(task)
        metrics, prediction_sha256 = measure(task, outputs, folder)
        write(folder / "trace.json", task.trace)
        # Preserve the complete input archive. Unrelated edits to another method
        # are not a change to the source or this run's verified training plan.
        require(identity()["source_sha256"] == code["source_sha256"], "source changed during run")
        checked_plan(plan)
        runtime_sha = digest(
            dict(
                source=code["source_sha256"],
                env=env,
                weights={k: v.get("pretrained_sha256") for k, v in task.trace["models"].items()},
            )
        )
        result = dict(
            run_id=run_id,
            metrics=metrics,
            config_sha256=plan["config_sha256"],
            runtime_sha256=runtime_sha,
            data_sha256=digest(task.trace["arrays"]),
            prediction_sha256=prediction_sha256,
            metric=task.protocol["metric"],
            arm=task.p.get("default_arm", ""),
            fusion_mode=plan.get("fusion", {}).get("mode", ""),
            subjects=task.protocol["num_subjects"],
            seeds=task.protocol["seeds"],
            **{k: plan[k] for k in ("method", "dataset", "key", "subject", "seed")},
        )
        write(folder / "completed.json", result)
        write(report_path, result)
        run_record["runtime"]["training_runtime_sha256"] = runtime_sha
        run_record["status"] = "succeeded"
        run_record["finished_at_utc"] = records.utc_now()
        run_record["duration_seconds"] = round(time.monotonic() - started_clock, 6)
        run_record["artifacts"] = records.artifact_manifest(folder)
        report_artifact = records.external_artifact(report_path)
        run_record["external_artifacts"] = (
            {"report": report_artifact} if report_artifact is not None else {}
        )
        records.write_run_record(folder, run_record)
        return result
    except BaseException as error:
        failure_path = folder / "failure.json"
        if not failure_path.exists():
            write(failure_path, dict(error=traceback.format_exc()))
        run_record["status"] = "failed"
        run_record["failure"] = {"type": type(error).__name__}
        run_record["finished_at_utc"] = records.utc_now()
        run_record["duration_seconds"] = round(time.monotonic() - started_clock, 6)
        run_record["artifacts"] = records.artifact_manifest(folder)
        report_artifact = records.external_artifact(report_path)
        run_record["external_artifacts"] = (
            {"report": report_artifact} if report_artifact is not None else {}
        )
        records.write_run_record(folder, run_record)
        raise
    finally:
        (ARTIFACTS / "active" / f"{os.getpid()}.json").unlink(missing_ok=True)
