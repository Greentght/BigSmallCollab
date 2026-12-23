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

from .records import ARTIFACTS, REPORTS, archive_sources, identity, measure, write
from .registry import MI, OFFLINE, Registry, digest, require

HANDLERS = {
    "fusion_concat": "offline",
    "fusion_gate": "offline",
    "kd_offline": "offline",
    "teacher_ft": "baselines",
    "teacher_ce_100": "baselines",
    "student_ce": "baselines",
    "wcc": "wcc",
    "wcc_p": "wcc_p",
    "wcc_linear_post": "wcc",
    "csp_transfer": "csp",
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


def available_slots(choices, policy, limit):
    if limit is None:
        return choices, policy["shared_workers_limit"]
    require(type(limit) is int and 1 <= limit <= 15, "invalid shared worker limit")
    candidates = [
        item for item in choices if item["utilization_percent"] < 80 and item["free_mb"] >= 12288
    ]
    return candidates, limit


def reserve(gpu, shared_worker_limit=None):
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
            choices, limit = available_slots(choices, policy, shared_worker_limit)
            if choices and len(active) < limit:
                selected = choices[0]["gpu"]
                torch.cuda.set_device(selected)
                if shared_worker_limit is not None:
                    # Bound this worker's PyTorch allocator on the selected card.
                    torch.cuda.set_per_process_memory_fraction(0.25, selected)
                    print(
                        f"GPU {selected}, shared workers {len(active) + 1}/{limit}, "
                        f"utilization {choices[0]['utilization_percent']}%, "
                        f"free {choices[0]['free_mb']} MiB, allocator cap 25%",
                        flush=True,
                    )
                torch.empty(1, device=f"cuda:{selected}")
                write(ARTIFACTS / "active" / f"{os.getpid()}.json", dict(gpu=selected))
                return torch.device(f"cuda:{selected}")
        time.sleep(10 if shared_worker_limit is None else 3)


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
    """Only the live final registry may supply the actual training parameters."""
    selection = (plan["method"], plan["dataset"], plan["key"])
    current = Registry(selection=selection).plan(
        plan["method"],
        plan["dataset"],
        plan["key"],
        plan["subject"],
        plan["seed"],
        plan["params"].get("default_arm"),
        plan.get("fusion", {}).get("mode"),
    )
    require(
        digest(current) == digest(plan), "configuration differs from final or changed while queued"
    )
    return current


def execute(plan, run_id, gpu, confirm, *, fresh_group=None, shared_worker_limit=None):
    if shared_worker_limit is not None:
        require(fresh_group is not None, "custom shared limit needs a fresh group")
        available_slots([], {}, shared_worker_limit)
    if fresh_group is not None:
        require(run_id is None, "use either a run id or a fresh group")
        require(
            plan["dataset"] in MI and plan["method"] in ("teacher_ft", "student_ce", *OFFLINE),
            "fresh groups support only MI 10-epoch teachers, students and offline controls",
        )
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,74}", fresh_group), "invalid fresh group")
        run_id = f"{fresh_group}.{plan['method']}"
    guard(plan, run_id, confirm)
    plan = checked_plan(plan)
    folder = require_external_output(ARTIFACTS / "runs" / run_id)
    report_path = require_report_output(REPORTS / "runs" / (run_id + ".json"))
    require(not report_path.exists(), "report already exists")
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "plan.json", plan)
    print(f"run {run_id}, configuration {plan['config_sha256']}", flush=True)
    try:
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
        device = reserve(gpu, shared_worker_limit)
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
        archive_sources(code)
        write(folder / "sources.json", code)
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
        if shared_worker_limit is not None:
            scheduling = dict(
                shared_worker_limit=shared_worker_limit,
                min_free_mb=12288,
                utilization_below_percent=80,
                allocator_fraction=0.25,
            )
        write(folder / "runtime.json", dict(env, device=str(device), scheduling=scheduling))
        task = load_task(plan, device)
        if fresh_group is not None:
            task.trace.update(
                fresh_group=fresh_group,
                source_archive=code["archive_sha256"],
                source_code=code["source_sha256"],
            )
        write(folder / "split.json", task.trace)
        outputs = run_method(task)
        if hasattr(task, "ce_export"):
            from .baselines import save_export

            save_export(task, folder)
        metrics, prediction_sha256 = measure(task, outputs, folder)
        write(folder / "trace.json", task.trace)
        # Preserve the complete input archive. Unrelated edits to another method
        # are not a change to the source or this run's verified training plan.
        require(identity()["source_sha256"] == code["source_sha256"], "source changed during run")
        checked_plan(plan)
        runtime = digest(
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
            runtime_sha256=runtime,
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
        return result
    except BaseException:
        write(folder / "failure.json", dict(error=traceback.format_exc()))
        raise
    finally:
        (ARTIFACTS / "active" / f"{os.getpid()}.json").unlink(missing_ok=True)
