"""Dispatch from the canonical method name, with no fallback trainer."""

import importlib.metadata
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

from .config import digest, require
from .records import ARTIFACTS, REPORTS, archive_sources, identity, measure, write

HANDLERS = {
    "teacher_ft": "baselines",
    "student_ce": "baselines",
    "kd_offline": "baselines",
    "fusion_concat": "baselines",
    "fusion_gate": "baselines",
    "wcc": "wcc",
    "wcc_linear_post": "wcc",
    "csp_transfer": "csp",
}


def run_method(task):
    handler = HANDLERS[task.method]
    return import_module(f".{handler}", __package__).run(task)


def guard(plan, run_id, confirm, allow_candidate):
    require(confirm, "train requires --confirm-train")
    require(
        not plan["candidate"] or allow_candidate,
        "review candidate parameters before passing --allow-candidate",
    )
    require(re.fullmatch("[A-Za-z0-9][A-Za-z0-9._-]{0,99}", run_id), "invalid run id")
    require(os.environ.get("TMUX"), "training requires a named tmux session")
    require(
        not os.environ.get("CUDA_VISIBLE_DEVICES"),
        "use physical GPU numbering without CUDA_VISIBLE_DEVICES",
    )


def reserve(gpu):
    import fcntl

    import torch

    from experiments.bidir.gpu_dispatch import eligible_gpus, settings, snapshot
    from experiments.bidir.queue_wcc_final import RESOURCE_LOCK, shared_workers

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


def execute(plan, run_id, gpu, confirm, allow_candidate):
    guard(plan, run_id, confirm, allow_candidate)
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
        device = reserve(gpu)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = plan["protocol"]["numerics"]["cudnn_allow_tf32"]
        torch.backends.cuda.matmul.allow_tf32 = plan["protocol"]["numerics"]["matmul_allow_tf32"]
        seed = plan["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        code = identity()
        from .config import Registry

        resolved = Registry().resolve(
            plan["method"],
            plan["dataset"],
            plan["key"],
            plan["params"].get("default_arm"),
            plan.get("fusion", {}).get("mode"),
        )
        require(
            resolved["config_sha256"] == plan["config_sha256"], "configuration changed while queued"
        )
        archive_sources(code)
        write(folder / "sources.json", code)
        env = dict(
            python=sys.version,
            executable=sys.executable,
            platform=platform.platform(),
            packages={
                k: importlib.metadata.version(k)
                for k in ("torch", "numpy", "scipy", "mne", "scikit-learn", "pyyaml")
            },
            gpu=torch.cuda.get_device_name(device),
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            cpu_threads=1,
            workers=0,
            cudnn_deterministic=True,
            numerics=plan["protocol"]["numerics"],
            cudnn_benchmark=False,
        )
        write(folder / "runtime.json", dict(env, device=str(device)))
        task = load_task(plan, device)
        write(folder / "split.json", task.trace)
        outputs = run_method(task)
        metrics, prediction_sha256 = measure(task, outputs, folder)
        write(folder / "trace.json", task.trace)
        require(identity()["source_sha256"] == code["source_sha256"], "source changed during run")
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
