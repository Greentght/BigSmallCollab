"""Process and lock helpers shared by active resource dispatchers."""

from __future__ import annotations

import subprocess
from pathlib import Path

import yaml

from experiments.storage import RESULTS_ROOT

from .registry import ROOT

RESOURCE_LOCK = RESULTS_ROOT / "bidir/tuning_resource_dispatch.lock"


def pid_start(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def workers():
    found = {}
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = path.read_bytes().decode().split("\0")
        except (FileNotFoundError, ProcessLookupError, PermissionError, UnicodeDecodeError):
            continue
        if "--folder" not in args or "--gpu" not in args:
            continue
        target = args[args.index("--folder") + 1]
        if not target.startswith(str(RESULTS_ROOT / "bidir") + "/"):
            continue
        pid = int(path.parent.name)
        found[pid] = {
            "folder": target,
            "gpu": int(args[args.index("--gpu") + 1]),
            "start": pid_start(pid),
        }
    return found


def shared_workers():
    """Include legacy workers that do not advertise --folder (including UBM).

    Read-only process discovery; no changes to unrelated jobs or controllers.
    """
    found = workers()
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = cmdline.read_bytes().decode().split("\0")
            if "--gpu" not in args or "-m" not in args:
                continue
            module = args[args.index("-m") + 1]
            if not module.startswith(("experiments.bidir.run_", "experiments.bidir.tune_")):
                continue
            pid = int(cmdline.parent.name)
            found.setdefault(
                pid,
                dict(
                    gpu=int(args[args.index("--gpu") + 1]),
                    start=pid_start(pid),
                    folder="legacy:" + module,
                ),
            )
        except (OSError, UnicodeDecodeError, ValueError, IndexError):
            continue
    return found


CONFIG = ROOT / "configs/protocols/gpu_dispatch.yaml"


def settings():
    policy = yaml.safe_load(CONFIG.read_text())
    if (
        policy["policy"] != "utilization_then_process_count"
        or policy["utilization_threshold_percent"] != 100
        or policy["saturated_process_limit"] != 3
        or policy["shared_workers_limit"] != 10
        or policy["cpu_threads_per_worker"] != 1
        or policy["num_workers"] != 0
    ):
        raise ValueError("Unexpected user-authorized GPU/CPU resource policy")
    return policy


def snapshot():
    info = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,utilization.gpu,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True,
        timeout=15,
    )
    records = []
    for line in info.splitlines():
        index, uuid, util, free = [x.strip() for x in line.split(",")]
        pids = {
            int(x.split(",")[1].strip())
            for x in apps.splitlines()
            if x.split(",")[0].strip() == uuid
        }
        try:
            util = float(util)
        except ValueError:
            util = None
        records.append(
            dict(gpu=int(index), utilization_percent=util, free_mb=int(free), pids=sorted(pids))
        )
    return records


def eligible_gpus(records, active, policy, preferred_gpu=None):
    """Low utilization first; only saturated cards use the three-process gate."""
    choices = []
    for item in records:
        gpu = item["gpu"]
        util = item["utilization_percent"]
        pids = set(item["pids"])
        reserved = sum(w["gpu"] == gpu and pid not in pids for pid, w in active.items())
        if (
            util is None
            or not 0 <= util <= 100
            or item["free_mb"] < policy["min_free_gpu_mb"]
            or (preferred_gpu is not None and gpu != preferred_gpu)
        ):
            continue
        # Let the last assigned worker initialize CUDA before sampling this card again.
        if reserved:
            continue
        saturated = util >= policy["utilization_threshold_percent"]
        if saturated and len(pids) >= policy["saturated_process_limit"]:
            continue
        choices.append(
            {
                **item,
                "processes": len(pids),
                "reason": "saturated_process_count_below_3"
                if saturated
                else "utilization_below_100",
            }
        )
    return sorted(
        choices, key=lambda x: (x["utilization_percent"], x["processes"], -x["free_mb"], x["gpu"])
    )
