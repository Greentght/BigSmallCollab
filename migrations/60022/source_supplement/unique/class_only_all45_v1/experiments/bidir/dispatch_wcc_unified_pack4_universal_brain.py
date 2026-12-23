"""4-worker shared-GPU dispatcher for Universal Brain WCC Unified-Pack4 v4 & baseline benchmark."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

from experiments.bidir import wcc_unified_pack4_universal_brain_protocol as p

UBM_PYTHON = "/home/lixinli/anaconda3/envs/universal_brain/bin/python"
LABRAM_PYTHON = "/home/lixinli/anaconda3/envs/labram/bin/python"

POLICY = dict(
    forbidden_gpus=[0],
    min_free_mib=6000,
    max_util_if_procs_ge_3=99,
    max_procs_if_util_100=2,
    max_workers=4,
    stagger_seconds=10,
)


def query_gpus() -> list[dict]:
    gpu_out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,utilization.gpu,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    app_out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        text=True,
    )
    proc_map: dict[str, set[int]] = {}
    for line in app_out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 2 and parts[1].isdigit():
            proc_map.setdefault(parts[0], set()).add(int(parts[1]))
    devices = []
    for line in gpu_out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) != 4:
            continue
        idx, uuid, util, free = int(parts[0]), parts[1], int(parts[2]), int(parts[3])
        pids = sorted(proc_map.get(uuid, set()))
        devices.append(
            dict(
                gpu=idx,
                uuid=uuid,
                utilization_pct=util,
                free_mib=free,
                compute_pids=pids,
                total_processes=len(pids),
            )
        )
    return devices


def eligible_devices(devices: list[dict], own_gpus: set[int]) -> list[dict]:
    candidates = []
    for d in devices:
        if d["gpu"] == 0:
            continue
        if d["free_mib"] < POLICY["min_free_mib"]:
            continue
        if not (d["utilization_pct"] < 100 or d["total_processes"] < 3):
            continue
        candidates.append(d)
    candidates.sort(key=lambda d: (d["total_processes"], d["utilization_pct"], -d["free_mib"], d["gpu"]))
    unused = [d for d in candidates if d["gpu"] not in own_gpus]
    if unused:
        return unused
    # Allow sharing one of our own GPUs only when >=12 GiB free and <2 processes.
    return [d for d in candidates if d["total_processes"] < 2 and d["free_mib"] >= 12288]


def run_parallel_stage(stage: str, workers: int = 4) -> None:
    log_root = p.ROOT / "dispatch_logs" / stage
    log_root.mkdir(parents=True, exist_ok=True)
    stamp = str(time.time_ns())

    python_bin = UBM_PYTHON if stage == "teacher" else LABRAM_PYTHON
    module = (
        "experiments.bidir.run_ubm_teacher_targets"
        if stage == "teacher"
        else "experiments.bidir.run_wcc_unified_pack4_universal_brain"
    )

    pending = list(range(workers))
    active: dict[int, tuple[subprocess.Popen, int, object]] = {}
    dispatch_log: list[dict] = []
    outcomes: list[dict] = []
    last_launch = -1e9
    last_status = 0.0

    env = os.environ.copy()
    for k in p.THREAD_KEYS:
        env[k] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    while pending or active:
        for idx in list(active):
            proc, gpu, stream = active[idx]
            rc = proc.poll()
            if rc is not None:
                stream.close()
                del active[idx]
                outcomes.append(dict(worker=idx, gpu=gpu, pid=proc.pid, exit_code=rc, finished_unix=time.time()))
                p.write_json(log_root / f"outcomes_{stamp}.json", outcomes)
                print(json.dumps(dict(stage=stage, worker=idx, gpu=gpu, exit_code=rc)), flush=True)

        if pending and (time.monotonic() - last_launch) >= POLICY["stagger_seconds"]:
            devices = query_gpus()
            own_gpus = {gpu for _, gpu, _ in active.values()}
            ranked = eligible_devices(devices, own_gpus)
            if ranked:
                gpu = ranked[0]["gpu"]
                idx = pending.pop(0)
                log_path = log_root / f"worker{idx}_{stamp}.log"
                stream = log_path.open("a")
                cmd = [
                    "nice", "-n", "10", python_bin, "-B", "-m", module,
                    "--mode", "worker",
                    "--worker-index", str(idx),
                    "--worker-count", str(workers),
                    "--gpu", str(gpu),
                ]
                proc = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, cwd=p.PROJECT_ROOT, env=env)
                active[idx] = (proc, gpu, stream)
                last_launch = time.monotonic()
                dispatch_log.append(
                    dict(worker=idx, gpu=gpu, pid=proc.pid, time=time.time(), log=str(log_path), snapshot=devices)
                )
                p.write_json(log_root / f"dispatch_{stamp}.json", dispatch_log)
                print(json.dumps(dict(stage=stage, launched=idx, gpu=gpu, pid=proc.pid, log=str(log_path))), flush=True)

        if time.monotonic() - last_status >= 60.0:
            print(
                json.dumps(dict(stage=stage, pending=pending, active={i: g for i, (_, g, _) in active.items()})),
                flush=True,
            )
            last_status = time.monotonic()

        if pending or active:
            time.sleep(5.0)

    if len(outcomes) != workers or any(o["exit_code"] != 0 for o in outcomes):
        raise RuntimeError(f"Stage {stage} failed: {outcomes}")


def run_smoke() -> None:
    devices = query_gpus()
    ranked = eligible_devices(devices, set())
    if not ranked:
        raise RuntimeError("No eligible non-0 GPU available for smoke test")
    gpu = ranked[0]["gpu"]
    env = os.environ.copy()
    for k in p.THREAD_KEYS:
        env[k] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    print(f"=== Smoke Stage 1 (universal_brain env) on GPU {gpu}: BNCI2014004 s0 seed666 ===", flush=True)
    subprocess.run(
        [
            "nice", "-n", "10", UBM_PYTHON, "-B", "-m", "experiments.bidir.run_ubm_teacher_targets",
            "--mode", "single", "--dataset", "BNCI2014004", "--subject", "0", "--seed", "666", "--gpu", str(gpu),
        ],
        check=True,
        cwd=p.PROJECT_ROOT,
        env=env,
    )
    print(f"=== Smoke Stage 2 (labram env) on GPU {gpu}: BNCI2014004 s0 seed666 (3 students x 4 arms + parity) ===", flush=True)
    subprocess.run(
        [
            "nice", "-n", "10", LABRAM_PYTHON, "-B", "-m", "experiments.bidir.run_wcc_unified_pack4_universal_brain",
            "--mode", "single", "--dataset", "BNCI2014004", "--subject", "0", "--seed", "666", "--gpu", str(gpu),
        ],
        check=True,
        cwd=p.PROJECT_ROOT,
        env=env,
    )
    print("=== SMOKE PASSED ===", flush=True)


def run_report() -> None:
    env = os.environ.copy()
    for k in p.THREAD_KEYS:
        env[k] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(
        ["nice", "-n", "10", LABRAM_PYTHON, "-B", "-m", "experiments.bidir.report_wcc_unified_pack4_universal_brain"],
        check=True,
        cwd=p.PROJECT_ROOT,
        env=env,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "teacher", "student", "report", "all"), required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    p.ROOT.mkdir(parents=True, exist_ok=True)
    with (p.ROOT / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        p.freeze()
        if args.stage == "smoke":
            run_smoke()
            return
        if args.stage in ("teacher", "all"):
            run_parallel_stage("teacher", workers=min(args.workers, POLICY["max_workers"]))
        if args.stage in ("student", "all"):
            run_parallel_stage("student", workers=min(args.workers, POLICY["max_workers"]))
        if args.stage in ("report", "all"):
            run_report()


if __name__ == "__main__":
    main()
