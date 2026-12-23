"""Resumable shared-resource dispatcher for five-arm BNCI2014001 groups."""
from __future__ import annotations
import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
             "BIGSMALLCOLLAB_CPU_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[_key] = "1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from experiments.bidir import wcc_five_arm_001 as run
from experiments.bidir.queue_wcc_final import (
    RESOURCE_LOCK, eligible_gpus, settings, shared_workers, snapshot,
)
from experiments.bidir import wcc_final_protocol as protocol


def tasks():
    return [
        dict(mode="group", teacher=teacher, subject=subject, seed=seed)
        for subject in range(1, 10)
        for seed in run.SEEDS
        for teacher in run.TEACHERS
        if (teacher, subject, seed) != ("cbramod", 1, 666)
    ]


def task_name(task):
    return f'{task["teacher"]}/s{task["subject"]}/seed{task["seed"]}'


def output_folder(task):
    return run.group_dir(task["teacher"], task["subject"], task["seed"])


def is_valid(task):
    folder = output_folder(task)
    if not (folder / "completion.json").is_file():
        return False
    expected = {name: run.fixed.sha(folder / name) for name in ("evaluation.json", "predictions.npz")}
    if protocol.read(folder / "completion.json") != expected:
        raise ValueError("Corrupt completion for " + task_name(task))
    record = protocol.read(folder / "evaluation.json")
    if (record.get("scope") != "inner_validation"
            or record.get("dataset") != run.DATASET
            or record.get("teacher") != task["teacher"]
            or record.get("subject") != task["subject"]
            or record.get("seed") != task["seed"]):
        raise ValueError("Unexpected identity for " + task_name(task))
    return True


def discover_workers():
    found = {}
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = path.read_bytes().decode().split("\0")
            if "-m" not in args or args[args.index("-m") + 1] != "experiments.bidir.wcc_five_arm_001":
                continue
            if "--mode" not in args or args[args.index("--mode") + 1] != "group":
                continue
            pid = int(path.parent.name)
            task = dict(
                mode="group",
                teacher=args[args.index("--teacher") + 1],
                subject=int(args[args.index("--subject") + 1]),
                seed=int(args[args.index("--seed") + 1]),
            )
            gpu = int(args[args.index("--gpu") + 1])
            found[pid] = dict(proc=None, task=task, gpu=gpu, log=None, discovered=True)
        except (OSError, UnicodeDecodeError, ValueError, IndexError):
            continue
    return found


def main():
    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise RuntimeError("Launch queue with nice -n 10")
    if not run.PILOT_PATH.is_file():
        raise RuntimeError("Verified pilot must finish before full queue")
    frozen = run.get_frozen()
    run.manifest(frozen, persist=True)
    policy = settings()
    all_tasks = tasks()
    logs = run.ROOT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    status_path = run.ROOT / "queue_bcd.json"
    active = discover_workers()
    retries = {}
    failures = []
    started = time.time()
    while True:
        for pid, record in list(active.items()):
            proc = record["proc"]
            if proc is not None and proc.poll() is None:
                continue
            if proc is None and Path(f"/proc/{pid}").exists():
                continue
            if record["log"] is not None:
                record["log"].close()
            task = record["task"]
            if is_valid(task):
                print("complete", task_name(task), "pid", pid, flush=True)
            else:
                n = retries.get(task_name(task), 0) + 1
                retries[task_name(task)] = n
                if n <= 2:
                    print("retry", task_name(task), "attempt", n, "pid", pid, flush=True)
                else:
                    failures.append(dict(task=task, pid=pid, attempts=n))
            del active[pid]
        done = [task for task in all_tasks if is_valid(task)]
        running_tasks = [item["task"] for item in active.values()]
        remaining = [
            task for task in all_tasks
            if task not in done and task not in running_tasks
            and retries.get(task_name(task), 0) <= 2
        ]
        status = dict(
            complete=len(done) + 1,
            pilot=dict(teacher="cbramod", subject=1, seed=666),
            total=len(all_tasks) + 1, remaining=len(remaining),
            active=[dict(pid=pid, task=item["task"], gpu=item["gpu"]) for pid, item in active.items()],
            retries=retries, failed=failures, elapsed_seconds=round(time.time() - started),
            shared_worker_limit=policy["shared_workers_limit"],
        )
        run.write_json(status_path, status)
        print(status, flush=True)
        if failures:
            raise RuntimeError("Stopping after repeated worker failures: " + repr(failures))
        if not active and not remaining:
            return
        task_keys_active = {(x["task"]["subject"], x["task"]["seed"]) for x in active.values()}
        candidate = next(
            (task for task in remaining
             if (task["subject"], task["seed"]) not in task_keys_active),
            None,
        )
        if candidate is not None:
            with RESOURCE_LOCK.open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                workers = shared_workers()
                workers.update({pid: dict(gpu=item["gpu"], folder="wcc_five_arm_001")
                                for pid, item in active.items()})
                devices = eligible_gpus(snapshot(), workers, policy)
                if len(workers) < policy["shared_workers_limit"] and devices:
                    chosen = devices[0]
                    cmd = [
                        "nice", "-n", "10", sys.executable, "-u", "-B",
                        "-m", "experiments.bidir.wcc_five_arm_001",
                        "--mode", "group", "--teacher", candidate["teacher"],
                        "--subject", str(candidate["subject"]),
                        "--seed", str(candidate["seed"]),
                        "--gpu", str(chosen["gpu"]),
                    ]
                    stamp = str(time.time_ns())
                    log_path = logs / (stamp + "_" + task_name(candidate).replace("/", "_") + ".log")
                    log = log_path.open("x")
                    proc = subprocess.Popen(cmd, cwd=run.fixed.ROOT, env=os.environ.copy(),
                                            stdout=log, stderr=subprocess.STDOUT)
                    active[proc.pid] = dict(
                        proc=proc, task=candidate, gpu=chosen["gpu"], log=log, discovered=False,
                    )
                    run.write_json(log_path.with_suffix(".json"), dict(
                        pid=proc.pid, task=candidate, selected_gpu=chosen,
                        existing_workers=len(shared_workers()), policy=policy,
                        manifest_sha256=run.fixed.sha(run.MANIFEST_PATH),
                    ))
                    time.sleep(2)
                    continue
        time.sleep(10)


if __name__ == "__main__":
    main()
