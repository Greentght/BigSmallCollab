"""Resumable shared-resource dispatcher for Self-WCC E arms."""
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
        dict(student=student, subject=subject, seed=seed)
        for subject in range(1, 10)
        for seed in run.SEEDS
        for student in run.STUDENTS
    ]


def task_name(task):
    return f'{task["student"]}/s{task["subject"]}/seed{task["seed"]}'


def output_folder(task):
    return run.self_dir(task["student"], task["subject"], task["seed"])


def valid(task):
    folder = output_folder(task)
    if not (folder / "completion.json").is_file():
        return False
    expected = {name: run.fixed.sha(folder / name) for name in ("evaluation.json", "predictions.npz")}
    if protocol.read(folder / "completion.json") != expected:
        raise ValueError("Corrupt Self-WCC completion: " + task_name(task))
    record = protocol.read(folder / "evaluation.json")
    if (record.get("scope") != "inner_validation" or record.get("arm") != "E_self"
            or record.get("student") != task["student"]
            or record.get("subject") != task["subject"]
            or record.get("seed") != task["seed"]):
        raise ValueError("Unexpected Self-WCC identity: " + task_name(task))
    if not record.get("donor_trace", {}).get("detach_verified"):
        raise ValueError("Self donor probe detach was not verified: " + task_name(task))
    if record.get("donor_trace", {}).get("target_transform") != "adaptive_avg_pool1d native probe maps to 4 WCC windows":
        raise ValueError("Unexpected Self donor target transform: " + task_name(task))
    return True


def discover():
    found = {}
    module = "experiments.bidir.run_wcc_five_arm_001_self"
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = path.read_bytes().decode().split("\0")
            if "-m" not in args or args[args.index("-m") + 1] != module:
                continue
            pid = int(path.parent.name)
            task = dict(
                student=args[args.index("--student") + 1],
                subject=int(args[args.index("--subject") + 1]),
                seed=int(args[args.index("--seed") + 1]),
            )
            found[pid] = dict(proc=None, task=task, gpu=int(args[args.index("--gpu") + 1]), log=None)
        except (OSError, UnicodeDecodeError, ValueError, IndexError):
            continue
    return found


def main():
    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise RuntimeError("Launch queue with nice -n 10")
    status_bcd = protocol.read(run.ROOT / "queue_bcd.json")
    if status_bcd.get("complete") != status_bcd.get("total") or status_bcd.get("failed"):
        raise RuntimeError("All B/C/D groups must be complete before full Self-WCC dispatch")
    if not run.PILOT_PATH.is_file():
        raise RuntimeError("The calibration-only WCC pilot must exist")
    frozen = run.get_frozen()
    run.manifest(frozen, persist=True)
    policy = settings()
    todo = tasks()
    logs = run.ROOT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    active = discover()
    retries = {}
    failures = []
    started = time.time()
    status_path = run.ROOT / "queue_self.json"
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
            if valid(task):
                print("complete", task_name(task), "pid", pid, flush=True)
            else:
                n = retries.get(task_name(task), 0) + 1
                retries[task_name(task)] = n
                if n <= 2:
                    print("retry", task_name(task), "attempt", n, "pid", pid, flush=True)
                else:
                    failures.append(dict(task=task, pid=pid, attempts=n))
            del active[pid]
        done = [task for task in todo if valid(task)]
        running = [record["task"] for record in active.values()]
        remaining = [
            task for task in todo
            if task not in done and task not in running and retries.get(task_name(task), 0) <= 2
        ]
        status = dict(
            complete=len(done), total=len(todo), remaining=len(remaining),
            active=[dict(pid=pid, task=record["task"], gpu=record["gpu"])
                    for pid, record in active.items()],
            retries=retries, failed=failures, elapsed_seconds=round(time.time() - started),
            shared_worker_limit=policy["shared_workers_limit"],
        )
        run.write_json(status_path, status)
        print(status, flush=True)
        if failures:
            raise RuntimeError("Stopping after repeated Self-WCC worker failures: " + repr(failures))
        if not active and not remaining:
            return
        task = next((x for x in remaining), None)
        if task is not None:
            with RESOURCE_LOCK.open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                workers = shared_workers()
                workers.update({
                    pid: dict(gpu=record["gpu"], folder="wcc_five_arm_001_self")
                    for pid, record in active.items()
                })
                devices = eligible_gpus(snapshot(), workers, policy)
                if len(workers) < policy["shared_workers_limit"] and devices:
                    selected = devices[0]
                    cmd = [
                        "nice", "-n", "10", sys.executable, "-u", "-B",
                        "-m", "experiments.bidir.run_wcc_five_arm_001_self",
                        "--student", task["student"], "--subject", str(task["subject"]),
                        "--seed", str(task["seed"]), "--gpu", str(selected["gpu"]),
                    ]
                    stamp = str(time.time_ns())
                    log_path = logs / (stamp + "_self_" + task_name(task).replace("/", "_") + ".log")
                    log = log_path.open("x")
                    proc = subprocess.Popen(cmd, cwd=run.fixed.ROOT, env=os.environ.copy(),
                                            stdout=log, stderr=subprocess.STDOUT)
                    active[proc.pid] = dict(proc=proc, task=task, gpu=selected["gpu"], log=log)
                    run.write_json(log_path.with_suffix(".json"), dict(
                        pid=proc.pid, task=task, selected_gpu=selected,
                        policy=policy, manifest_sha256=run.fixed.sha(run.MANIFEST_PATH),
                    ))
                    time.sleep(2)
                    continue
        time.sleep(10)


if __name__ == "__main__":
    main()
