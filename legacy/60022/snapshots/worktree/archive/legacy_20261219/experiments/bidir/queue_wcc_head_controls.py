"""Dispatch calibration groups using the project's common GPU lock and limits."""
import fcntl
import os
import subprocess
import sys
import time

from experiments.bidir.wcc_head_controls import ROOT, read, f, jobs, valid, directory
from experiments.bidir.queue_wcc_final import (
    RESOURCE_LOCK,
    shared_workers,
    settings,
    snapshot,
    eligible_gpus,
)


def main():
    policy = settings()
    identity = f.digest(read(ROOT / "manifest.json"))
    # Longer calibration sets first. Workers acquire non-blocking per-group locks.
    tasks = jobs()
    priority = (
        "BNCI2014008",
        "Nakanishi2015",
        "BNCI2014001-4",
        "BNCI2015001",
        "BNCI2014009",
        "BNCI2014004",
        "BNCI2014001",
        "AlexMI",
    )
    order = sorted(range(len(tasks)), key=lambda i: (priority.index(tasks[i][0]), i))
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    active = {}
    failures = []
    started = time.time()
    while True:
        for pid, proc in list(active.items()):
            if proc.poll() is not None:
                if proc.returncode:
                    failures.append(pid)
                del active[pid]
        remaining = [
            i
            for i in order
            if not (directory(tasks[i]) / "completion.json").exists() or not valid(tasks[i], identity)
        ]
        status = dict(
            remaining=len(remaining),
            complete=len(order) - len(remaining),
            active=list(active),
            failed=failures,
            elapsed=round(time.time() - started),
        )
        f.write_json(ROOT / "queue.json", status)
        print(status, flush=True)
        if not active and (not remaining or failures):
            if remaining:
                raise RuntimeError(f"Incomplete jobs after worker failure {failures}")
            return
        if len(remaining) > len(active) and not failures:
            with RESOURCE_LOCK.open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                workers = shared_workers()
                stats = snapshot()
                choices = eligible_gpus(stats, workers, policy)
                if len(set(workers) | set(active)) < policy["shared_workers_limit"] and choices:
                    gpu = choices[0]["gpu"]
                    cmd = [
                        sys.executable,
                        "-B",
                        "-u",
                        "-m",
                        "experiments.bidir.wcc_head_controls",
                        "--folder",
                        str(ROOT),
                        "--gpu",
                        str(gpu),
                        "--jobs",
                        *map(str, remaining),
                    ]
                    stamp = str(time.time_ns())
                    with (logs / (stamp + ".log")).open("x") as log:
                        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                    active[proc.pid] = proc
                    f.write_json(
                        logs / (stamp + ".json"),
                        dict(
                            policy=policy,
                            pid=proc.pid,
                            stats=stats,
                            workers=len(workers),
                            selected=choices[0],
                            manifest=identity,
                        ),
                    )
                    time.sleep(2)
                    continue
        time.sleep(8)


if __name__ == "__main__":
    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise RuntimeError("Launch with nice -n 10")
    with (ROOT / "dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
