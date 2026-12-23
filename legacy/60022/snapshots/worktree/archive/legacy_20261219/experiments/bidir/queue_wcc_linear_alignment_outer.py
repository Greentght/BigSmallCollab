"""Dispatch the frozen outer-test WCC Linear controls under the shared GPU policy."""
import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[_key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from experiments.bidir import wcc_linear_alignment_outer as outer
from experiments.bidir import report_wcc_linear_alignment_outer as report
from experiments.bidir.gpu_dispatch import eligible_gpus, settings, snapshot
from experiments.bidir.queue_utils import RESOURCE_LOCK, pid_start
from experiments.bidir.queue_wcc_final import shared_workers


def dispatch(limit=4, poll_seconds=10):
    if not 1 <= limit <= 4 or poll_seconds < 10:
        raise ValueError("Required workers 1..4 and poll >=10 seconds")
    ctx = outer.context()
    manifest = outer.inner.read(outer.ROOT / "manifest.json")
    if manifest != ctx[-1]:
        raise ValueError("Outer manifest changed")
    identity = outer.inner.f.digest(manifest)
    tasks = outer.jobs()
    pending = [index for index, job in enumerate(tasks) if not outer.valid(job, identity)]
    log_root = outer.ROOT / "logs"
    log_root.mkdir(parents=True, exist_ok=True)
    active = {}
    reservations = {}
    failures = []
    attempts = {}
    reported = set()
    policy = dict(settings(), shared_workers_limit=4, min_free_gpu_mb=8192)
    resource_lock = RESOURCE_LOCK
    resource_lock.parent.mkdir(parents=True, exist_ok=True)
    print(f"[QUEUE] outer-test pending={len(pending)}/{len(tasks)} workers={limit} poll={poll_seconds}", flush=True)

    with (outer.ROOT / "dispatch.lock").open("a") as queue_lock:
        fcntl.flock(queue_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while pending or active:
            for pid, (proc, batch, log) in list(active.items()):
                code = proc.poll()
                if code is None:
                    continue
                del active[pid]
                reservations.pop(pid, None)
                left = [index for index in batch if not outer.valid(tasks[index], identity)]
                if code or left:
                    tail = log.read_text(errors="replace")[-4000:]
                    key = tuple(batch)
                    if "out of memory" in tail.lower() and attempts.get(key, 0) < 2 and left:
                        attempts[key] = attempts.get(key, 0) + 1
                        pending.extend(left)
                    else:
                        failures.append(dict(batch=batch, exit_code=code, remaining=left,
                                             log=str(log), tail=tail))
                else:
                    print("[OK]", [tasks[index] for index in batch], flush=True)

            if failures and not active:
                outer.inner.f.write_json(log_root / "failures.json", failures)
                raise RuntimeError("Worker failure; see " + str(log_root / "failures.json"))

            complete = [job for job in tasks if outer.valid(job, identity)]
            for dataset in outer.DATASETS:
                if dataset in reported:
                    continue
                dataset_jobs = [job for job in tasks if job[0] == dataset]
                if all(outer.valid(job, identity) for job in dataset_jobs):
                    report.main(dataset)
                    reported.add(dataset)
                    print(f"[DATASET COMPLETE] {dataset} {len(dataset_jobs)}/{len(dataset_jobs)}", flush=True)

            if pending and not failures and len(active) < limit:
                with resource_lock.open("a") as resource_guard:
                    fcntl.flock(resource_guard, fcntl.LOCK_EX)
                    current = {**shared_workers(), **reservations}
                    records = snapshot()
                    choices = eligible_gpus(records, current, policy)
                    outer.inner.f.write_json(log_root / "dispatch_snapshot.json", dict(
                        shared_workers=len(current), worker_limit=4, records=records,
                        eligible=choices, policy=policy, updated_unix=time.time()))
                    if len(current) < 4 and choices:
                        gpu = choices[0]["gpu"]
                        batch = pending[:3]
                        del pending[:len(batch)]
                        name = "outer_batch_%04d_%d" % (batch[0], time.time_ns())
                        log = log_root / (name + ".log")
                        cmd = [
                            "nice", "-n", "10",
                            "/home/lixinli/anaconda3/envs/labram/bin/python",
                            "-B", "-u", "-m", "experiments.bidir.wcc_linear_alignment_outer",
                            "--folder", str(outer.ROOT), "--gpu", str(gpu),
                            "--worker", *map(str, batch),
                        ]
                        with log.open("x") as stream:
                            proc = subprocess.Popen(
                                cmd, cwd=outer.PROJECT, stdout=stream, stderr=subprocess.STDOUT,
                                env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
                        active[proc.pid] = (proc, batch, log)
                        reservations[proc.pid] = dict(
                            gpu=gpu, folder=str(outer.ROOT), start=pid_start(proc.pid))
                        outer.inner.f.write_json(log.with_suffix(".json"), dict(
                            batch=batch, jobs=[list(tasks[index]) for index in batch], gpu=gpu,
                            policy=policy, snapshot=records, active_workers=len(current),
                            identity=identity, pid=proc.pid))
                        print("[LAUNCH]", name, "gpu", gpu,
                              [tasks[index] for index in batch], flush=True)
                        time.sleep(2)

            status = dict(
                complete=len(complete), expected=len(tasks), pending=len(pending),
                active=[dict(pid=pid, batch=batch, log=str(log))
                        for pid, (_, batch, log) in active.items()],
                failures=failures, updated_unix=time.time())
            outer.inner.f.write_json(log_root / "queue.json", status)
            if pending or active:
                time.sleep(poll_seconds)

    report.main()
    outer.inner.f.write_json(log_root / "verification.json", dict(
        complete=sum(outer.valid(job, identity) for job in tasks),
        expected=len(tasks), identity=identity, finished_unix=time.time()))
    print("[VERIFIED] outer-test", len(tasks), "/", len(tasks), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--poll-seconds", type=float, default=10)
    args = parser.parse_args()
    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise RuntimeError("Launch queue with nice -n 10")
    outer.ROOT.mkdir(parents=True, exist_ok=True)
    dispatch(args.workers, args.poll_seconds)


if __name__ == "__main__":
    main()
