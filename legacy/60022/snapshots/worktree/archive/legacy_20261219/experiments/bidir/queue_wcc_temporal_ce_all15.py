"""Shared-GPU queue dispatcher for WCC Temporal-CE all-15 parity and formal runs."""
from __future__ import annotations

import os
for _key in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT", "BIGSMALLCOLLAB_CPU_THREADS",
):
    os.environ[_key] = "1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import fcntl
from pathlib import Path
import subprocess
import time

from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import wcc_temporal_ce_all15_protocol as p
from experiments.bidir.gpu_dispatch import eligible_gpus, settings, snapshot
from experiments.bidir.queue_utils import RESOURCE_LOCK, pid_start, workers
from experiments.storage import require_external_output

PYTHON = "/home/lixinli/anaconda3/envs/labram/bin/python"


def shared_workers():
    """Read-only discovery of all active training workers across queues."""
    found = workers()
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = cmdline.read_bytes().decode().split("\0")
            if "--gpu" not in args or "-m" not in args:
                continue
            module = args[args.index("-m") + 1]
            if not module.startswith(("experiments.bidir.run_", "experiments.bidir.tune_", "experiments.finetune.run_")):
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


def job_name(spec):
    tag = "parity_" if spec["parity"] else ""
    return f"{tag}{spec['dataset']}_{spec['student']}_s{spec['subject']}_seed{spec['seed']}"


def worker_command(spec, gpu, out):
    cmd = [
        "nice", "-n", "10", PYTHON, "-u", "-B", "-m",
        "experiments.bidir.run_wcc_temporal_ce_all15",
        "--dataset", spec["dataset"],
        "--student", spec["student"],
        "--subject", str(spec["subject"]),
        "--seed", str(spec["seed"]),
        "--folder", str(out),
        "--gpu", str(gpu),
    ]
    if spec["parity"]:
        cmd.append("--parity")
    return cmd


def stage_specs(stage):
    if stage == "parity":
        return p.parity_jobs()
    if stage == "formal":
        return p.all_jobs()
    raise ValueError(f"Unknown stage: {stage}")


def dispatch(stage, limit=4, poll_seconds=10):
    if not 1 <= limit <= 4 or poll_seconds < 10:
        raise ValueError("Required workers 1..4 and poll >= 10 seconds")
    frozen = p.verify_frozen()
    if stage == "formal":
        if not all(p.validate_job(frozen, s) for s in p.parity_jobs()):
            raise ValueError("Formal stage requires all 3 zero-aux parity gates to pass first")

    base_policy = settings()
    shared_cap = int(base_policy.get("shared_workers_limit", 10))
    policy = dict(base_policy, shared_workers_limit=shared_cap, min_free_gpu_mb=max(8192, int(base_policy.get("min_free_gpu_mb", 8192))))

    specs = stage_specs(stage)
    pending = [s for s in specs if not p.validate_job(frozen, s)]
    completed_count = len(specs) - len(pending)
    processes = {}
    reservations = {}
    failures = []
    attempts = {}
    log_root = require_external_output(p.ROOT / "logs" / stage)
    log_root.mkdir(parents=True, exist_ok=True)
    RESOURCE_LOCK.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"[QUEUE] {stage}: completed={completed_count}/{len(specs)} pending={len(pending)} "
        f"workers={limit} shared_cap={shared_cap} poll={poll_seconds}",
        flush=True,
    )
    while pending or processes:
        for pid, (proc, spec, log) in list(processes.items()):
            code = proc.poll()
            if code is None:
                continue
            del processes[pid]
            del reservations[pid]
            if code or not p.validate_job(frozen, spec):
                tail = log.read_text(errors="replace")[-4000:] if log.exists() else ""
                key = fixed.digest(spec)
                if "out of memory" in tail.lower() and attempts.get(key, 0) < 3:
                    attempts[key] = attempts.get(key, 0) + 1
                    pending.append(spec)
                    print(f"[RETRY-OOM] {job_name(spec)} attempt={attempts[key]}", flush=True)
                else:
                    failures.append(dict(spec=spec, exit_code=code, log=str(log), tail=tail))
                    print(f"[FAIL] {job_name(spec)} exit={code} log={log}", flush=True)
            else:
                completed_count += 1
                print(f"[OK] {stage} {job_name(spec)} ({completed_count}/{len(specs)})", flush=True)

        if failures and not processes:
            fixed.write_json(log_root / "failures.json", failures)
            raise RuntimeError(str(failures))

        if pending and not failures and len(processes) < limit:
            with RESOURCE_LOCK.open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                active = {**shared_workers(), **reservations}
                records = snapshot()
                choices = eligible_gpus(records, active, policy)
                fixed.write_json(
                    log_root / "dispatch_snapshot.json",
                    dict(
                        shared_workers=len(active),
                        local_workers=len(processes),
                        workers_limit=limit,
                        shared_workers_limit=shared_cap,
                        records=records,
                        eligible=choices,
                        policy=policy,
                        updated_unix=time.time(),
                    ),
                )
                if len(active) < shared_cap and choices:
                    gpu = choices[0]["gpu"]
                    spec = pending.pop(0)
                    name = job_name(spec)
                    out = require_external_output(p.folder(spec))
                    out.mkdir(parents=True, exist_ok=True)
                    log = log_root / f"{name}.log"
                    fixed.write_json(
                        out / "dispatch.json",
                        dict(
                            stage=stage,
                            gpu=gpu,
                            snapshot=records,
                            policy=policy,
                            active_workers=len(active),
                            updated_unix=time.time(),
                        ),
                    )
                    worker_env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
                    for key in p.EXTENDED_THREAD_KEYS:
                        worker_env[key] = "1"
                    with log.open("a") as stream:
                        proc = subprocess.Popen(
                            worker_command(spec, gpu, out),
                            cwd=fixed.ROOT,
                            stdout=stream,
                            stderr=subprocess.STDOUT,
                            env=worker_env,
                        )
                    processes[proc.pid] = (proc, spec, log)
                    reservations[proc.pid] = dict(gpu=gpu, folder=str(out), start=pid_start(proc.pid))
                    print(f"[LAUNCH] {name} gpu={gpu} pid={proc.pid}", flush=True)

        fixed.write_json(
            log_root / "status.json",
            dict(
                stage=stage,
                completed=completed_count,
                pending=len(pending),
                active=list(processes),
                failures=failures,
                total=len(specs),
                updated_unix=time.time(),
            ),
        )
        if pending or processes:
            time.sleep(poll_seconds)

    passed = sum(p.validate_job(frozen, spec) for spec in specs)
    fixed.write_json(
        log_root / "verification.json",
        dict(stage=stage, passed=passed, total=len(specs), frozen_sha256=p.frozen_hash(frozen)),
    )
    print(f"[VERIFIED] {stage} {passed}/{len(specs)}", flush=True)
    if passed != len(specs):
        raise RuntimeError(f"Stage {stage} incomplete: {passed}/{len(specs)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="all", choices=("parity", "formal", "all"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    args = parser.parse_args()
    p.ROOT.mkdir(parents=True, exist_ok=True)
    with (p.ROOT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "all":
            dispatch("parity", min(args.workers, 3), args.poll_seconds)
            dispatch("formal", args.workers, args.poll_seconds)
        else:
            dispatch(args.stage, args.workers, args.poll_seconds)


if __name__ == "__main__":
    main()
