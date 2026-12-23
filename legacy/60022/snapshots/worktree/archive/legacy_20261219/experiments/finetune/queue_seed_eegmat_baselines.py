"""Utilization-first GPU queue dispatcher for SEED & EEGMAT baseline reproduction."""
from __future__ import annotations

from experiments.finetune import seed_eegmat_baselines_protocol as p  # thread limits first

import argparse
import fcntl
import json
import os
import subprocess
import time

from experiments.bidir.gpu_dispatch import eligible_gpus, settings, snapshot
from experiments.bidir.queue_utils import RESOURCE_LOCK, workers

PYTHON = "/home/lixinli/anaconda3/envs/labram/bin/python"


def dispatch(spec: dict, smoke: bool, frozen: dict):
    out = p.group_folder(spec)
    RESOURCE_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with RESOURCE_LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        active = workers()
        policy = settings()
        if len(active) >= 10:
            return None
        devices = snapshot()
        choices = eligible_gpus(devices, active, policy)
        if not choices:
            return None
        gpu = choices[0]["gpu"]
        out.mkdir(parents=True, exist_ok=True)
        cmd = [
            PYTHON, "-u", "-B", "-m", "experiments.finetune.run_seed_eegmat_baselines",
            "--folder", str(out),
            "--dataset", spec["dataset"],
            "--subject", str(spec["subject"]),
            "--seed", str(spec["seed"]),
            "--gpu", str(gpu),
        ]
        if smoke:
            cmd.append("--smoke")
        if os.getpriority(os.PRIO_PROCESS, 0) < 10:
            cmd = ["nice", "-n", "10", *cmd]
        log = out / ("smoke.log" if smoke else "worker.log")
        with log.open("a") as stream:
            proc = subprocess.Popen(cmd, cwd=p.PROJECT_ROOT, stdout=stream, stderr=subprocess.STDOUT)
        record = {
            "spec": spec,
            "pid": proc.pid,
            "gpu": gpu,
            "smoke": smoke,
            "shared_workers_before": len(active),
            "selected_gpu": choices[0],
            "unix": time.time(),
            "frozen_sha256": p.digest(frozen),
            "command": cmd,
        }
        p.write_json(out / ("smoke_dispatch.json" if smoke else "dispatch.json"), record)
        with (p.ROOT / "dispatch_events.jsonl").open("a") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
        print(f"[LAUNCH] {spec} smoke={smoke} gpu={gpu} pid={proc.pid}", flush=True)
        return proc, log


def run_phase(specs: list[dict], frozen: dict, limit: int, poll: float, smoke: bool = False) -> None:
    pending = list(specs)
    active = []
    failures = []
    retries: dict[str, int] = {}

    while pending or active:
        remaining = []
        for spec, proc, log in active:
            ret = proc.poll()
            if ret is None:
                remaining.append((spec, proc, log))
                continue
            key = p.digest(spec)
            if ret:
                tail = log.read_text(errors="replace")[-4000:]
                if "out of memory" in tail.lower() and retries.get(key, 0) < 3:
                    retries[key] = retries.get(key, 0) + 1
                    pending.append(spec)
                else:
                    failures.append({"spec": spec, "code": ret, "log": str(log), "tail": tail})
            else:
                try:
                    if not smoke and not p.group_complete(spec, frozen):
                        raise ValueError("Worker exited 0 without complete validated results")
                    if smoke and p.read_json(p.group_folder(spec) / "smoke.json")["frozen_sha256"] != p.digest(frozen):
                        raise ValueError("Smoke identity mismatch")
                    print(f"[COMPLETE] {spec} smoke={smoke}", flush=True)
                except Exception as exc:
                    failures.append({"spec": spec, "error": str(exc)})
        active = remaining
        if failures:
            pending = []
        if pending and len(active) < limit:
            spec = pending[0]
            launched = dispatch(spec, smoke, frozen)
            if launched is not None:
                pending.pop(0)
                active.append((spec, *launched))
        p.write_json(
            p.ROOT / "controller.json",
            {
                "pid": os.getpid(),
                "stage": "smoke" if smoke else "formal",
                "pending": len(pending),
                "active": [{"spec": s, "pid": pr.pid, "log": str(lp)} for s, pr, lp in active],
                "failures": failures,
                "workers_limit": limit,
                "poll_seconds": poll,
                "updated_unix": time.time(),
            },
        )
        if pending or active:
            time.sleep(poll)

    if failures:
        raise RuntimeError(f"Queue failed: {failures}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 4 or args.poll_seconds < 10.0:
        raise ValueError("Require workers=1..4 and poll-seconds >= 10")

    p.torch.set_num_threads(1)
    if p.torch.get_num_interop_threads() != 1:
        p.torch.set_num_interop_threads(1)
    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        os.nice(10 - os.getpriority(os.PRIO_PROCESS, 0))

    p.ROOT.mkdir(parents=True, exist_ok=True)
    with (p.ROOT / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = p.prepare()
        if not (p.ROOT / "csp_lda_parity.json").exists():
            from experiments.finetune.run_seed_eegmat_baselines import run_csp_lda_parity
            run_csp_lda_parity(frozen)
        if args.prepare_only:
            return

        reps = [
            {"dataset": "EEGMAT", "subject": 0, "seed": 666},
            {"dataset": "SEED", "subject": 1, "seed": 666},
        ]
        smoke_todo = [s for s in reps if not (p.group_folder(s) / "smoke.json").exists()]
        run_phase(smoke_todo, frozen, min(args.workers, 2), args.poll_seconds, smoke=True)
        if args.smoke_only:
            return

        # Run EEGMAT (fast, 108 groups) + SEED (45 groups) interleaved so both make quick progress
        all_specs = p.groups(("EEGMAT", "SEED"))
        todo = [s for s in all_specs if not p.group_complete(s, frozen)]
        print(f"[QUEUE] Remaining groups: {len(todo)} / {len(all_specs)}", flush=True)
        run_phase(todo, frozen, args.workers, args.poll_seconds, smoke=False)

        from experiments.finetune.report_seed_eegmat_baselines import export_report
        export_report(frozen, require_complete=True)
        p.write_json(
            p.ROOT / "controller.json",
            {
                "pid": os.getpid(),
                "stage": "complete",
                "groups": len(all_specs),
                "trainings": len(all_specs) * len(p.MODELS),
                "updated_unix": time.time(),
            },
        )
        print("[ALL COMPLETE] SEED + EEGMAT baseline reproduction finished and reported.", flush=True)


if __name__ == "__main__":
    main()
