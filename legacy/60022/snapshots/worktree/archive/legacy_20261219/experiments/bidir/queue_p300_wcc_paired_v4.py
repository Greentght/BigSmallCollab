"""Shared-reservation, utilization-first dispatcher (2--4 single-thread workers)."""
from __future__ import annotations
from experiments.bidir import p300_wcc_onewin_protocol_v3 as p
from experiments.bidir.p300_wcc_paired_audit_v4 import group_complete, amendment

import argparse
import fcntl
import os
import subprocess
import sys
import time

from experiments.bidir.gpu_dispatch import eligible_gpus, settings, snapshot
from experiments.bidir.queue_utils import RESOURCE_LOCK, workers

COOLDOWN = {}
from experiments.bidir.gpu_dispatch import eligible_gpus as base_eligible

def eligible_gpus(records, active, policy):
    return [x for x in base_eligible(records, active, policy)
            if x["free_mb"] >= 14336 and COOLDOWN.get(x["gpu"], 0) <= time.time()]

PYTHON = "/home/lixinli/anaconda3/envs/labram/bin/python"


def dispatch(spec, smoke, frozen):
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
        command = [PYTHON, "-u", "-B", "-m", "experiments.bidir.run_p300_wcc_paired_v4",
                   "--folder", str(out), "--dataset", spec["dataset"], "--subject", str(spec["subject"]),
                   "--seed", str(spec["seed"]), "--gpu", str(gpu)]
        if smoke:
            command.append("--smoke")
        if os.getpriority(os.PRIO_PROCESS, 0) < 10:
            command = ["nice", "-n", "10", *command]
        log = out / ("smoke.log" if smoke else "worker.log")
        with log.open("a") as stream:
            proc = subprocess.Popen(command, cwd=p.PROJECT_ROOT, stdout=stream, stderr=subprocess.STDOUT)
        record = dict(spec=spec, pid=proc.pid, gpu=gpu, smoke=smoke, shared_workers_before=len(active),
                      selected_gpu=choices[0], snapshot=devices, policy=policy, unix=time.time(),
                      frozen_sha256=p.digest(frozen), command=command)
        p.write(out / ("smoke_dispatch.json" if smoke else "dispatch.json"), record)
        with (p.ROOT / "dispatch_events.jsonl").open("a") as stream:
            stream.write(__import__("json").dumps(record, sort_keys=True)+"\n")
        print(f"[LAUNCH] {spec} smoke={smoke} gpu={gpu} pid={proc.pid}", flush=True)
        return proc, log


def run_phase(specs, frozen, limit, poll, smoke=False):
    pending, active, failures, retries = list(specs), [], [], {}
    while pending or active:
        remaining = []
        for spec, proc, log in active:
            ret = proc.poll()
            if ret is None:
                remaining.append((spec, proc, log))
                continue
            key = p.digest(spec)
            if ret:
                tail = log.read_text(errors="replace")[-5000:]
                if "out of memory" in tail.lower() and retries.get(key, 0) < 8:
                    gpu = p.read(p.group_folder(spec)/"dispatch.json")["gpu"]
                    COOLDOWN[gpu] = time.time() + 120
                    retries[key] = retries.get(key, 0) + 1
                    pending.append(spec)
                else:
                    failures.append(dict(spec=spec, code=ret, log=str(log), tail=tail))
            else:
                try:
                    if not smoke and not group_complete(p, spec, frozen):
                        raise ValueError("Exited successfully without complete verified results")
                    if smoke and p.read(p.group_folder(spec)/"smoke.json")["frozen_sha256"] != p.digest(frozen):
                        raise ValueError("Smoke identity mismatch")
                    print(f"[COMPLETE] {spec} smoke={smoke}", flush=True)
                except Exception as exc:
                    failures.append(dict(spec=spec, error=str(exc)))
        active = remaining
        # On nontransient failure, let already running jobs finish and retain all evidence.
        if failures:
            pending = []
        if pending and len(active) < limit:
            spec = pending[0]
            result = dispatch(spec, smoke, frozen)
            if result:
                pending.pop(0)
                active.append((spec, *result))
        p.write(p.ROOT / "controller_audit_v4.json", dict(pid=os.getpid(), stage="smoke" if smoke else "formal",
                pending=len(pending), active=[dict(spec=s, pid=pr.pid, log=str(lp)) for s, pr, lp in active],
                failures=failures, workers_limit=limit, poll_seconds=poll, updated_unix=time.time()))
        if pending or active:
            time.sleep(poll)
    if failures:
        raise RuntimeError(f"Queue failed; existing workers were allowed to finish: {failures}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--poll-seconds", type=float, default=10.)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    if not 2 <= args.workers <= 4 or args.poll_seconds < 10:
        raise ValueError("Require workers=2..4 and poll >=10 seconds")
    p.torch.set_num_threads(1)
    if p.torch.get_num_interop_threads() != 1:
        p.torch.set_num_interop_threads(1)
    p.ROOT.mkdir(parents=True, exist_ok=True)
    with (p.ROOT / "controller_audit_v4.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = p.prepare()
        amendment(p, frozen, create=True)
        if args.prepare_only:
            return
        representatives = [dict(dataset=d, subject=1, seed=666) for d in p.DATASETS]
        smoke = [s for s in representatives if not (p.group_folder(s)/"smoke.json").exists()]
        run_phase(smoke, frozen, args.workers, args.poll_seconds, smoke=True)
        if args.smoke_only:
            return
        if args.preflight_only:
            run_phase([dict(dataset="BNCI2014008", subject=1, seed=666)], frozen, args.workers, args.poll_seconds)
            return
        remaining = [s for s in p.groups() if not group_complete(p, s, frozen)]
        run_phase(remaining, frozen, args.workers, args.poll_seconds)
        if not all(group_complete(p, s, frozen) for s in p.groups()):
            raise ValueError("Incomplete paired results")
        p.write(p.ROOT/"controller_audit_v4.json", dict(pid=os.getpid(), stage="complete", groups=54,
                                               trainings=540, updated_unix=time.time()))


if __name__ == "__main__":
    main()
