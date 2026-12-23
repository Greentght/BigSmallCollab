"""Tmux-launched, resource-locked queue for calibration-only WCC Stage 1."""
from __future__ import annotations

import os
for _key in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT", "BIGSMALLCOLLAB_CPU_THREADS",
):
    os.environ[_key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import fcntl
import json
import os.path
import subprocess
import sys
import time
from pathlib import Path

from experiments.bidir import gpu_dispatch
from experiments.bidir.queue_utils import RESOURCE_LOCK, workers, pid_start
from experiments.bidir import wcc_stage1_shared_residual_protocol as protocol
from experiments.storage import require_external_output


PYTHON = "/home/lixinli/anaconda3/envs/labram/bin/python"
WORKERS_LIMIT = 4
SHARED_LIMIT = 10


def _write(path, value):
    protocol.write_json(path, value)


def _complete(spec, frozen):
    folder = protocol.group_folder(spec)
    summary_path, completion_path = folder / "group_summary.json", folder / "group_completion.json"
    if not summary_path.is_file() or not completion_path.is_file():
        return False
    completion = protocol.read_json(completion_path)
    summary = protocol.read_json(summary_path)
    accepted_hashes = protocol.accepted_frozen_hashes(frozen)
    if not (
        completion.get("frozen_sha256") in accepted_hashes
        and completion.get("group_summary_sha256") == protocol.sha256(summary_path)
        and summary.get("frozen_sha256") == completion.get("frozen_sha256")
        and summary.get("spec") == spec
        and summary.get("evaluation_scope") == "inner_validation_only"
        and summary.get("outer_test_access") is False
        and len(summary.get("teacher_probe_results", {})) == 3
        and len(summary.get("student_results", {})) == 192
    ):
        return False
    try:
        protocol.validate_group_summary(summary)
    except (TypeError, ValueError):
        return False
    return True


def _smoke_complete(spec, frozen):
    path = protocol.ARTIFACT_ROOT / "smoke" / spec["dataset"] / f"s{spec['subject']:02d}_seed{spec['seed']}" / "smoke.json"
    if not path.is_file():
        return False
    try:
        record = protocol.read_json(path)
        if (record.get("frozen_sha256") not in protocol.accepted_frozen_hashes(frozen)
                or record.get("spec") != spec
                or record.get("evaluation_scope") != "inner_validation_only"
                or len(record.get("checks", [])) != 17):
            return False
        for check in record["checks"]:
            if check.get("folded") is not True:
                continue
            if (float(check["max_abs_logit_diff"]) >= 1e-4
                    or float(check["max_abs_native_output_diff"]) >= 1e-4
                    or int(check["differing_predictions"]) != 0
                    or int(check["extra_parameters"]) != 0
                    or int(check["extra_inference_flops"]) != 0
                    or int(check["hooks"]) != 0):
                return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def _dispatch(spec, frozen, smoke):
    policy = gpu_dispatch.settings()
    RESOURCE_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with RESOURCE_LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        active = workers()
        local = sum(value["folder"].startswith(str(protocol.ARTIFACT_ROOT) + "/") for value in active.values())
        if local >= WORKERS_LIMIT or len(active) >= SHARED_LIMIT:
            return None
        snapshot = gpu_dispatch.snapshot()
        choices = gpu_dispatch.eligible_gpus(snapshot, active, policy)
        if not choices:
            return None
        gpu = int(choices[0]["gpu"])
        folder = protocol.group_folder(spec)
        folder.mkdir(parents=True, exist_ok=True)
        command = [
            PYTHON, "-u", "-B", "-m", "experiments.bidir.run_wcc_stage1_shared_residual",
            "--folder", str(folder), "--dataset", spec["dataset"],
            "--subject", str(spec["subject"]), "--seed", str(spec["seed"]), "--gpu", str(gpu),
        ]
        if smoke:
            command.append("--smoke")
        if os.getpriority(os.PRIO_PROCESS, 0) < 10:
            command = ["nice", "-n", "10", *command]
        log_path = folder / ("smoke.log" if smoke else "worker.log")
        with log_path.open("a") as log:
            process = subprocess.Popen(command, cwd=protocol.PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT)
        dispatch = {
            "spec": spec, "pid": process.pid, "gpu": gpu, "smoke": smoke,
            "selected_gpu": choices[0], "snapshot": snapshot,
            "shared_workers_before": len(active), "local_workers_before": local,
            "workers_limit": WORKERS_LIMIT, "shared_workers_limit": SHARED_LIMIT,
            "resource_lock": str(RESOURCE_LOCK), "nice": 10, "CPU_threads": 1,
            "num_workers": 0, "frozen_sha256": protocol.digest(frozen),
            "command": command, "unix": time.time(),
        }
        _write(folder / ("smoke_dispatch.json" if smoke else "dispatch.json"), dispatch)
        with (protocol.ARTIFACT_ROOT / "dispatch_events.jsonl").open("a") as stream:
            stream.write(json.dumps(dispatch, sort_keys=True) + "\n")
        print(f"[LAUNCH] {spec} smoke={smoke} gpu={gpu} util={choices[0]['utilization_percent']}% pid={process.pid}", flush=True)
        return process, log_path, gpu


def _phase(specs, frozen, workers_limit, poll, smoke=False):
    pending = list(specs)
    active, failures, retries = [], [], {}
    while pending or active:
        remaining = []
        for spec, process, logfile, gpu in active:
            code = process.poll()
            if code is None:
                remaining.append((spec, process, logfile, gpu))
                continue
            if code == 0:
                if smoke:
                    okay = _smoke_complete(spec, frozen)
                else:
                    okay = _complete(spec, frozen)
                if not okay:
                    code = 1
            if code != 0:
                tail = logfile.read_text(errors="replace")[-6000:] if logfile.is_file() else "missing worker log"
                key = protocol.digest(spec)
                if retries.get(key, 0) < 2:
                    retries[key] = retries.get(key, 0) + 1
                    pending.append(spec)
                    print(f"[RETRY] {spec} exit={code}", flush=True)
                else:
                    failures.append({"spec": spec, "exit_code": code, "log": str(logfile), "tail": tail})
            else:
                print(f"[COMPLETE] {spec} smoke={smoke}", flush=True)
        active = remaining
        if failures:
            pending = []
        if pending and len(active) < workers_limit:
            launched = _dispatch(pending[0], frozen, smoke)
            if launched:
                spec = pending.pop(0)
                active.append((spec, *launched))
        _write(protocol.ARTIFACT_ROOT / "controller.json", {
            "stage": "smoke" if smoke else "formal", "pending": len(pending),
            "active": [{"spec": spec, "pid": proc.pid, "gpu": gpu, "log": str(log)}
                       for spec, proc, log, gpu in active],
            "failures": failures, "workers_limit": workers_limit,
            "poll_seconds": poll, "updated_unix": time.time(),
            "frozen_sha256": protocol.digest(frozen),
        })
        if pending or active:
            time.sleep(poll)
    if failures:
        raise RuntimeError(f"Stage 1 queue failed: {failures}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--poll-seconds", type=float, default=10)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--skip-report", action="store_true")
    args = parser.parse_args()
    if args.workers != 4 or args.poll_seconds < 10:
        raise ValueError("Stage 1 requires --workers 4 and --poll-seconds >= 10")
    torch = __import__("torch")
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    protocol.ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    control = protocol.ARTIFACT_ROOT / "controller.lock"
    with control.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = protocol.prepare()
        if args.prepare_only:
            print(json.dumps({"groups": len(protocol.groups()), "frozen_sha256": protocol.digest(frozen)}))
            return
        representatives = [
            {"dataset": dataset, "subject": 0, "seed": 666}
            for dataset in protocol.SUBJECTS
        ]
        smoke_pending = []
        for spec in representatives:
            if not _smoke_complete(spec, frozen):
                smoke_pending.append(spec)
        _phase(smoke_pending, frozen, args.workers, args.poll_seconds, smoke=True)
        if args.smoke_only:
            return
        pending = [spec for spec in protocol.groups() if not _complete(spec, frozen)]
        _phase(pending, frozen, args.workers, args.poll_seconds, smoke=False)
        if not args.skip_report:
            subprocess.run([PYTHON, "-u", "-B", "-m", "experiments.bidir.report_wcc_stage1_shared_residual"],
                           cwd=protocol.PROJECT_ROOT, check=True)
        _write(protocol.ARTIFACT_ROOT / "controller.json", {
            "stage": "complete", "groups": len(protocol.groups()), "updated_unix": time.time(),
            "frozen_sha256": protocol.digest(frozen),
        })


if __name__ == "__main__":
    main()
