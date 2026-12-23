"""Queue dispatcher for 45-cell reproducible tuned WCC (`configs/methods/wcc_no_cam_tuned_all45.yaml`).

Enforces shared-server resource redlines:
  - 1 CPU thread (`OMP/MKL/OPENBLAS/NUMEXPR=1`, `torch.set_num_threads(1)`)
  - `DataLoader num_workers=0`
  - `nice -n 10`
  - Max 4 concurrent workers (`--workers 4`), poll interval >= 10s
  - GPU dispatch policy: prefers GPUs < 100% compute utilization with >= 10 GiB free VRAM,
    and automatically retries transient shared-server CUDA OOMs on another free GPU.
"""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BIGSMALLCOLLAB_CPU_THREADS",
):
    os.environ[_k] = "1"

import argparse
import subprocess
import sys
import time
from pathlib import Path

from experiments.bidir import wcc_tuned_all45_protocol as p
from experiments.storage import require_external_output


def available_gpus(min_free_mib: int = 10240) -> list[int]:
    """Select GPUs per project policy: prefer <100% utilization and >= min_free_mib free."""
    cmd = ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.free", "--format=csv,noheader,nounits"]
    raw = subprocess.check_output(cmd, text=True).strip().splitlines()
    below_100, at_100 = [], []
    for line in raw:
        idx_s, util_s, free_s = [x.strip() for x in line.split(",")]
        idx, util, free_mib = int(idx_s), int(util_s), int(free_s)
        if free_mib < min_free_mib:
            continue
        if util < 100:
            below_100.append((free_mib, idx))
        else:
            at_100.append((free_mib, idx))
    # Sort descending by free memory within each tier
    below_100.sort(reverse=True)
    at_100.sort(reverse=True)
    return [idx for _, idx in below_100] + [idx for _, idx in at_100]


def _build_worker_cmd(extra_args: list[str]) -> list[str]:
    base = [sys.executable, "-u", "-B", "-m", "experiments.bidir.run_wcc_tuned_all45", *extra_args]
    if os.getpriority(os.PRIO_PROCESS, 0) >= 10:
        return base
    return ["nice", "-n", "10", *base]


def run_parity_gate(frozen: dict, workers: int = 4, poll_seconds: float = 10.0) -> None:
    pending = [sp for sp in p.parity_jobs() if not p.validate_job(frozen, sp)]
    if not pending:
        print("[PARITY] All 9 zero-KD parity jobs already verified (0 differing predictions).", flush=True)
        return

    print(f"[PARITY] Running {len(pending)}/9 zero-KD parity jobs (workers={workers})...", flush=True)
    log_dir = require_external_output(p.ROOT / "logs/parity")
    log_dir.mkdir(parents=True, exist_ok=True)
    active: list[tuple[dict, int, subprocess.Popen, Path]] = []

    while pending or active:
        still = []
        for sp, gpu, proc, log_path in active:
            ret = proc.poll()
            if ret is None:
                still.append((sp, gpu, proc, log_path))
            elif ret != 0:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:] if log_path.exists() else ""
                if "out of memory" in tail.lower():
                    print(f"[OOM-RETRY] Parity {sp['pair']}/{sp['dataset']} on cuda:{gpu}, re-queuing...", flush=True)
                    pending.append(sp)
                else:
                    for _, _, po, _ in active:
                        if po.poll() is None:
                            po.terminate()
                    raise RuntimeError(f"Parity job failed {sp} (code={ret}):\n{tail}")
            else:
                if not p.validate_job(frozen, sp):
                    raise RuntimeError(f"Parity job exited 0 but failed validation: {sp}")
                print(f"[PARITY-OK] {sp['pair']} / {sp['dataset']} (0 differing predictions)", flush=True)
        active = still

        if pending and len(active) < workers:
            gpus = available_gpus()
            used = {g for _, g, _, _ in active}
            free_gpus = [g for g in gpus if g not in used] or gpus
            while pending and len(active) < workers and free_gpus:
                gpu = free_gpus.pop(0)
                sp = pending.pop(0)
                lp = log_dir / f"{sp['pair']}_{sp['dataset']}.log"
                cmd = _build_worker_cmd([
                    "--mode", "job",
                    "--pair", sp["pair"],
                    "--dataset", sp["dataset"],
                    "--subject", str(sp["subject"]),
                    "--seed", str(sp["seed"]),
                    "--parity",
                    "--gpu", str(gpu),
                ])
                lf = lp.open("w", encoding="utf-8")
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
                lf.close()
                active.append((sp, gpu, proc, lp))
        if pending or active:
            time.sleep(poll_seconds)


def group_complete(frozen: dict, grp: dict) -> bool:
    t, ds, s, z = grp["teacher"], grp["dataset"], grp["subject"], grp["seed"]
    return all(p.validate_job(frozen, p.job(f"{t}_{st}", ds, p.ARM, s, z, False)) for st in p.STUDENTS)


def run_all45_queue(workers: int = 4, poll_seconds: float = 10.0, skip_report: bool = False) -> None:
    if workers > 4:
        raise ValueError("Shared server policy caps concurrent workers at <= 4")
    if poll_seconds < 10.0:
        raise ValueError("Shared server policy requires poll_seconds >= 10")

    frozen = p.prepare()
    run_parity_gate(frozen, workers=workers, poll_seconds=poll_seconds)

    all_groups = p.all_teacher_groups()
    pending = [g for g in all_groups if not group_complete(frozen, g)]
    print(
        f"[QUEUE] Tuned WCC all45 pending teacher-groups: {len(pending)}/{len(all_groups)} "
        f"(={len(pending)*3}/{len(all_groups)*3} jobs, workers={workers}, poll={poll_seconds}s)",
        flush=True,
    )

    log_dir = require_external_output(p.ROOT / "logs/groups")
    log_dir.mkdir(parents=True, exist_ok=True)
    active: list[tuple[dict, int, subprocess.Popen, Path]] = []
    oom_retries: dict[tuple[str, str, int, int], int] = {}

    while pending or active:
        still = []
        for grp, gpu, proc, log_path in active:
            ret = proc.poll()
            if ret is None:
                still.append((grp, gpu, proc, log_path))
            elif ret != 0:
                key = (grp["teacher"], grp["dataset"], grp["subject"], grp["seed"])
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:] if log_path.exists() else ""
                if "out of memory" in tail.lower() and oom_retries.get(key, 0) < 3:
                    oom_retries[key] = oom_retries.get(key, 0) + 1
                    print(f"[OOM-RETRY #{oom_retries[key]}] {key} on cuda:{gpu}, re-queuing...", flush=True)
                    pending.append(grp)
                else:
                    for _, _, po, _ in active:
                        if po.poll() is None:
                            po.terminate()
                    raise RuntimeError(f"Group worker failed on {key} (gpu={gpu}, code={ret}):\n{tail}")
            else:
                if not group_complete(frozen, grp):
                    raise RuntimeError(f"Group exited 0 but incomplete validation: {grp}")
                print(
                    f"[COMPLETE] {grp['teacher']}_{grp['dataset']}_s{grp['subject']}_seed{grp['seed']} "
                    f"(pending_groups={len(pending)}, active={len(still)})",
                    flush=True,
                )
        active = still

        if pending and len(active) < workers:
            gpus = available_gpus()
            used = {g for _, g, _, _ in active}
            free_gpus = [g for g in gpus if g not in used]
            while pending and len(active) < workers and free_gpus:
                gpu = free_gpus.pop(0)
                grp = pending.pop(0)
                gname = f"{grp['teacher']}_{grp['dataset']}_s{grp['subject']}_seed{grp['seed']}"
                lp = log_dir / f"{gname}.log"
                cmd = _build_worker_cmd([
                    "--mode", "group",
                    "--teacher", grp["teacher"],
                    "--dataset", grp["dataset"],
                    "--subject", str(grp["subject"]),
                    "--seed", str(grp["seed"]),
                    "--gpu", str(gpu),
                ])
                lf = lp.open("w", encoding="utf-8")
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
                lf.close()
                active.append((grp, gpu, proc, lp))
                print(f"[LAUNCH] {gname} on cuda:{gpu} (pid={proc.pid})", flush=True)

        if pending or active:
            time.sleep(poll_seconds)

    if not skip_report:
        from experiments.bidir import report_wcc_tuned_all45
        report_wcc_tuned_all45.export_all()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--skip-report", action="store_true")
    args = parser.parse_args()
    run_all45_queue(workers=args.workers, poll_seconds=args.poll_seconds, skip_report=args.skip_report)


if __name__ == "__main__":
    main()
