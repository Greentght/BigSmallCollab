"""Shared GPU dispatcher with a mandatory completed pilot and resumable groups."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
          "BIGSMALLCOLLAB_CPU_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[k] = "1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
from experiments.bidir import run_wcc_global_controls_001 as run
from experiments.bidir.queue_wcc_final import RESOURCE_LOCK, eligible_gpus, settings, shared_workers, snapshot

PILOT = ("cbramod", 1, 666)

def tasks():
    return [(t, s, z) for s in range(1, 10) for z in run.old.SEEDS for t in run.old.TEACHERS]

def name(t):
    return f"{t[0]}/s{t[1]}/seed{t[2]}"

def valid(t):
    path = run.folder(*t)
    if not run.completed(path, ("evaluation.json", "predictions.npz")):
        return False
    r = run.protocol.read(path / "evaluation.json")
    run.check(r["scope"] == "inner_validation" and (r["teacher"], r["subject"], r["seed"]) == t
              and r["manifest_sha256"] == run.fixed.sha(run.MANIFEST), "Invalid completed group " + name(t))
    for student in run.old.STUDENTS:
        arms = r["students"][student]
        run.check(set(arms) == set(run.ARMS), "Incomplete arms " + name(t))
        run.check(arms["G_global_fc"]["trace"]["head_init"] == arms["H_direct_fc"]["trace"]["head_init"],
                  "FC identity differs " + name(t))
        for a in run.ARMS:
            run.check(arms[a]["trace"]["max_abs_fold_error"] < 1e-4, "Fold failure " + name(t))
    return True

def discover():
    found = {}
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            a = p.read_bytes().decode().split("\0")
            if "-m" not in a or a[a.index("-m")+1] != "experiments.bidir.run_wcc_global_controls_001":
                continue
            task = (a[a.index("--teacher")+1], int(a[a.index("--subject")+1]), int(a[a.index("--seed")+1]))
            found[int(p.parent.name)] = dict(proc=None, task=task, gpu=int(a[a.index("--gpu")+1]), log=None)
        except (OSError, UnicodeDecodeError, ValueError, IndexError):
            continue
    return found

def main():
    run.check(os.getpriority(os.PRIO_PROCESS, 0) >= 10, "Queue must run nice>=10")
    run.ROOT.mkdir(parents=True, exist_ok=True)
    with (run.ROOT / "queue.lock").open("a") as controller:
        fcntl.flock(controller, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = run.load_frozen(verify_weights=True)
        run.manifest(frozen, persist=True)
        policy = settings()
        all_tasks = tasks()
        logs = run.ROOT / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        active, retries, failures = discover(), {}, []
        start = time.time()
        while True:
            for pid, rec in list(active.items()):
                proc = rec["proc"]
                if (proc is not None and proc.poll() is None) or (proc is None and Path(f"/proc/{pid}").exists()):
                    continue
                if rec["log"] is not None:
                    rec["log"].close()
                t = rec["task"]
                if valid(t):
                    print("complete", name(t), "pid", pid, flush=True)
                else:
                    code = proc.returncode if proc is not None else None
                    tail = rec.get("log_path")
                    text = Path(tail).read_text(errors="replace")[-5000:] if tail else ""
                    if "out of memory" in text.lower() and retries.get(name(t), 0) < 2:
                        retries[name(t)] = retries.get(name(t), 0) + 1
                        print("retry OOM", name(t), flush=True)
                    else:
                        failures.append(dict(task=t, pid=pid, exit_code=code, log=tail, tail=text))
                del active[pid]
            done = [t for t in all_tasks if valid(t)]
            running = [r["task"] for r in active.values()]
            if PILOT in done and not (run.ROOT / "pilot_verified.json").exists():
                rec = run.protocol.read(run.folder(*PILOT) / "evaluation.json")
                run.old.write_json(run.ROOT / "pilot_verified.json", dict(task=PILOT,
                    evaluation_sha256=run.fixed.sha(run.folder(*PILOT)/"evaluation.json"),
                    teacher_replay=rec["teacher_replay"], manifest_sha256=run.fixed.sha(run.MANIFEST)))
                print("pilot verified", name(PILOT), flush=True)
            pending = [t for t in all_tasks if t not in done and t not in running]
            status = dict(complete=len(done), total=len(all_tasks), remaining=len(pending),
                          active=[dict(pid=p, task=r["task"], gpu=r["gpu"]) for p, r in active.items()],
                          failures=failures, retries=retries, elapsed_seconds=round(time.time()-start),
                          pilot_verified=(run.ROOT / "pilot_verified.json").exists(),
                          shared_worker_limit=policy["shared_workers_limit"])
            run.old.write_json(run.ROOT / "queue.json", status)
            if failures:
                if not active:
                    raise RuntimeError("Queue stopped after worker failure: " + repr(failures))
                time.sleep(10)
                continue
            if not active and not pending:
                print("all complete", len(done), flush=True)
                return
            eligible = [PILOT] if PILOT not in done else pending
            busy_splits = {(r["task"][1], r["task"][2]) for r in active.values()}
            task = next((t for t in eligible if t in pending and (t[1], t[2]) not in busy_splits), None)
            if task is not None:
                with RESOURCE_LOCK.open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    workers = shared_workers()
                    workers.update({p: dict(gpu=r["gpu"], folder="wcc_global_controls_001") for p, r in active.items()})
                    choices = eligible_gpus(snapshot(), workers, policy)
                    if len(workers) < policy["shared_workers_limit"] and choices:
                        gpu = int(choices[0]["gpu"])
                        cmd = ["nice", "-n", "10", sys.executable, "-u", "-B", "-m",
                               "experiments.bidir.run_wcc_global_controls_001", "--teacher", task[0],
                               "--subject", str(task[1]), "--seed", str(task[2]), "--gpu", str(gpu)]
                        log_path = logs / (str(time.time_ns()) + "_" + name(task).replace("/", "_") + ".log")
                        log = log_path.open("x")
                        proc = subprocess.Popen(cmd, cwd=run.fixed.ROOT, env=os.environ.copy(),
                                                stdout=log, stderr=subprocess.STDOUT)
                        active[proc.pid] = dict(proc=proc, task=task, gpu=gpu, log=log, log_path=str(log_path))
                        run.old.write_json(log_path.with_suffix(".json"), dict(pid=proc.pid, task=task,
                            gpu=gpu, policy=policy, selected=choices[0], manifest_sha256=run.fixed.sha(run.MANIFEST)))
                        print("launch", name(task), "gpu", gpu, "pid", proc.pid, flush=True)
                        time.sleep(2)
                        continue
            time.sleep(10)

if __name__ == "__main__":
    main()
