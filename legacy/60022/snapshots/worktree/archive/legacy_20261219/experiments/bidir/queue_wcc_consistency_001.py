"""Shared dispatch for calibration-only temporal controls."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[k]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import fcntl
import subprocess
import sys
import time
from pathlib import Path
from experiments.bidir import run_wcc_consistency_001 as run
from experiments.bidir.queue_wcc_final import RESOURCE_LOCK, eligible_gpus, settings, shared_workers, snapshot

PILOT=("none",1,666)

def tasks():
    return [(t,s,z) for s in range(1,10) for z in run.old.SEEDS for t in ("none",)+run.old.TEACHERS]

def name(t):
    return f"{t[0]}/s{t[1]}/seed{t[2]}"

def valid(t):
    p=run.folder(t[1],t[2],t[0])
    if not run.complete(p): return False
    r=run.protocol.read(p/"evaluation.json")
    run.check(r["scope"]=="inner_validation" and (r["teacher"],r["subject"],r["seed"])==t
              and r["manifest_sha256"]==run.fixed.sha(run.MANIFEST),"Invalid "+name(t))
    for s in run.old.STUDENTS:
        arms=r["students"][s]
        run.check(set(arms)==set(run.ARMS if t[0]=="none" else (run.L,)),"Incomplete "+name(t))
        for a in arms.values():
            run.check(a["trace"]["max_abs_fold_error"]<1e-4,"Bad fold "+name(t))
    return True

def discover():
    found={}
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            a=p.read_bytes().decode().split("\0")
            if "-m" not in a or a[a.index("-m")+1]!="experiments.bidir.run_wcc_consistency_001": continue
            t=(a[a.index("--teacher")+1],int(a[a.index("--subject")+1]),int(a[a.index("--seed")+1]))
            found[int(p.parent.name)]=dict(proc=None,task=t,gpu=int(a[a.index("--gpu")+1]),log=None)
        except (OSError,UnicodeDecodeError,ValueError,IndexError): pass
    return found

def main():
    run.check(os.getpriority(os.PRIO_PROCESS,0)>=10,"Queue requires nice>=10")
    run.ROOT.mkdir(parents=True,exist_ok=True)
    with (run.ROOT/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run.glob.load_frozen(verify_weights=True)
        run.manifest(persist=True)
        policy=settings()
        logs=run.ROOT/"logs"
        logs.mkdir(exist_ok=True)
        active,failures,retries=discover(),[],{}
        started=time.time()
        all_tasks=tasks()
        while True:
            for pid,r in list(active.items()):
                proc=r["proc"]
                if (proc is not None and proc.poll() is None) or (proc is None and Path(f"/proc/{pid}").exists()): continue
                if r["log"] is not None: r["log"].close()
                t=r["task"]
                if valid(t): print("complete",name(t),flush=True)
                else:
                    path=r.get("log_path")
                    tail=Path(path).read_text(errors="replace")[-5000:] if path else ""
                    if "out of memory" in tail.lower() and retries.get(name(t),0)<2:
                        retries[name(t)]=retries.get(name(t),0)+1
                    else: failures.append(dict(task=t,log=path,tail=tail,code=proc.returncode if proc else None))
                del active[pid]
            done=[t for t in all_tasks if valid(t)]
            running=[r["task"] for r in active.values()]
            pending=[t for t in all_tasks if t not in done and t not in running]
            run.old.write_json(run.ROOT/"queue.json",dict(complete=len(done),total=len(all_tasks),
                remaining=len(pending),active=[dict(pid=p,task=r["task"],gpu=r["gpu"]) for p,r in active.items()],
                failures=failures,retries=retries,elapsed_seconds=round(time.time()-started),
                pilot_verified=PILOT in done,shared_worker_limit=policy["shared_workers_limit"]))
            if failures:
                if not active: raise RuntimeError(repr(failures))
                time.sleep(10); continue
            if not active and not pending:
                print("all complete",len(done),flush=True); return
            eligible=[PILOT] if PILOT not in done else pending
            busy={(r["task"][1],r["task"][2]) for r in active.values()}
            task=next((t for t in eligible if t in pending and (t[1],t[2]) not in busy),None)
            if task is not None:
                with RESOURCE_LOCK.open("a") as lk:
                    fcntl.flock(lk,fcntl.LOCK_EX)
                    workers=shared_workers()
                    workers.update({p:dict(gpu=r["gpu"],folder="wcc_consistency") for p,r in active.items()})
                    choices=eligible_gpus(snapshot(),workers,policy)
                    if len(workers)<policy["shared_workers_limit"] and choices:
                        gpu=int(choices[0]["gpu"])
                        cmd=["nice","-n","10",sys.executable,"-u","-B","-m","experiments.bidir.run_wcc_consistency_001",
                             "--teacher",task[0],"--subject",str(task[1]),"--seed",str(task[2]),"--gpu",str(gpu)]
                        path=logs/(str(time.time_ns())+"_"+name(task).replace("/","_")+".log")
                        log=path.open("x")
                        proc=subprocess.Popen(cmd,cwd=run.fixed.ROOT,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT)
                        active[proc.pid]=dict(proc=proc,task=task,gpu=gpu,log=log,log_path=str(path))
                        run.old.write_json(path.with_suffix(".json"),dict(pid=proc.pid,task=task,gpu=gpu,policy=policy,
                            selected=choices[0],manifest_sha256=run.fixed.sha(run.MANIFEST)))
                        print("launch",name(task),gpu,proc.pid,flush=True)
                        time.sleep(2); continue
            time.sleep(10)

if __name__=="__main__": main()
