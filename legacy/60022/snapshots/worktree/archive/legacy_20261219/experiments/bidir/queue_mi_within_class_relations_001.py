"""Dispatch within-class relation pilot with an enforced pilot gate."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS",
          "BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[k]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import fcntl
import subprocess
import sys
import time
from pathlib import Path
from experiments.bidir import run_mi_within_class_relations_001 as run
from experiments.bidir.queue_wcc_final import RESOURCE_LOCK,eligible_gpus,settings,shared_workers,snapshot

PILOT=("cbramod",1)
def tasks(): return [(t,s) for s in range(1,10) for t in run.old.TEACHERS]
def name(t): return f"{t[0]}/s{t[1]}/seed{run.SEED}"
def valid(t):
    path=run.folder(*t)
    if not run.done(path): return False
    r=run.protocol.read(path/"evaluation.json")
    run.check(r["scope"]=="inner_validation" and (r["teacher"],r["subject"])==t and
              r["manifest_sha256"]==run.fixed.sha(run.MANIFEST),"Invalid "+name(t))
    for student in run.old.STUDENTS:
        run.check(set(r["students"][student])==set(run.ARMS),"Missing arms")
        for a in run.ARMS:
            tr=r["students"][student][a]["trace"]
            run.check(tr["max_abs_fold_error"]<1e-4 and tr["rel_counts"]["eligible"]>0 and
                      tr["rel_counts"]["n_early"]>0 and tr["rel_counts"]["n_late"]>0,
                      "Relation loss never active")
    return True

def discover():
    found={}
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            a=p.read_bytes().decode().split("\0")
            if "-m" not in a or a[a.index("-m")+1]!="experiments.bidir.run_mi_within_class_relations_001": continue
            t=(a[a.index("--teacher")+1],int(a[a.index("--subject")+1]))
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
        start=time.time()
        while True:
            for pid,r in list(active.items()):
                proc=r["proc"]
                if (proc is not None and proc.poll() is None) or (proc is None and Path(f"/proc/{pid}").exists()): continue
                if r["log"] is not None: r["log"].close()
                task=r["task"]
                if valid(task): print("complete",name(task),flush=True)
                else:
                    path=r.get("log_path")
                    tail=Path(path).read_text(errors="replace")[-5000:] if path else ""
                    if "out of memory" in tail.lower() and retries.get(name(task),0)<2:
                        retries[name(task)]=retries.get(name(task),0)+1
                    else: failures.append(dict(task=task,log=path,tail=tail,code=proc.returncode if proc else None))
                del active[pid]
            done=[t for t in tasks() if valid(t)]
            running=[r["task"] for r in active.values()]
            pending=[t for t in tasks() if t not in done and t not in running]
            run.old.write_json(run.ROOT/"queue.json",dict(complete=len(done),total=len(tasks()),
                remaining=len(pending),active=[dict(pid=p,task=r["task"],gpu=r["gpu"]) for p,r in active.items()],
                failures=failures,retries=retries,elapsed_seconds=round(time.time()-start),pilot_verified=PILOT in done))
            if failures:
                if not active: raise RuntimeError(repr(failures))
                time.sleep(10); continue
            if not active and not pending:
                print("all complete",len(done),flush=True); return
            eligible=[PILOT] if PILOT not in done else pending
            busy={r["task"][1] for r in active.values()}
            task=next((t for t in eligible if t in pending and t[1] not in busy),None)
            if task:
                with RESOURCE_LOCK.open("a") as lk:
                    fcntl.flock(lk,fcntl.LOCK_EX)
                    workers=shared_workers()
                    workers.update({p:dict(gpu=r["gpu"],folder="mi_relations") for p,r in active.items()})
                    choices=eligible_gpus(snapshot(),workers,policy)
                    if len(workers)<policy["shared_workers_limit"] and choices:
                        gpu=int(choices[0]["gpu"])
                        cmd=["nice","-n","10",sys.executable,"-u","-B","-m",
                             "experiments.bidir.run_mi_within_class_relations_001",
                             "--teacher",task[0],"--subject",str(task[1]),"--gpu",str(gpu)]
                        path=logs/(str(time.time_ns())+"_"+name(task).replace("/","_")+".log")
                        log=path.open("x")
                        proc=subprocess.Popen(cmd,cwd=run.fixed.ROOT,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT)
                        active[proc.pid]=dict(proc=proc,task=task,gpu=gpu,log=log,log_path=str(path))
                        run.old.write_json(path.with_suffix(".json"),dict(pid=proc.pid,task=task,gpu=gpu,
                            policy=policy,selected=choices[0],manifest_sha256=run.fixed.sha(run.MANIFEST)))
                        print("launch",name(task),gpu,proc.pid,flush=True)
                        time.sleep(2); continue
            time.sleep(10)

if __name__=="__main__": main()
