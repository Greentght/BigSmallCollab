"""Resource-aware dispatch for native-teacher dual-readout controls."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[k]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import fcntl, subprocess, sys, time
from pathlib import Path
from experiments.bidir import run_wcc_bidirectional_001 as run
from experiments.bidir.queue_wcc_final import RESOURCE_LOCK, eligible_gpus, settings, shared_workers, snapshot

PILOTS={(t,1,666) for t in run.old.TEACHERS}

def tasks():
    return [(t,s,z) for s in range(1,10) for z in run.old.SEEDS for t in run.old.TEACHERS]

def valid(t):
    p=run.folder(*t)
    if not run.glob.completed(p,("evaluation.json","predictions.npz")): return False
    r=run.protocol.read(p/"evaluation.json")
    run.check((r["teacher"],r["subject"],r["seed"])==t and r["scope"]=="inner_validation"
              and r["manifest_sha256"]==run.fixed.sha(run.MANIFEST),"Invalid completed group")
    for s in run.old.STUDENTS:
        run.check(r["students"][s]["bidirectional"]["backbone_reverse_grad_norm"]>0,"Missing backbone gradient")
    return True

def main():
    run.check(os.getpriority(os.PRIO_PROCESS,0)>=10,"Queue must run nice >= 10")
    run.ROOT.mkdir(parents=True,exist_ok=True)
    with (run.ROOT/"queue.lock").open("a") as controller:
        fcntl.flock(controller,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run.manifest(persist=True)
        policy=settings()
        logs=run.ROOT/"logs"
        logs.mkdir(exist_ok=True)
        active={}
        for p in Path("/proc").glob("[0-9]*/cmdline"):
            try:
                a=p.read_bytes().decode().split(chr(0))
                if "-m" not in a or a[a.index("-m")+1]!="experiments.bidir.run_wcc_bidirectional_001": continue
                t=(a[a.index("--teacher")+1],int(a[a.index("--subject")+1]),int(a[a.index("--seed")+1]))
                active[int(p.parent.name)]=dict(proc=None,task=t,gpu=int(a[a.index("--gpu")+1]),log=None,path=None)
            except (OSError,UnicodeDecodeError,ValueError,IndexError): continue
        failures=[]
        attempts={}
        while True:
            for pid,r in list(active.items()):
                proc=r["proc"]
                if (proc is not None and proc.poll() is None) or (proc is None and Path(f"/proc/{pid}").exists()): continue
                if r["log"] is not None: r["log"].close()
                if not valid(r["task"]):
                    tail=Path(r["path"]).read_text(errors="replace")[-5000:] if r["path"] else ""
                    if "out of memory" in tail.lower() and attempts.get(r["task"],0)<2:
                        attempts[r["task"]]=attempts.get(r["task"],0)+1
                    else: failures.append(dict(task=r["task"],pid=pid,tail=tail))
                del active[pid]
            done=[t for t in tasks() if valid(t)]
            running=[r["task"] for r in active.values()]
            pending=[t for t in tasks() if t not in done and t not in running]
            run.old.write_json(run.ROOT/"queue.json",dict(complete=len(done),total=len(tasks()),
                active=[dict(pid=p,task=r["task"],gpu=r["gpu"]) for p,r in active.items()],
                failures=failures,pilot_verified=PILOTS.issubset(set(done))))
            if failures:
                if not active: raise RuntimeError(repr(failures))
                time.sleep(10)
                continue
            if not active and not pending:
                print("all complete",len(done),flush=True)
                return
            eligible=[t for t in tasks() if t in PILOTS] if not PILOTS.issubset(set(done)) else pending
            busy={(r["task"][1],r["task"][2]) for r in active.values()}
            t=next((x for x in eligible if x in pending and (x[1],x[2]) not in busy),None)
            if t is not None:
                with RESOURCE_LOCK.open("a") as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    workers=shared_workers()
                    workers.update({p:dict(gpu=r["gpu"],folder="wcc_bidirectional") for p,r in active.items()})
                    choices=eligible_gpus(snapshot(),workers,policy)
                    if len(workers)<policy["shared_workers_limit"] and choices:
                        gpu=int(choices[0]["gpu"])
                        cmd=["nice","-n","10",sys.executable,"-u","-B","-m","experiments.bidir.run_wcc_bidirectional_001",
                             "--teacher",t[0],"--subject",str(t[1]),"--seed",str(t[2]),"--gpu",str(gpu)]
                        path=logs/(str(time.time_ns())+"_"+t[0]+f"_s{t[1]}_seed{t[2]}.log")
                        log=path.open("x")
                        proc=subprocess.Popen(cmd,cwd=run.fixed.ROOT,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT)
                        active[proc.pid]=dict(proc=proc,task=t,gpu=gpu,log=log,path=str(path))
                        run.old.write_json(path.with_suffix(".json"),dict(pid=proc.pid,task=t,gpu=gpu,policy=policy,selected=choices[0]))
                        print("launch",t,"gpu",gpu,"pid",proc.pid,flush=True)
                        time.sleep(3)
                        continue
            time.sleep(10)

if __name__=="__main__": main()
