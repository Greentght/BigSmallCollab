"""Shared-resource queue for the calibration-only residual pilot."""
from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
            "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS",
            "BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[key]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import argparse, fcntl, subprocess, sys, time
from pathlib import Path
from experiments.bidir import run_wcc_residual_001 as r
from experiments.bidir.queue_wcc_final import RESOURCE_LOCK, eligible_gpus, settings, shared_workers, snapshot

def done(s,z,mode):
    for student in r.STUDENTS:
        p=r.ROOT/"heads"/mode/f"s{s}_seed{z}"/student
        marker=p/"completion.json"
        if not marker.exists(): return False
        a=r.protocol.read(marker)
        r.check(a["code_sha256"]==r.fixed.sha(r.__file__) and
                a["pred_sha256"]==r.fixed.sha(p/"predictions.npz") and
                a["advantage_sha256"]==r.fixed.sha(p/"advantages.npz"),"Invalid heads "+str(p))
    return True

def ready(t,mode):
    if mode=="full": return True
    from experiments.bidir import residual_oof_adapter as oa
    s,z=t
    return all((oa.ROOT/f"s{s}_seed{z}"/(model+".json")).is_file()
               for model in r.TEACHERS+r.STUDENTS)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode",choices=("full","oof"),default="full")
    a=ap.parse_args()
    r.check(os.getpriority(os.PRIO_PROCESS,0)>=10,"Launch with nice -n 10")
    logroot=r.ROOT/"logs"/a.mode
    logroot.mkdir(parents=True,exist_ok=True)
    with (logroot/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        all_tasks=[(s,z) for s in range(1,10) for z in r.old.SEEDS]
        active={};failures=[]; retries={};policy=settings();start=time.monotonic()
        while True:
            for pid,(proc,t,gpu,log,path) in list(active.items()):
                code=proc.poll()
                if code is None: continue
                log.close();del active[pid]
                if done(*t,a.mode): print("complete",t,flush=True);continue
                tail=path.read_text(errors="replace")[-5000:]
                if "out of memory" in tail.lower() and retries.get(t,0)<2:
                    retries[t]=retries.get(t,0)+1
                else: failures.append(dict(task=t,code=code,log=str(path),tail=tail))
            complete=[t for t in all_tasks if done(*t,a.mode)]
            running=[v[1] for v in active.values()]
            pending=[t for t in all_tasks if t not in complete and t not in running]
            r.old.write_json(logroot/"status.json",dict(complete=len(complete),total=len(all_tasks),
                active=[dict(pid=p,task=v[1],gpu=v[2]) for p,v in active.items()],pending=len(pending),
                failures=failures,elapsed_seconds=round(time.monotonic()-start),policy=policy))
            if failures and not active: raise RuntimeError(str(failures))
            if not pending and not active: print("all complete",flush=True);return
            candidates=[t for t in pending if ready(t,a.mode)]
            if (1,666) not in complete:
                candidates=[t for t in candidates if t==(1,666)]
            if candidates and not failures:
                with RESOURCE_LOCK.open("a") as lk:
                    fcntl.flock(lk,fcntl.LOCK_EX)
                    workers=shared_workers()
                    workers.update({p:dict(gpu=v[2],folder="residual") for p,v in active.items()})
                    choices=eligible_gpus(snapshot(),workers,policy)
                    if len(workers)<policy["shared_workers_limit"] and choices:
                        t=candidates[0];gpu=int(choices[0]["gpu"])
                        cmd=["nice","-n","10",sys.executable,"-u","-B","-m",
                             "experiments.bidir.run_wcc_residual_001","--subject",str(t[0]),
                             "--seed",str(t[1]),"--gpu",str(gpu),"--mode",a.mode]
                        path=logroot/(str(time.time_ns())+f"_s{t[0]}_seed{t[1]}.log")
                        log=path.open("x");proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,
                             cwd=r.fixed.ROOT,env=os.environ.copy())
                        active[proc.pid]=(proc,t,gpu,log,path)
                        print("launch",t,gpu,proc.pid,flush=True)
                        time.sleep(2);continue
            time.sleep(10)
if __name__=="__main__": main()

