"""Resource-aware batched dispatch for C-only tuning."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import fcntl
import subprocess
import sys
import time
from experiments.bidir import wcc_post_tune_inner as a
from experiments.bidir.queue_wcc_final import RESOURCE_LOCK, shared_workers, settings, snapshot, eligible_gpus

def main():
    if os.getpriority(os.PRIO_PROCESS,0)<10: raise RuntimeError("Launch with nice -n 10")
    *_,doc=a.context()
    a.check(a.read(a.ROOT/"manifest.json")==doc,"Manifest drift")
    identity=a.f.digest(doc); tasks=a.jobs(); policy=settings()
    pending=[i for i,j in enumerate(tasks) if not a.complete(j,identity)]
    logs=a.ROOT/"logs"; logs.mkdir(parents=True,exist_ok=True)
    active={}; failures=[]; retries={}
    with (a.ROOT/"dispatch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while pending or active:
            for pid,(proc,batch,log) in list(active.items()):
                rc=proc.poll()
                if rc is None: continue
                del active[pid]
                left=[i for i in batch if not a.complete(tasks[i],identity)]
                if rc or left:
                    tail=log.read_text(errors="replace")[-4000:]
                    if "out of memory" in tail.lower() and left and all(retries.get(i,0)<2 for i in left):
                        for i in left: retries[i]=retries.get(i,0)+1
                        pending.extend(left)
                    else: failures.append(dict(batch=batch,remaining=left,code=rc,log=str(log),tail=tail))
            count=sum(1 for j in tasks if (a.folder(j)/"complete.json").exists())
            a.f.write_json(a.ROOT/"queue.json",dict(complete=count,expected=len(tasks),pending=len(pending),
                 active=list(active),failures=failures,updated=time.time()))
            if failures and not active: raise RuntimeError("Worker failure, see queue.json")
            if pending and not failures:
                with RESOURCE_LOCK.open("a") as rl:
                    fcntl.flock(rl,fcntl.LOCK_EX)
                    workers=shared_workers()
                    stats=snapshot()
                    choices=eligible_gpus(stats,workers,policy)
                    if len(set(workers)|set(active))<policy["shared_workers_limit"] and choices:
                        gpu=choices[0]["gpu"]
                        gate=(a.folder(tasks[0])/"0"/"done.json").exists()
                        n=3 if gate else 1
                        batch=pending[:n]; del pending[:n]
                        log=logs/("batch_%04d_%d.log"%(batch[0],time.time_ns()))
                        cmd=[sys.executable,"-B","-u","-m","experiments.bidir.wcc_post_tune_inner",
                             "--folder",str(a.ROOT),"--gpu",str(gpu),"--worker",*map(str,batch)]
                        with log.open("x") as out:
                            proc=subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT)
                        active[proc.pid]=(proc,batch,log)
                        a.f.write_json(log.with_suffix(".json"),dict(batch=batch,gpu=gpu,policy=policy,
                                     snapshot=stats,workers=len(workers),identity=identity,pid=proc.pid))
                        time.sleep(2)
                        continue
            time.sleep(10)
    from experiments.bidir.report_wcc_post_tune_inner import main as report
    report()

if __name__=="__main__": main()

