"""Shared resource dispatch for frozen C grid."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[key]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse,fcntl,subprocess,time
from experiments.bidir import wcc_linear_erp_mirepnet_v4 as p
from experiments.bidir.gpu_dispatch import eligible_gpus, settings, snapshot
from experiments.bidir.queue_utils import RESOURCE_LOCK,pid_start
from experiments.bidir.queue_wcc_final import shared_workers

def dispatch(limit):
    p.prepare()
    identity=p.f.digest(p.read(p.ROOT/"manifest.json"))
    tasks=p.jobs()
    pending=[i for i,j in enumerate(tasks) if not p.valid(j,identity)]
    logs=p.ROOT/"logs"; logs.mkdir(parents=True,exist_ok=True)
    RESOURCE_LOCK.parent.mkdir(parents=True,exist_ok=True)
    policy=dict(settings(),shared_workers_limit=10,min_free_gpu_mb=8192)
    active={}; reservations={}; failures=[]
    with (p.ROOT/"dispatch.lock").open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while pending or active:
            for pid,(proc,idx,log) in list(active.items()):
                code=proc.poll()
                if code is None: continue
                del active[pid]; reservations.pop(pid,None)
                if code or not p.valid(tasks[idx],identity):
                    failures.append(dict(index=idx,code=code,log=str(log),tail=log.read_text(errors="replace")[-4000:]))
                else: print("[OK]",tasks[idx],flush=True)
            if failures and not active:
                p.f.write_json(logs/"failures.json",failures)
                raise RuntimeError("Worker failures: "+str(logs/"failures.json"))
            audited=(p.ROOT/"AUDIT_APPROVED").exists()
            effective_limit=limit if audited else 1
            if not audited and any(p.valid(j,identity) for j in tasks):
                print("[AUDIT GATE] waiting for local parameter verification",flush=True)
                return
            if pending and not failures and len(active)<effective_limit:
                with RESOURCE_LOCK.open("a") as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    current={**shared_workers(),**reservations}
                    records=snapshot()
                    choices=eligible_gpus(records,current,policy)
                    if len(current)<10 and choices:
                        idx=pending.pop(0); gpu=choices[0]["gpu"]
                        log=logs/f"worker_{idx:04d}_{time.time_ns()}.log"
                        cmd=["nice","-n","10","/home/lixinli/anaconda3/envs/labram/bin/python","-B","-u","-m","experiments.bidir.wcc_linear_erp_mirepnet_v4","--folder",str(p.ROOT),"--gpu",str(gpu),"--worker",str(idx)]
                        with log.open("x") as stream:
                            proc=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1"))
                        active[proc.pid]=(proc,idx,log)
                        reservations[proc.pid]=dict(gpu=gpu,folder=str(p.ROOT),start=pid_start(proc.pid))
                        p.f.write_json(log.with_suffix(".json"),dict(job=tasks[idx],gpu=gpu,policy=policy,snapshot=records,identity=identity,pid=proc.pid))
                        print("[LAUNCH]",tasks[idx],"gpu",gpu,flush=True)
                        time.sleep(2)
            p.f.write_json(logs/"queue.json",dict(complete=sum(p.valid(j,identity) for j in tasks),expected=len(tasks),pending=len(pending),active=list(active),failures=failures,updated=time.time()))
            if pending or active: time.sleep(10)
    print("[COMPLETE]",len(tasks),flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--workers",type=int,default=8); a=ap.parse_args()
    if not 1<=a.workers<=10: ap.error("workers must be 1..10")
    if os.getpriority(os.PRIO_PROCESS,0)<10: raise RuntimeError("launch with nice -n 10")
    dispatch(a.workers)

