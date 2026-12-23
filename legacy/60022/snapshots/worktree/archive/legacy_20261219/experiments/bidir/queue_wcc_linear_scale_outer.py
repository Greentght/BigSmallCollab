"""Shared GPU dispatch for calibration-scale replay."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse,fcntl,subprocess,time
from experiments.bidir import wcc_linear_scale_outer as p
from experiments.bidir.gpu_dispatch import eligible_gpus,settings,snapshot
from experiments.bidir.queue_utils import RESOURCE_LOCK,pid_start
from experiments.bidir.queue_wcc_final import shared_workers
PREFLIGHT=(0,2,189,130)
def dispatch(preflight=False):
    p.prepare()
    identity=p.f.digest(p.read(p.ROOT/"manifest.json"))
    if not preflight:p.check((p.ROOT/"PREFLIGHT_APPROVED").exists(),"preflight approval required")
    tasks=p.jobs()
    indices=PREFLIGHT if preflight else range(len(tasks))
    pending=[i for i in indices if not p.valid(tasks[i],identity)]
    active={};reserved={};retry={};errors=[]
    logs=p.ROOT/"logs";logs.mkdir(parents=True,exist_ok=True)
    RESOURCE_LOCK.parent.mkdir(parents=True,exist_ok=True)
    policy=dict(settings(),min_free_gpu_mb=12288)
    with (p.ROOT/"dispatch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while pending or active:
            for pid,(proc,i,log) in list(active.items()):
                code=proc.poll()
                if code is None:continue
                del active[pid];reserved.pop(pid,None)
                if code or not p.valid(tasks[i],identity):
                    tail=log.read_text(errors="replace")[-5000:]
                    if "out of memory" in tail.lower() and retry.get(i,0)<4:
                        retry[i]=retry.get(i,0)+1;pending.append(i)
                        print("[OOM RETRY]",i,retry[i],flush=True)
                    else:errors.append(dict(index=i,code=code,log=str(log),tail=tail))
                else:print("[OK]",i,tasks[i],flush=True)
            if errors and not active:
                p.f.write_json(logs/"failures.json",errors)
                raise RuntimeError("Non-resource failure, inspect logs/failures.json")
            if pending and not errors and len(active)<6:
                with RESOURCE_LOCK.open("a") as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    current={**shared_workers(),**reserved}
                    records=snapshot()
                    choices=[r for r in eligible_gpus(records,current,policy)
                             if r["free_mb"]>=12288 and not any(v["gpu"]==r["gpu"] and v["folder"]==str(p.ROOT) for v in current.values())]
                    if len(current)<10 and choices:
                        i=pending.pop(0);gpu=choices[0]["gpu"]
                        log=logs/f"worker_{i:04d}_{time.time_ns()}.log"
                        cmd=["nice","-n","10","/home/lixinli/anaconda3/envs/labram/bin/python","-B","-u","-m","experiments.bidir.wcc_linear_scale_outer","--folder",str(p.ROOT),"--gpu",str(gpu),"--worker",str(i)]
                        with log.open("x") as stream:proc=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT)
                        active[proc.pid]=(proc,i,log)
                        reserved[proc.pid]=dict(gpu=gpu,folder=str(p.ROOT),start=pid_start(proc.pid))
                        p.f.write_json(log.with_suffix(".json"),dict(index=i,job=tasks[i],gpu=gpu,policy=policy,snapshot=records,identity=identity))
                        print("[LAUNCH]",i,tasks[i],gpu,flush=True);time.sleep(2)
            p.f.write_json(logs/"queue.json",dict(complete=sum(p.valid(tasks[i],identity) for i in indices),expected=len(indices),active=list(active),pending=len(pending),errors=errors,updated=time.time()))
            if pending or active:time.sleep(10)
    print("[COMPLETE]","preflight" if preflight else "formal",flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--preflight",action="store_true");v=a.parse_args()
    if os.getpriority(os.PRIO_PROCESS,0)<10:raise RuntimeError("nice >=10 required")
    dispatch(v.preflight)

