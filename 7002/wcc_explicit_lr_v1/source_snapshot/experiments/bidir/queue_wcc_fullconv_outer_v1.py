"""Shared-lock GPU dispatcher for the frozen paired-GELU experiment."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[key]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse, fcntl, subprocess, time, random
from experiments.bidir import wcc_fullconv_outer_v1 as p
from experiments.bidir.gpu_dispatch import eligible_gpus, settings, snapshot
from experiments.bidir.queue_utils import RESOURCE_LOCK,pid_start
from experiments.bidir.queue_wcc_final import shared_workers

def dispatch():
    identity=p.f.digest(p.prepare()); tasks=p.jobs()
    pending=[i for i,j in enumerate(tasks) if not p.valid(j,identity)]
    logs=p.ROOT/"logs"; logs.mkdir(parents=True,exist_ok=True)
    RESOURCE_LOCK.parent.mkdir(parents=True,exist_ok=True)
    policy=dict(settings(),shared_workers_limit=10,min_free_gpu_mb=12288)
    active={}; reservations={}; failures=[]; retries={}; cooldown={}
    with (p.ROOT/"dispatch.lock").open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while pending or active:
            for pid,(proc,idx,log,gpu) in list(active.items()):
                code=proc.poll()
                if code is None: continue
                del active[pid]; reservations.pop(pid,None)
                if code or not p.valid(tasks[idx],identity):
                    tail=log.read_text(errors="replace")[-4000:]
                    if "CUDA error: out of memory" in tail and retries.get(idx,0)<5:
                        retries[idx]=retries.get(idx,0)+1; cooldown[gpu]=time.time()+300; pending.append(idx)
                        with (logs/"retry_events.jsonl").open("a") as stream:
                            import json
                            stream.write(json.dumps(dict(index=idx,gpu=gpu,attempt=retries[idx],log=str(log),time=time.time()))+"\n")
                        print("[RETRY OOM]",tasks[idx],"gpu",gpu,flush=True)
                    else:
                        failures.append(dict(index=idx,code=code,log=str(log),tail=tail))
                else: print("[OK]",tasks[idx],flush=True)
            if failures and not active:
                p.f.write_json(logs/"failures.json",failures)
                raise RuntimeError("Worker failures: "+str(logs/"failures.json"))
            # Complete and verify one full paired run before scaling up.
            limit=10 if any(p.valid(j,identity) for j in tasks[:1]) else 1
            if pending and not failures and len(active)<limit:
                with RESOURCE_LOCK.open("a") as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    current={**shared_workers(),**reservations}; records=snapshot()
                    choices=[c for c in eligible_gpus(records,current,policy) if cooldown.get(c["gpu"],0)<=time.time()]
                    if len(current)<10 and choices:
                        idx=pending.pop(0); gpu=choices[0]["gpu"]
                        log=logs/f"worker_{idx:04d}_{time.time_ns()}.log"
                        # Advertise --folder so every shared dispatcher counts this worker.
                        entry="from experiments.bidir.wcc_fullconv_outer_v1 import worker; import sys; worker(int(sys.argv[2]),[int(sys.argv[4])])"
                        cmd=["nice","-n","10","/home/lixinli/anaconda3/envs/labram/bin/python","-B","-u","-c",entry,"--gpu",str(gpu),"--worker",str(idx),"--folder",str(p.ROOT)]
                        with log.open("x") as stream:
                            proc=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1"))
                        active[proc.pid]=(proc,idx,log,gpu)
                        reservations[proc.pid]=dict(gpu=gpu,folder=str(p.ROOT),start=pid_start(proc.pid))
                        p.f.write_json(log.with_suffix(".json"),dict(job=tasks[idx],gpu=gpu,policy=policy,snapshot=records,identity=identity,pid=proc.pid))
                        print("[LAUNCH]",tasks[idx],"gpu",gpu,flush=True); time.sleep(2)
            p.f.write_json(logs/"queue.json",dict(complete=sum(p.valid(j,identity) for j in tasks),expected=len(tasks),pending=len(pending),active=list(active),failures=failures,updated=time.time()))
            if pending or active: time.sleep(random.uniform(2.0, 4.0))
    from experiments.bidir import wcc_fullconv_report_v1 as report
    report.main()
    print("[COMPLETE]",len(tasks),flush=True)

if __name__=="__main__":
    if os.getpriority(os.PRIO_PROCESS,0)<10: raise RuntimeError("launch with nice -n 10")
    dispatch()
