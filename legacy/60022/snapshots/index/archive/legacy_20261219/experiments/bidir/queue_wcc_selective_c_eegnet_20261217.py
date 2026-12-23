"""Shared-policy dispatcher for selective WCC experiments."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[key]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse,fcntl,subprocess,time
from experiments.bidir import wcc_selective_c_eegnet_20261217 as p
from experiments.bidir.gpu_dispatch import settings,snapshot,eligible_gpus
from experiments.bidir.queue_utils import RESOURCE_LOCK,pid_start
from experiments.bidir.queue_wcc_final import shared_workers

PYTHON="/home/lixinli/anaconda3/envs/labram/bin/python"

def dispatch(pilot,limit):
    policy=settings()
    p.ROOT.mkdir(parents=True,exist_ok=True)
    logroot=p.ROOT/"logs"
    logroot.mkdir(parents=True,exist_ok=True)
    jobs=p.a.jobs()
    p.check(len(jobs)==81,"Unexpected job count")
    pilot_ids=[i for i,j in enumerate(jobs) if j[1:]==(1,666)]
    p.check(len(pilot_ids)==3,"Missing pilot task")
    if not pilot:
        p.check(all(p.valid(jobs[i]) for i in pilot_ids),"Pilot gate not passed")
    ids=pilot_ids if pilot else list(range(len(jobs)))
    pending=[i for i in ids if not p.valid(jobs[i])]
    running={}; reserved={}; failed=[]; attempts={}
    print("QUEUE", "pilot" if pilot else "formal",len(pending),"limit",limit,flush=True)
    while pending or running:
        for pid,(proc,i,log) in list(running.items()):
            rc=proc.poll()
            if rc is None: continue
            del running[pid]; del reserved[pid]
            if rc or not p.valid(jobs[i]):
                tail=log.read_text(errors="replace")[-5000:].lower()
                if ("out of memory" in tail or "cublas_status_alloc_failed" in tail) and attempts.get(i,0)<3:
                    attempts[i]=attempts.get(i,0)+1
                    pending.append(i)
                    print("RETRY_OOM",i,attempts[i],str(log),flush=True)
                else:
                    failed.append((i,rc,str(log)))
            else: print("OK",i,jobs[i],flush=True)
        if failed and not running: raise RuntimeError(str(failed))
        if pending and not failed and len(running)<limit:
            with RESOURCE_LOCK.open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                active={**shared_workers(),**reserved}
                choices=eligible_gpus(snapshot(),active,policy)
                if len(active)<policy["shared_workers_limit"] and choices:
                    gpu=choices[0]["gpu"]; i=pending.pop(0)
                    log=logroot/("job_%03d.log"%i)
                    attempt=0
                    while log.exists():
                        attempt+=1
                        log=logroot/("job_%03d_attempt%d.log"%(i,attempt))
                    cmd=["nice","-n","10",PYTHON,"-u","-B","-m",
                         "experiments.bidir.wcc_selective_c_eegnet_20261217","--gpu",str(gpu),
                         "--index",str(i),"--folder",str(p.ROOT)]
                    with log.open("a") as stream:
                        proc=subprocess.Popen(cmd,cwd=p.f.ROOT,stdout=stream,stderr=subprocess.STDOUT,
                                              env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1"))
                    running[proc.pid]=(proc,i,log)
                    reserved[proc.pid]=dict(gpu=gpu,folder=str(p.ROOT),start=pid_start(proc.pid))
                    print("LAUNCH",i,jobs[i],"gpu",gpu,"pid",proc.pid,flush=True)
        if pending or running: time.sleep(10)
    print("VERIFIED",sum(p.valid(jobs[i]) for i in ids),"/",len(ids),flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--pilot",action="store_true")
    ap.add_argument("--workers",type=int,default=6)
    args=ap.parse_args()
    p.check(1<=args.workers<=10,"Invalid worker limit")
    p.ROOT.mkdir(parents=True,exist_ok=True)
    with (p.ROOT/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dispatch(args.pilot,args.workers)

if __name__=="__main__": main()
