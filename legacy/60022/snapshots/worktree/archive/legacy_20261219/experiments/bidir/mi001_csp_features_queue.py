"""Resource-aware resumable dispatcher for native MI CE feature recovery."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse,fcntl,subprocess,time
from experiments.bidir import mi001_csp_features as p
from experiments.bidir.gpu_dispatch import eligible_gpus,settings,snapshot
from experiments.bidir.queue_utils import RESOURCE_LOCK,pid_start
from experiments.bidir.queue_wcc_final import shared_workers
PYTHON="/home/lixinli/anaconda3/envs/cbramod/bin/python"
def done(s,z,n):
    out=p.ROOT/"features"/f"s{s}_seed{z}"/f"{n}.npz"
    meta=out.with_suffix(".json")
    if not out.exists() and not meta.exists(): return False
    if not out.exists() or not meta.exists(): raise ValueError("partial output "+str(out))
    rec=p.p.read(meta)
    if rec["feature_sha256"]!=p.f.sha(out) or rec["identity"]["code_sha256"]!=p.f.sha(p.__file__):
        raise ValueError("changed feature "+str(out))
    return True
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--workers",type=int,default=6);a=ap.parse_args()
    if not 1<=a.workers<=10 or os.getpriority(os.PRIO_PROCESS,0)<10: raise ValueError("invalid resources")
    policy=dict(settings(),min_free_gpu_mb=12288)
    jobs=[(s,z,n) for s,z in p.JOBS for n in p.MODELS]
    logs=p.ROOT/"logs"; logs.mkdir(parents=True,exist_ok=True)
    active={}; reserved={}; failures=[]; tries={}
    with (p.ROOT/"dispatch.lock").open("a") as controller:
        fcntl.flock(controller,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while any(w["folder"]==str(p.ROOT) for w in shared_workers().values()):
            print("WAIT for prior own workers",flush=True)
            time.sleep(10)
        pending=[j for j in jobs if not done(*j)]
        while pending or active:
            for pid,(proc,j,log) in list(active.items()):
                rc=proc.poll()
                if rc is None: continue
                del active[pid];reserved.pop(pid,None)
                if rc or not done(*j):
                    tail=log.read_text(errors="replace")[-5000:]
                    resource=any(t in tail.lower() for t in ("out of memory","cuda initialization","cuda error: initialization error","cudaerrorinitializationerror"))
                    if resource and tries[j]<3:
                        pending.append(j);print("RETRY",j,flush=True)
                    else: failures.append(dict(job=j,rc=rc,log=str(log),tail=tail))
                else: print("DONE",j,flush=True)
            if failures and not active:
                p.f.write_json(logs/"failures.json",failures)
                raise RuntimeError("Feature failure; see "+str(logs/"failures.json"))
            pilot=set(jobs[:6])
            gate=all(done(*j) for j in pilot)
            allowed=[j for j in pending if gate or j in pilot]
            if allowed and not failures and len(active)<a.workers:
                with RESOURCE_LOCK.open("a") as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    workers={**shared_workers(),**reserved}
                    try:
                        records=snapshot()
                    except (subprocess.TimeoutExpired,subprocess.CalledProcessError,OSError) as exc:
                        print("GPU query unavailable",repr(exc),flush=True)
                        records=[]
                    choices=[g for g in eligible_gpus(records,workers,policy) if all(w["gpu"]!=g["gpu"] for w in workers.values())]
                    if len(workers)<10 and choices:
                        j=allowed[0]; pending.remove(j);s,z,n=j;gpu=choices[0]["gpu"]
                        tries[j]=tries.get(j,0)+1
                        log=logs/f"s{s}_seed{z}_{n}_{time.time_ns()}.log"
                        cmd=["nice","-n","10",PYTHON,"-B","-u","-m","experiments.bidir.mi001_csp_features",
                             "--folder",str(p.ROOT),"--gpu",str(gpu),"--subject",str(s),"--seed",str(z),"--model",n]
                        with log.open("x") as stream:
                            proc=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT)
                        active[proc.pid]=(proc,j,log)
                        reserved[proc.pid]=dict(gpu=gpu,folder=str(p.ROOT),start=pid_start(proc.pid))
                        print("LAUNCH",j,"gpu",gpu,flush=True)
                        time.sleep(2)
            complete=len(jobs)-len(pending)-len(active)-len(failures)
            p.f.write_json(logs/"queue.json",dict(complete=complete,expected=len(jobs),pending=len(pending),
                active=list(active),failures=failures,pilot_passed=gate,updated=time.time()))
            if pending or active: time.sleep(10)
    print("COMPLETE",len(jobs),flush=True)
if __name__=="__main__": main()

