"""Resource-aware dispatch for native two-head backbone experiments."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS"):os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse,fcntl,subprocess,sys,time,json
from experiments.bidir.run_mi_two_head_backbone_20261217 import ROOT,SEEDS
from experiments.bidir.gpu_dispatch import eligible_gpus,settings,snapshot
from experiments.bidir.queue_wcc_final import shared_workers,RESOURCE_LOCK
def complete(sub,seed):
    p=ROOT/f"s{sub}_seed{seed}"/"complete.json"
    if not p.exists():return False
    from experiments.bidir.mi_structure_probes_20261216 import sha
    return all(sha(p.parent/n)==h for n,h in json.loads(p.read_text()).items())
def main(pilot):
    ROOT.mkdir(parents=True,exist_ok=True)
    logs=ROOT/"logs";logs.mkdir(exist_ok=True)
    tasks=[(1,666)] if pilot else [(s,z) for s in range(1,10) for z in SEEDS]
    with (ROOT/"dispatch.lock").open("a") as lock:
      fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
      active={};failed=[]
      while True:
        for pid,(proc,task,log) in list(active.items()):
            rc=proc.poll()
            if rc is None:continue
            log.close();del active[pid]
            if rc or not complete(*task):failed.append((task,rc))
            print("FINISHED",task,rc,flush=True)
        if failed:
            if not active:raise RuntimeError(str(failed))
            time.sleep(10);continue
        pending=[t for t in tasks if not complete(*t) and t not in [a[1] for a in active.values()]]
        if not pending and not active:
            print("COMPLETE",len(tasks),flush=True);return
        if pending and len(active)<4:
          with RESOURCE_LOCK.open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            workers=shared_workers()
            workers.update({pid:dict(gpu=int(proc.args[proc.args.index("--gpu")+1])) for pid,(proc,_,_) in active.items()})
            opts=eligible_gpus(snapshot(),workers,settings())
            if len(workers)<settings()["shared_workers_limit"] and opts:
                sub,seed=pending[0];gpu=int(opts[0]["gpu"])
                log=(logs/f"{time.time_ns()}_s{sub}_seed{seed}.log").open("x")
                cmd=["nice","-n","10",sys.executable,"-B","-u","-m","experiments.bidir.run_mi_two_head_backbone_20261217",
                     "--subject",str(sub),"--seed",str(seed),"--gpu",str(gpu)]
                if pilot:cmd.append("--pilot")
                proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
                active[proc.pid]=(proc,(sub,seed),log)
                print("START",sub,seed,gpu,proc.pid,flush=True)
          time.sleep(10)
        else:time.sleep(10)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--pilot",action="store_true");a=ap.parse_args();main(a.pilot)

