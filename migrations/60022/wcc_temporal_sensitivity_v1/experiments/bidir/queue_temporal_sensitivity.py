"""Shared GPU scheduler for temporal sensitivity replay."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse, fcntl, json, subprocess, sys, time
from pathlib import Path
from experiments.bidir.gpu_dispatch import snapshot,settings,eligible_gpus
from experiments.bidir.queue_utils import RESOURCE_LOCK,pid_start
from experiments.bidir.queue_wcc_final_window_shuffle_all45 import active_workers
from experiments.bidir.wcc_final_protocol import TEACHERS,STUDENTS
OUT=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_temporal_sensitivity_v1")
def done(g):
    t,s,z=g
    return all((OUT/"folds"/f"{t}_{n}"/f"s{s}_seed{z}.npz").exists() and
        (OUT/"folds"/f"{t}_{n}"/f"s{s}_seed{z}.json").exists() for n in STUDENTS)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--full",action="store_true")
    args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True); (OUT/"logs").mkdir(exist_ok=True)
    groups=[(t,s,z) for t in TEACHERS for s in range(9) for z in (666,667,668)]
    assert len(groups)==81 and len(STUDENTS)==3
    pilot=[(t,0,666) for t in TEACHERS]
    if args.full: assert all(done(g) for g in pilot), "pilot not verified"
    else: groups=pilot
    policy=settings(); active={}; failures=[]
    with (OUT/("full.lock" if args.full else "pilot.lock")).open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            for pid,v in list(active.items()):
                proc,stream,g,gpu=v
                rc=proc.poll()
                if rc is None:continue
                stream.close();del active[pid]
                if rc or not done(g):failures.append((g,rc)); print("FAIL",g,rc,flush=True)
                else:print("PASS",g,flush=True)
            pending=[g for g in groups if not done(g) and g not in [v[2] for v in active.values()] and g not in [v[0] for v in failures]]
            if not pending and not active:
                if failures: raise RuntimeError(str(failures))
                print("ALL_PASS",len(groups),flush=True);return
            if pending and not failures:
                with RESOURCE_LOCK.open("a") as lk:
                    fcntl.flock(lk,fcntl.LOCK_EX)
                    shared=active_workers()
                    for pid,(_,_,_,gpu) in active.items():shared.setdefault(pid,dict(gpu=gpu,start=pid_start(pid)))
                    choices=eligible_gpus(snapshot(),shared,policy) if len(shared)<policy["shared_workers_limit"] else []
                    if choices:
                        gpu=choices[0]["gpu"];g=pending[0];t,s,z=g
                        stream=(OUT/"logs"/f"{t}_s{s}_seed{z}.log").open("a")
                        cmd=["nice","-n","10",sys.executable,"-u","-B","-m","experiments.bidir.run_temporal_sensitivity",
                            "--teacher",t,"--subject",str(s),"--seed",str(z),"--gpu",str(gpu)]
                        proc=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                        active[proc.pid]=(proc,stream,g,gpu)
                        print("LAUNCH",g,gpu,proc.pid,flush=True)
            time.sleep(5)
if __name__=="__main__":main()
