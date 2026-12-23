"""Shared GPU scheduling for native CE-only temporal sensitivity."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse,fcntl,subprocess,sys,time
from pathlib import Path
from experiments.bidir.gpu_dispatch import snapshot,settings,eligible_gpus
from experiments.bidir.queue_utils import RESOURCE_LOCK,pid_start
from experiments.bidir.queue_wcc_final_window_shuffle_all45 import active_workers
OUT=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_ce_temporal_sensitivity_v1")
TEACHERS=("cbramod","mirepnet","neurogpt")
STUDENTS=("ifnet","eegnet","adfcnn")
def done(g):
    s,i,z=g
    return all((OUT/"folds"/f"{t}_{s}"/f"s{i}_seed{z}.npz").exists() and
        (OUT/"folds"/f"{t}_{s}"/f"s{i}_seed{z}.json").exists() for t in TEACHERS)
def main():
    a=argparse.ArgumentParser();a.add_argument("--full",action="store_true");args=a.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);(OUT/"logs").mkdir(exist_ok=True)
    groups=[(s,i,z) for s in STUDENTS for i in range(9) for z in (666,667,668)]
    pilot=[(s,0,666) for s in STUDENTS]
    if args.full: assert all(done(g) for g in pilot), "pilot incomplete"
    else: groups=pilot
    policy=settings();active={};fail=[];attempts={};avoid={}
    with (OUT/("full.lock" if args.full else "pilot.lock")).open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            for pid,(proc,stream,g,gpu) in list(active.items()):
                rc=proc.poll()
                if rc is None:continue
                stream.close();del active[pid]
                if rc or not done(g):
                    tail=Path(stream.name).read_text(errors="replace")[-16000:].lower()
                    oom="out of memory" in tail and ("cuda" in tail or "cudnn" in tail)
                    if oom and attempts.get(g,0)<4:
                        avoid[(g,gpu)]=time.time()+180
                        print("OOM_RETRY",g,gpu,stream.name,flush=True)
                    else:
                        fail.append((g,rc));print("FAIL",g,rc,stream.name,flush=True)
                else:print("PASS",g,flush=True)
            pending=[g for g in groups if not done(g) and g not in [v[2] for v in active.values()] and g not in [v[0] for v in fail]]
            if not pending and not active:
                if fail:raise RuntimeError(str(fail))
                print("ALL_PASS",len(groups),flush=True);return
            if pending and not fail:
                with RESOURCE_LOCK.open("a") as lk:
                    fcntl.flock(lk,fcntl.LOCK_EX)
                    shared=active_workers()
                    for pid,(_,_,_,gpu) in active.items():shared.setdefault(pid,dict(gpu=gpu,start=pid_start(pid)))
                    choices=eligible_gpus(snapshot(),shared,policy) if len(shared)<policy["shared_workers_limit"] else []
                    g=pending[0]
                    choices=[r for r in choices if avoid.get((g,r["gpu"]),0)<=time.time()]
                    if choices:
                        gpu=choices[0]["gpu"];s,i,z=g
                        attempts[g]=attempts.get(g,0)+1
                        stream=(OUT/"logs"/f"{s}_s{i}_seed{z}_attempt{attempts[g]}.log").open("a")
                        cmd=["nice","-n","10",sys.executable,"-u","-B","-m","experiments.bidir.run_ce_temporal_sensitivity",
                             "--student",s,"--subject",str(i),"--seed",str(z),"--gpu",str(gpu)]
                        proc=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                        active[proc.pid]=(proc,stream,g,gpu)
                        print("LAUNCH",g,gpu,proc.pid,flush=True)
            time.sleep(5)
if __name__=="__main__":main()
