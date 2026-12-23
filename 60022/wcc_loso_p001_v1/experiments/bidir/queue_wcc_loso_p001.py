"""Resource-aware, resumable LOSO P queue. Pilot is a complete held-out fold."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse,fcntl,json,subprocess,sys,time
from pathlib import Path
from experiments.bidir.run_wcc_loso_p001 import OUT,CACHE,T,S
from experiments.bidir.gpu_dispatch import snapshot,settings,eligible_gpus
from experiments.bidir.queue_utils import RESOURCE_LOCK,pid_start
from experiments.bidir.queue_wcc_final_window_shuffle_all45 import active_workers
HERE=Path(__file__).resolve().parents[2]

def jobs(pilot):
    out=[]
    for seed in (666,667,668):
        for subject in range(9):
            if pilot and (seed!=666 or subject!=0):continue
            out.extend(("teacher",t,None,subject,seed) for t in T)
            out.extend(("ce",None,s,subject,seed) for s in S)
            out.extend(("p",t,s,subject,seed) for t in T for s in S)
    return out

def base(job):
    k,t,s,i,z=job
    if k=="teacher":return OUT/"teachers"/t/f"s{i}_seed{z}"
    return OUT/k/(s if k=="ce" else t+"_"+s)/f"s{i}_seed{z}"

def done(job):
    b=base(job)
    return b.with_suffix(".json").exists() and b.with_suffix(".npz").exists()

def ready(job):
    k,t,s,i,z=job
    return k!="p" or done(("teacher",t,None,i,z))

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--pilot",action="store_true");args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);(OUT/"logs").mkdir(exist_ok=True)
    with (OUT/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not args.pilot: assert all(done(j) for j in jobs(True)),"pilot incomplete"
        todo=jobs(args.pilot);active={};policy=settings()
        while True:
            for pid,v in list(active.items()):
                proc,job,fh=v
                rc=proc.poll()
                if rc is None:continue
                fh.close();del active[pid]
                if rc!=0:raise RuntimeError(f"worker failed {job} rc={rc}; see logs")
                assert done(job),job
            complete=sum(done(j) for j in todo)
            state=dict(completed=complete,total=len(todo),active={str(pid):v[1] for pid,v in active.items()},time=time.time())
            temp=OUT/"controller.tmp";temp.write_text(json.dumps(state));temp.replace(OUT/"controller.json")
            if complete==len(todo) and not active:break
            running={v[1] for v in active.values()}
            pending=[j for j in todo if not done(j) and j not in running and ready(j)]
            if pending and len(active)<3:
                with RESOURCE_LOCK.open("a") as lk:
                    fcntl.flock(lk,fcntl.LOCK_EX)
                    shared={**active_workers(),**{pid:dict(gpu=v[1][5],start=pid_start(pid)) for pid,v in []}}
                    # The shared worker scanner includes subprocesses already running.
                    for pid,v in active.items():shared.setdefault(pid,dict(gpu=v[0].gpu_id,start=pid_start(pid)))
                    choices=eligible_gpus(snapshot(),shared,policy) if len(shared)<policy["shared_workers_limit"] else []
                    if choices:
                        choices.sort(key=lambda r:(sum(v.get("gpu")==r["gpu"] for v in shared.values()),r["utilization_percent"],-r["free_mb"]))
                        gpu=choices[0]["gpu"];job=pending[0];k,t,s,i,z=job
                        log=OUT/"logs"/f"{k}_{t or 'none'}_{s or 'none'}_s{i}_seed{z}.log"
                        fh=log.open("a")
                        cmd=["nice","-n","10",sys.executable,"-u","-B","-m","experiments.bidir.run_wcc_loso_p001",
                             "--kind",k,"--subject",str(i),"--seed",str(z),"--gpu",str(gpu)]
                        if t:cmd+=["--teacher",t]
                        if s:cmd+=["--student",s]
                        proc=subprocess.Popen(cmd,cwd=HERE,stdout=fh,stderr=subprocess.STDOUT,start_new_session=True)
                        proc.gpu_id=gpu
                        active[proc.pid]=(proc,job,fh)
                        print("LAUNCH",job,"gpu",gpu,"pid",proc.pid,"log",log,flush=True)
            time.sleep(2)
        print("PILOT_PASS" if args.pilot else "ALL_PASS",flush=True)
if __name__=="__main__":main()
