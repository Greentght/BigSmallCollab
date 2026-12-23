"""Recoverable LOSO controller, with shared GPU admission and host memory guard."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse,fcntl,json,subprocess,sys,time
from pathlib import Path
from experiments.bidir.queue_wcc_loso_p001 import jobs,base,done,ready,OUT,HERE
from experiments.bidir.gpu_dispatch import snapshot,settings,eligible_gpus
from experiments.bidir.queue_utils import RESOURCE_LOCK,pid_start
from experiments.bidir.queue_wcc_final_window_shuffle_all45 import active_workers

def live(pid):
    try:
        stat=Path(f"/proc/{pid}/stat").read_text()
        return stat.split(") ",1)[1][0]!="Z"
    except (FileNotFoundError,ProcessLookupError):return False

def discover():
    found={}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():continue
        try:
            args=(entry/"cmdline").read_bytes().decode().strip("\0").split("\0")
            if "experiments.bidir.run_wcc_loso_p001" not in args:continue
            def arg(k,default=None):return args[args.index(k)+1] if k in args else default
            kind=arg("--kind");t=arg("--teacher","cbramod") if kind in ("teacher","p") else None
            s=arg("--student","ifnet") if kind!="teacher" else None
            job=(kind,t,s,int(arg("--subject")),int(arg("--seed")))
            found[int(entry.name)]=(job,int(arg("--gpu")))
        except (OSError,ValueError,IndexError):continue
    return found

def available_mb():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):return int(line.split()[1])//1024
    raise RuntimeError("No MemAvailable")

def event(**fields):
    fields["time"]=time.time()
    with (OUT/"dispatch_events_v2.jsonl").open("a") as f:f.write(json.dumps(fields)+"\n")
    print(json.dumps(fields),flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--pilot",action="store_true")
    ap.add_argument("--workers",type=int,default=10)
    args=ap.parse_args()
    assert 1<=args.workers<=10
    (OUT/"logs").mkdir(parents=True,exist_ok=True)
    with (OUT/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        todo=jobs(args.pilot)
        if not args.pilot:assert all(done(j) for j in jobs(True)),"pilot incomplete"
        active={};attempts={};last_gpu={};last_fail={};owned={};policy=settings()
        history=OUT/"dispatch_events_v2.jsonl"
        if history.exists():
            for line in history.read_text().splitlines():
                e=json.loads(line);job=tuple(e.get("job",[]))
                if e.get("action")=="launch" and job:
                    attempts[job]=max(attempts.get(job,0),int(e.get("attempt",1)))
                    last_gpu[job]=int(e["gpu"])
                elif e.get("action")=="failed" and job:last_fail[job]=float(e["time"])
        while True:
            for pid,(job,gpu) in discover().items():
                if job in todo and pid not in active:active[pid]=(job,gpu)
            for pid,(job,gpu) in list(active.items()):
                proc=owned.get(pid)
                ended=proc.poll() is not None if proc else not live(pid)
                if not ended:continue
                rc=proc.returncode if proc else None
                active.pop(pid);owned.pop(pid,None)
                if done(job):event(action="complete",job=job,pid=pid,rc=rc)
                else:
                    event(action="failed",job=job,pid=pid,rc=rc)
                    last_fail[job]=time.time()
                    if attempts.get(job,0)>=3:raise RuntimeError(f"retries exhausted {job}")
            count=sum(done(j) for j in todo)
            state=dict(completed=count,total=len(todo),active={str(p):v for p,v in active.items()},time=time.time())
            tmp=OUT/"controller_v2.tmp";tmp.write_text(json.dumps(state));tmp.replace(OUT/"controller.json")
            if count==len(todo) and not active:break
            running={v[0] for v in active.values()}
            pending=[j for j in todo if not done(j) and j not in running and ready(j)
                     and time.time()-last_fail.get(j,0)>=180]
            if pending and len(active)<args.workers and available_mb()>12000:
                with RESOURCE_LOCK.open("a") as lk:
                    fcntl.flock(lk,fcntl.LOCK_EX)
                    shared=active_workers()
                    for pid,(_,gpu) in active.items():shared.setdefault(pid,dict(gpu=gpu,start=pid_start(pid)))
                    choices=eligible_gpus(snapshot(),shared,policy) if len(shared)<policy["shared_workers_limit"] else []
                    job=pending[0]
                    choices=[r for r in choices if r["gpu"]!=last_gpu.get(job)]
                    choices.sort(key=lambda r:(sum(v.get("gpu")==r["gpu"] for v in shared.values()),r["utilization_percent"],-r["free_mb"]))
                    if choices:
                        k,t,s,i,z=job;gpu=choices[0]["gpu"]
                        attempts[job]=attempts.get(job,0)+1
                        log=OUT/"logs"/f"{k}_{t or 'none'}_{s or 'none'}_s{i}_seed{z}.log"
                        with log.open("a") as fh:
                            cmd=["nice","-n","10",sys.executable,"-u","-B","-m","experiments.bidir.run_wcc_loso_p001",
                                 "--kind",k,"--subject",str(i),"--seed",str(z),"--gpu",str(gpu)]
                            if t:cmd+=["--teacher",t]
                            if s:cmd+=["--student",s]
                            proc=subprocess.Popen(cmd,cwd=HERE,stdout=fh,stderr=subprocess.STDOUT,start_new_session=True)
                        active[proc.pid]=(job,gpu);owned[proc.pid]=proc;last_gpu[job]=gpu
                        event(action="launch",job=job,gpu=gpu,pid=proc.pid,log=str(log),attempt=attempts[job])
            time.sleep(2)
        event(action="PILOT_PASS" if args.pilot else "ALL_PASS",completed=count)
if __name__=="__main__":main()
