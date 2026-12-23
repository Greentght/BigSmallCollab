"""Resumable shared-resource dispatcher for the fixed MI-001 mutual experiment."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"): os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse,fcntl,gc,json,random,subprocess,sys,time,traceback
from pathlib import Path
from experiments.storage import RESULTS_ROOT,require_external_output
from experiments.bidir.gpu_dispatch import eligible_gpus,settings,snapshot
from experiments.bidir.queue_utils import RESOURCE_LOCK,pid_start
from experiments.bidir.queue_wcc_final import shared_workers
ROOT=require_external_output(RESULTS_ROOT/"bidir"/"mi001_csp_mutual_43_101_v1")
PYTHON="/home/lixinli/anaconda3/envs/cbramod/bin/python"
BIG=("mirepnet","cbramod","neurogpt")
SMALL=("ifnet","eegnet","adfcnn")
MODELS=BIG+SMALL

def jobs():
    b=[dict(arm="B",subject=s,seed=z,model=n) for s in range(1,10) for z in (666,667,668) for n in MODELS]
    pairs=[dict(arm=a,subject=s,seed=z,big=b,small=t) for s in range(1,10)
           for z in (666,667,668) for b in BIG for t in SMALL for a in ("C","D","E","F")]
    return b+pairs
def key(j): return json.dumps(j,sort_keys=True,separators=(",",":"))
def pilot(j):
    return j["subject"]==1 and j["seed"]==666 and (j["arm"] in ("A","B") or
        (j.get("big")==BIG[0] and j.get("small")==SMALL[0]))
def deps(j):
    if j["arm"]=="B": return []
    return [key(dict(arm="B",subject=j["subject"],seed=j["seed"],model=n)) for n in (j["big"],j["small"])]
def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(obj,sort_keys=True)+"\n");tmp.replace(path)
def worker(gpu):
    import numpy as np
    import torch
    from experiments.bidir import mi001_csp_mutual_train as p
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1: torch.set_num_interop_threads(1)
    torch.cuda.set_device(gpu)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    if torch.__version__!="2.1.0+cu118": raise RuntimeError("Unexpected Torch version")
    device=torch.device("cuda:"+str(gpu))
    for line in sys.stdin:
        msg=json.loads(line);job=msg["job"];signal=ROOT/"signals"/(msg["token"]+".json")
        try:
            seed=int(job["seed"])
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed(seed)
            p.run_job(job,device)
            torch.cuda.synchronize(device)
            gc.collect();torch.cuda.empty_cache()
            if not p.valid(job): raise RuntimeError("Output failed identity validation")
            write(signal,dict(ok=True,job=job,pid=os.getpid()))
            print("DONE",key(job),flush=True)
        except BaseException:
            err=traceback.format_exc()
            write(signal,dict(ok=False,job=job,pid=os.getpid(),error=err))
            print(err,flush=True)
            raise
def dispatch(limit):
    from experiments.bidir import mi001_csp_mutual_train as p
    ROOT.mkdir(parents=True,exist_ok=True)
    logs=ROOT/"logs";logs.mkdir(exist_ok=True)
    RESOURCE_LOCK.parent.mkdir(parents=True,exist_ok=True)
    policy=dict(settings(),min_free_gpu_mb=8192)
    tasks=list(p.parity_jobs())+list(p.jobs())
    if len({key(j) for j in tasks})!=len(tasks): raise ValueError("Duplicate jobs")
    with (ROOT/"dispatch.lock").open("a") as lock:
      fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
      while any(w["folder"]==str(ROOT) for w in shared_workers().values()):
        print("Waiting for prior own workers",flush=True);time.sleep(10)
      completed={key(j) for j in tasks if p.valid(j)}
      workers={};attempts={};failures=[];cooldown={}
      pilotkeys={key(j) for j in tasks if pilot(j)}
      paritykeys={key(j) for j in p.parity_jobs()}
      while len(completed)<len(tasks):
        for pid,w in list(workers.items()):
          proc=w["proc"];token=w.get("token")
          if token:
            sig=ROOT/"signals"/(token+".json")
            if sig.exists():
              result=json.loads(sig.read_text());job=w["job"];k=key(job)
              w.pop("token");w.pop("job")
              if result["ok"] and p.valid(job):
                completed.add(k);print("OK",k,flush=True)
              else:
                err=result.get("error","invalid completion")
                if any(x in err.lower() for x in ("out of memory","cuda initialization","cudaerrorinitializationerror","cuda error","cublas_status","cudnn_status","device unavailable","gpu has fallen off")):
                  cooldown[w["gpu"]]=time.time()+min(600,60*max(1,attempts[k]))
                  print("RESOURCE RETRY",k,attempts[k],"gpu",w["gpu"],"until",cooldown[w["gpu"]],flush=True)
                else: failures.append(dict(job=job,error=err,log=w["log"]))
                proc.wait(timeout=30);del workers[pid];continue
            elif proc.poll() is not None:
              failures.append(dict(job=w["job"],error="worker exited without status",log=w["log"]))
              del workers[pid];continue
          if proc.poll() is not None:
            del workers[pid]
        gate=pilotkeys<=completed
        if failures and not any(w.get("token") for w in workers.values()):
          write(logs/"failures.json",failures)
          raise RuntimeError("Worker failure; see logs/failures.json")
        inflight={key(w["job"]) for w in workers.values() if w.get("token")}
        ready=[j for j in tasks if key(j) not in completed|inflight and
               (gate or key(j) in pilotkeys) and (paritykeys<=completed or key(j) in paritykeys) and (j["arm"]=="A" or set(deps(j))<=completed)]
        launched=False
        if ready and not failures:
          with RESOURCE_LOCK.open("a") as resource:
            fcntl.flock(resource,fcntl.LOCK_EX)
            existing={**shared_workers()}
            for pid,w in workers.items():
              existing.setdefault(pid,dict(gpu=w["gpu"],folder=str(ROOT),start=pid_start(pid)))
            try: records=snapshot()
            except (subprocess.TimeoutExpired,subprocess.CalledProcessError,OSError) as e:
              print("GPU query retry",repr(e),flush=True);records=[]
            choices=[g for g in eligible_gpus(records,existing,policy) if cooldown.get(g["gpu"],0)<=time.time()]
            try:
              mem={v.split(":")[0]:int(v.split()[1]) for v in Path("/proc/meminfo").read_text().splitlines() if ":" in v}
              if mem["MemAvailable"]<8192*1024: choices=[];print("Host memory guard",flush=True)
            except (OSError,ValueError,KeyError) as e:
              choices=[];print("Host memory query retry",repr(e),flush=True)
            allowed={r["gpu"] for r in choices}
            idle=[w for w in workers.values() if not w.get("token") and w["gpu"] in allowed]
            target=idle[0] if idle else None
            if target is None and len(existing)<10 and len(workers)<limit and choices:
              gpu=choices[0]["gpu"];log=logs/("worker_"+str(time.time_ns())+".log")
              cmd=["nice","-n","10",PYTHON,"-B","-u","-m","experiments.bidir.queue_mi001_csp_mutual",
                   "--serve","--folder",str(ROOT),"--gpu",str(gpu)]
              with log.open("x") as stream:
                proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=stream,stderr=subprocess.STDOUT,text=True,bufsize=1)
              target=dict(proc=proc,gpu=gpu,log=str(log));workers[proc.pid]=target
            if target:
              job=ready[0];k=key(job);token=str(time.time_ns())+"_"+str(target["proc"].pid)
              attempts[k]=attempts.get(k,0)+1
              target.update(token=token,job=job)
              target["proc"].stdin.write(json.dumps(dict(job=job,token=token))+"\n")
              target["proc"].stdin.flush()
              print("DISPATCH",k,"gpu",target["gpu"],"pid",target["proc"].pid,flush=True)
              launched=True
        write(logs/"queue.json",dict(complete=len(completed),expected=len(tasks),pilot_passed=gate,
              active=[w["job"] for w in workers.values() if w.get("token")],failures=failures,gpu_cooldown=cooldown,updated=time.time()))
        if not launched: time.sleep(5)
        else: time.sleep(2)
      for w in workers.values():
        w["proc"].stdin.close();w["proc"].wait(timeout=60)
      write(logs/"queue.json",dict(complete=len(completed),expected=len(tasks),pilot_passed=True,active=[],failures=[],updated=time.time()))
      print("COMPLETE",len(completed),flush=True)
      subprocess.run([PYTHON,"-B","-u","-m","experiments.bidir.report_mi001_csp_mutual"],check=True)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--serve",action="store_true");ap.add_argument("--folder",default=str(ROOT))
    ap.add_argument("--gpu",type=int);ap.add_argument("--workers",type=int,default=10)
    a=ap.parse_args()
    if os.getpriority(os.PRIO_PROCESS,0)<10 or Path(a.folder)!=ROOT or not 1<=a.workers<=10: raise ValueError("Invalid runtime")
    if a.serve: worker(a.gpu)
    else: dispatch(a.workers)
if __name__=="__main__": main()

