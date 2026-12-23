"""Resource-aware, resumable structure-control queue."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS"): os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import fcntl,subprocess,time,json
from pathlib import Path
from experiments.bidir.gpu_dispatch import eligible_gpus,settings,snapshot
from experiments.bidir.queue_wcc_final import shared_workers,PYTHON
from experiments.bidir.queue_utils import RESOURCE_LOCK
from experiments.bidir.run_mi_pretrained_structure_20261216 import ROOT,MODELS,sha
def complete(task):
    sub,seed=task;p=ROOT/f"s{sub}_seed{seed}"
    for m in MODELS:
        j=p/(m+".json");n=p/(m+".npz")
        if not j.exists() or not n.exists():return False
        if json.loads(j.read_text())["feature_sha256"]!=sha(n):raise ValueError("Corrupt "+str(n))
    return True
def main():
    ROOT.mkdir(parents=True,exist_ok=True);logs=ROOT/"logs";logs.mkdir(exist_ok=True)
    with (ROOT/"queue.lock").open("a") as lock:
      fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
      tasks=[(s,z) for s in range(1,10) for z in (666,667,668)]
      pending=[t for t in tasks if not complete(t)];active={};reserved={};fail=[]
      policy=settings()
      while pending or active:
        for pid,(proc,task,handle) in list(active.items()):
            rc=proc.poll()
            if rc is None:continue
            handle.close();del active[pid];del reserved[pid]
            if rc or not complete(task):fail.append((task,rc));print("FAILED",task,rc,flush=True)
            else:print("COMPLETE",task,flush=True)
        if fail and not active:raise RuntimeError(str(fail))
        pilot=(1,666)
        eligible=([pilot] if not complete(pilot) else pending)
        task=next((t for t in eligible if t in pending),None)
        if task and not fail and len(active)<3:
          with RESOURCE_LOCK.open("a") as lk:
            fcntl.flock(lk,fcntl.LOCK_EX)
            workers={**shared_workers(),**reserved}
            choices=eligible_gpus(snapshot(),workers,policy)
            if len(workers)<policy["shared_workers_limit"] and choices:
                gpu=int(choices[0]["gpu"])
                path=logs/f"s{task[0]}_seed{task[1]}.log";h=path.open("a")
                cmd=["nice","-n","10",PYTHON,"-B","-u","-m","experiments.bidir.run_mi_pretrained_structure_20261216","--subject",str(task[0]),"--seed",str(task[1]),"--gpu",str(gpu)]
                p=subprocess.Popen(cmd,stdout=h,stderr=subprocess.STDOUT)
                active[p.pid]=(p,task,h);reserved[p.pid]=dict(gpu=gpu);pending.remove(task)
                print("START",task,"gpu",gpu,"pid",p.pid,flush=True)
        if pending or active:time.sleep(10)
      print("ALL_COMPLETE",flush=True)
if __name__=="__main__":main()

