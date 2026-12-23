"""Shared-resource dispatch for frozen teacher inference."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import fcntl,subprocess,time
from pathlib import Path
from experiments.bidir.gpu_dispatch import eligible_gpus,settings,snapshot
from experiments.bidir.queue_wcc_final import shared_workers
from experiments.bidir.queue_utils import RESOURCE_LOCK
from experiments.bidir.mi_structure_probes_20261216 import BASE
def main():
    root=BASE/"mi_frozen_pair_generalization_20261217";root.mkdir(parents=True,exist_ok=True)
    with (root/"dispatch.lock").open("a") as lk:
      fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
      pending=["labram","universal_brain"];active={};reserved={};failed=[]
      while pending or active:
        for pid,(proc,m,h) in list(active.items()):
            rc=proc.poll()
            if rc is None:continue
            h.close();del active[pid];del reserved[pid]
            if rc:failed.append((m,rc))
            print("FINISHED",m,rc,flush=True)
        if pending and len(active)<2:
          with RESOURCE_LOCK.open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            workers={**shared_workers(),**reserved};opts=eligible_gpus(snapshot(),workers,settings())
            if len(workers)<settings()["shared_workers_limit"] and opts:
                m=pending.pop(0);gpu=int(opts[0]["gpu"])
                h=(root/(m+".log")).open("w")
                py="/home/lixinli/anaconda3/envs/"+m+"/bin/python"
                proc=subprocess.Popen(["nice","-n","10",py,"-B","-u","-m","experiments.bidir.run_mi_frozen_pair_extract_20261217","--model",m,"--gpu",str(gpu)],stdout=h,stderr=subprocess.STDOUT)
                active[proc.pid]=(proc,m,h);reserved[proc.pid]=dict(gpu=gpu)
                print("START",m,gpu,proc.pid,flush=True)
                time.sleep(10)
        if pending or active:time.sleep(10)
      if failed:raise RuntimeError(str(failed))
      print("ALL_COMPLETE",flush=True)
if __name__=="__main__":main()

