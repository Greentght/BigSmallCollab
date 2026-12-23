import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import fcntl,subprocess,time
from experiments.bidir.gpu_dispatch import eligible_gpus,settings,snapshot
from experiments.bidir.queue_wcc_final import shared_workers,PYTHON
from experiments.bidir.queue_utils import RESOURCE_LOCK
def main():
    while True:
        with RESOURCE_LOCK.open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            active=shared_workers(); choices=eligible_gpus(snapshot(),active,settings())
            if len(active)<settings()["shared_workers_limit"] and choices:
                gpu=int(choices[0]["gpu"])
                proc=subprocess.Popen(["nice","-n","10",PYTHON,"-B","-u","-m","experiments.bidir.run_mi_pretrained_gradient_audit_20261216","--gpu",str(gpu)])
                print("AUDIT_START",gpu,proc.pid,flush=True)
                break
        time.sleep(15)
    rc=proc.wait()
    if rc:raise RuntimeError(f"Audit failed {rc}")
if __name__=="__main__":main()

