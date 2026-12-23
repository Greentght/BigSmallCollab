"""Run the optional gradient replay only after the formal queue succeeds."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import fcntl,subprocess,sys,time
from experiments.bidir.run_mi_two_head_backbone_20261217 import ROOT
from experiments.bidir.gpu_dispatch import eligible_gpus,settings,snapshot
from experiments.bidir.queue_wcc_final import shared_workers,RESOURCE_LOCK
def main():
    status=ROOT.parent/"mi_two_head_retry2_status.log"
    while not status.exists():time.sleep(20)
    if status.read_text().strip()!="EXIT:0":raise RuntimeError("Formal queue did not finish successfully")
    while True:
      with RESOURCE_LOCK.open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        workers=shared_workers();opts=eligible_gpus(snapshot(),workers,settings())
        if len(workers)<settings()["shared_workers_limit"] and opts:
            gpu=int(opts[0]["gpu"])
            proc=subprocess.Popen(["nice","-n","10",sys.executable,"-B","-u","-m","experiments.bidir.run_mi_two_head_gradient_replay_20261217","--gpu",str(gpu)])
            print("START_REPLAY",gpu,proc.pid,flush=True)
            break
      time.sleep(10)
    rc=proc.wait()
    if rc:raise RuntimeError(f"Gradient replay failed: {rc}")
    print("REPLAY_QUEUE_COMPLETE",flush=True)
if __name__=="__main__":main()

