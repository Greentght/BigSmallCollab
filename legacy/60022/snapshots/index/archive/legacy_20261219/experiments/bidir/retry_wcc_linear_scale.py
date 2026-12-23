"""Expedite a queued retry without changing the frozen training identity."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import fcntl,subprocess,time
from experiments.bidir import wcc_linear_scale_outer as p
from experiments.bidir.gpu_dispatch import eligible_gpus,settings,snapshot
from experiments.bidir.queue_utils import RESOURCE_LOCK
from experiments.bidir.queue_wcc_linear_scale_outer import shared_workers
def main():
    if os.getpriority(os.PRIO_PROCESS,0)<10:raise RuntimeError("nice required")
    i=4;job=p.jobs()[i];identity=p.f.digest(p.read(p.ROOT/"manifest.json"))
    policy=dict(settings(),min_free_gpu_mb=12288)
    while not p.valid(job,identity):
        with RESOURCE_LOCK.open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            current=shared_workers()
            choices=[r for r in eligible_gpus(snapshot(),current,policy) if r["free_mb"]>=12288 and
                not any(v["gpu"]==r["gpu"] and v["folder"]==str(p.ROOT) for v in current.values())]
            if len(current)<10 and choices:
                gpu=choices[0]["gpu"]
                cmd=["nice","-n","10","/home/lixinli/anaconda3/envs/labram/bin/python","-B","-u","-m",
                     "experiments.bidir.wcc_linear_scale_outer","--folder",str(p.ROOT),"--gpu",str(gpu),"--worker",str(i)]
                with (p.ROOT/"logs/retry_0004.log").open("a") as log:
                    proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
                time.sleep(3)
                break
        time.sleep(10)
    else:return
    code=proc.wait()
    if code or not p.valid(job,identity):raise RuntimeError("retry failed")
    print("verified",i,job,flush=True)
if __name__=="__main__":main()

