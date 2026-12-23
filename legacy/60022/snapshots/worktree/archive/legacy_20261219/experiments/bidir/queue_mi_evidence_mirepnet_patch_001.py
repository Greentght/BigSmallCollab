"""Wait for native MIRepNet patch inputs and dispatch one worker under shared policy."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS",
          "VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[k]="1"
import fcntl,json,subprocess,sys,time
from pathlib import Path
from experiments.storage import RESULTS_ROOT
from experiments.bidir.queue_wcc_final import shared_workers,RESOURCE_LOCK
from experiments.bidir.gpu_dispatch import snapshot,settings,eligible_gpus
from experiments.bidir.queue_mi_evidence_interventions_001 import sha,atomic_json
ROOT=RESULTS_ROOT/"bidir/mi_evidence_interventions_001_3seed_v1/patches/mirepnet_s2_seed666"
def main():
    while not (ROOT/"inputs/fold_manifest.json").is_file():
        print("WAIT_PATCH_INPUT",flush=True);time.sleep(20)
    if (ROOT/"patch_manifest.json").is_file():
        print("PATCH_ALREADY_COMPLETE",flush=True);return
    policy=settings();avoid={};attempt=0
    with (ROOT/"queue.lock").open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while attempt<3:
            with RESOURCE_LOCK.open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                workers=shared_workers();records=snapshot()
                choices=[r for r in eligible_gpus(records,workers,policy) if avoid.get(r["gpu"],0)<=time.time()]
                if len(workers)<policy["shared_workers_limit"] and choices:
                    gpu=choices[0]["gpu"];attempt+=1
                    cmd=["nice","-n","10",sys.executable,"-u","-B","-m",
                         "experiments.bidir.run_mi_evidence_mirepnet_patch_001","--gpu",str(gpu)]
                    log=ROOT/("worker_attempt%d.log"%attempt)
                    stream=log.open("a")
                    proc=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
                    atomic_json(ROOT/("dispatch_attempt%d.json"%attempt),dict(gpu=gpu,pid=proc.pid,
                      shared_workers=len(workers),gpu_snapshot=records,policy=policy,command=cmd))
                else:proc=None
            if proc is None:
                time.sleep(15);continue
            print("PATCH_DISPATCH",attempt,gpu,proc.pid,flush=True)
            rc=proc.wait();stream.close()
            if rc==0 and (ROOT/"patch_manifest.json").is_file():
                print("PATCH_QUEUE_PASS",flush=True);return
            tail=log.read_text(errors="replace")[-8000:].lower()
            if "out of memory" in tail and ("cuda" in tail or "cudnn" in tail):
                avoid[gpu]=time.time()+180
                print("PATCH_OOM_RETRY",attempt,gpu,flush=True);continue
            raise RuntimeError("Patch failed, inspect "+str(log))
        raise RuntimeError("Patch CUDA retries exhausted")
if __name__=="__main__":main()
