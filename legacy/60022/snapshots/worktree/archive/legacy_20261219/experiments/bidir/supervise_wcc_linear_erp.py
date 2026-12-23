"""Resource-only supervisor for the frozen C grid queue."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import fcntl,json,time
from experiments.bidir import queue_wcc_linear_erp_mirepnet_v4 as q

original=q.eligible_gpus
def conservative(records,active,policy):
    choices=original(records,active,policy)
    return [r for r in choices if r["free_mb"]>=12288 and
        not any(v["gpu"]==r["gpu"] and v["folder"]==str(q.p.ROOT) for v in active.values())]

def main():
    if os.getpriority(os.PRIO_PROCESS,0)<10: raise RuntimeError("nice >=10 required")
    q.eligible_gpus=conservative
    root=q.p.ROOT
    while True:
        with (root/"dispatch.lock").open("a") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except BlockingIOError: pass
        time.sleep(30)
    for attempt in range(1,6):
        try:
            print("[SUPERVISOR] attempt",attempt,"free >= 12 GiB; one own worker per GPU",flush=True)
            q.dispatch(4)
            return
        except RuntimeError as exc:
            fail=root/"logs/failures.json"
            if not fail.exists(): raise
            records=json.loads(fail.read_text())
            if not records or not all("out of memory" in r["tail"].lower() for r in records): raise
            print("[RESOURCE OOM] retry",attempt,repr(exc),flush=True)
            if attempt==5: raise
            time.sleep(30)
if __name__=="__main__": main()

