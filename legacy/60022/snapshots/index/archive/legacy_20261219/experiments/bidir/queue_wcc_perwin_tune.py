"""Shared-GPU dispatch for independent WCC tuning."""
from experiments.bidir.wcc_perwin_tune import ROOT,jobs,valid,h
from experiments.bidir.queue_wcc_final import RESOURCE_LOCK,shared_workers,settings,snapshot,eligible_gpus
import fcntl
import os
import subprocess
import sys
import time

def main():
    if os.getpriority(os.PRIO_PROCESS,0)<10:
        raise RuntimeError("Use nice -n 10")
    policy=settings()
    identity=h.f.digest(h.read(ROOT/"manifest.json"))
    logs=ROOT/"logs"
    logs.mkdir(exist_ok=True,parents=True)
    RESOURCE_LOCK.parent.mkdir(parents=True,exist_ok=True)
    active={}
    failures=[]
    with (ROOT/"dispatch.lock").open("a") as dispatch:
        fcntl.flock(dispatch,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            for pid,proc in list(active.items()):
                if proc.poll() is not None:
                    if proc.returncode: failures.append((pid,proc.returncode))
                    del active[pid]
            remaining=[j for j in jobs() if not valid(j,identity)]
            print(dict(remaining=len(remaining),active=list(active),failures=failures),flush=True)
            if not active and (not remaining or failures):
                if remaining: raise RuntimeError(str(failures))
                return
            if remaining and not failures and len(active)<4:
                with RESOURCE_LOCK.open("a") as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    workers=shared_workers()
                    records=snapshot()
                    choices=eligible_gpus(records,workers,policy)
                    if len(workers)<policy["shared_workers_limit"] and choices:
                        gpu=choices[0]["gpu"]
                        stamp=str(time.time_ns())
                        with (logs/(stamp+".log")).open("x") as log:
                            proc=subprocess.Popen([sys.executable,"-B","-u","-m",
                                "experiments.bidir.run_wcc_perwin_tune","--gpu",str(gpu)],
                                stdout=log,stderr=subprocess.STDOUT)
                        active[proc.pid]=proc
                        h.f.write_json(logs/(stamp+".json"),dict(pid=proc.pid,gpu=gpu,
                            policy=policy,records=records,workers=len(workers),manifest=identity))
                        time.sleep(3)
                        continue
            time.sleep(8)
if __name__=="__main__":
    main()

