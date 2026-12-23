"""Supplemental dispatch under the shared GPU lock and per-job worker locks."""
from experiments.bidir.wcc_perwin_tune import ROOT,jobs,valid,h
from experiments.bidir.queue_wcc_final import RESOURCE_LOCK,shared_workers,settings,snapshot,eligible_gpus
import fcntl,os,subprocess,sys,time
def main():
    if os.getpriority(os.PRIO_PROCESS,0)<10: raise RuntimeError("Use nice")
    policy=settings()
    identity=h.f.digest(h.read(ROOT/"manifest.json"))
    active={}
    logs=ROOT/"logs"
    with (ROOT/"supplemental_dispatch.lock").open("a") as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            for pid,proc in list(active.items()):
                if proc.poll() is not None:
                    print("exit",pid,proc.returncode,flush=True)
                    del active[pid]
            remaining=sum(not valid(j,identity) for j in jobs())
            if not remaining and not active: return
            with RESOURCE_LOCK.open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                workers=shared_workers()
                own_workers=[v for v in workers.values() if "run_wcc_perwin_tune" in v["folder"]]
                choices=eligible_gpus(snapshot(),workers,policy)
                if remaining>len(own_workers) and len(workers)<policy["shared_workers_limit"] and choices:
                    gpu=choices[0]["gpu"]
                    stamp=str(time.time_ns())
                    with (logs/("supp_"+stamp+".log")).open("x") as log:
                        proc=subprocess.Popen([sys.executable,"-B","-u","-m",
                            "experiments.bidir.run_wcc_perwin_tune","--gpu",str(gpu)],
                            stdout=log,stderr=subprocess.STDOUT)
                    active[proc.pid]=proc
                    h.f.write_json(logs/("supp_"+stamp+".json"),dict(pid=proc.pid,gpu=gpu,
                        shared_workers=len(workers),own_workers=len(own_workers),
                        reservation="run_wcc_perwin_tune process visible; per-job flock before training",
                        policy=policy,manifest=identity))
                    print("dispatch",proc.pid,gpu,"shared",len(workers),flush=True)
                    time.sleep(3)
            time.sleep(8)
if __name__=="__main__": main()

