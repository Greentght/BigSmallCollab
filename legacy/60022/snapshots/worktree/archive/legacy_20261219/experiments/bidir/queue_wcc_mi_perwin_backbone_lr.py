"""Shared-resource dispatcher for the final MI backbone-rate sweep."""
from experiments.bidir import wcc_mi_perwin_backbone_lr as a
from experiments.bidir.queue_wcc_final import RESOURCE_LOCK,shared_workers,settings,snapshot,eligible_gpus
import fcntl,os,subprocess,sys,time

def source_devices():
    found={}
    for meta in (a.base.ROOT/"logs").glob("job_*.json"):
        rec=a.h.read(meta)
        log=meta.with_suffix(".log")
        if log.exists() and any(line.startswith("done ") for line in log.read_text(errors="replace").splitlines()):
            found[rec["index"]]=rec["gpu"]
    a.h.check(set(found)==set(range(27)),"Missing V2b device provenance")
    return found
def main():
    if os.getpriority(os.PRIO_PROCESS,0)<10: raise RuntimeError("Launch with nice")
    policy=settings(); _,doc=a.context()
    a.h.check(a.h.read(a.ROOT/"manifest.json")==doc,"Manifest drift")
    identity=a.h.f.digest(doc); jobs=a.base.v1.jobs(); devices=source_devices()
    pending=[i for i,j in enumerate(jobs) if not a.valid(j,identity)]
    logs=a.ROOT/"logs"; logs.mkdir(exist_ok=True,parents=True)
    active={}; failures=[]; retries={}
    with (a.ROOT/"dispatch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while pending or active:
            for pid,(proc,i,log) in list(active.items()):
                if proc.poll() is None: continue
                del active[pid]
                if proc.returncode or not a.valid(jobs[i],identity):
                    tail=log.read_text(errors="replace")[-4000:]
                    if ("out of memory" in tail.lower() or "V2b teacher" in tail) and retries.get(i,0)<3:
                        retries[i]=retries.get(i,0)+1; pending.append(i)
                    else: failures.append(dict(index=i,code=proc.returncode,log=str(log),tail=tail))
            complete=sum(a.valid(j,identity) for j in jobs)
            a.h.f.write_json(a.ROOT/"queue.json",dict(complete=complete,total=len(jobs),
                pending=len(pending),active=list(active),failures=failures,updated=time.time()))
            print("complete",complete,"active",list(active),"failures",len(failures),flush=True)
            if failures and not active: raise RuntimeError(str(failures))
            if pending and not failures:
                with RESOURCE_LOCK.open("a") as rl:
                    fcntl.flock(rl,fcntl.LOCK_EX)
                    workers=shared_workers(); stats=snapshot(); choices=eligible_gpus(stats,workers,policy)
                    available={v["gpu"] for v in choices}
                    i=next((j for j in pending if devices[j] in available),None)
                    if i is not None:
                        gpu=devices[i]
                    else:
                        i=next((j for j in pending if retries.get(j,0)==0),None)
                        gpu=choices[0]["gpu"] if choices else None
                    if len(workers)<policy["shared_workers_limit"] and i is not None and gpu is not None:
                        pending.remove(i)
                        log=logs/f"job_{i:03d}_{time.time_ns()}.log"
                        with log.open("x") as out:
                            proc=subprocess.Popen([sys.executable,"-B","-u","-m",
                                "experiments.bidir.wcc_mi_perwin_backbone_lr","--folder",str(a.ROOT),
                                "--gpu",str(gpu),"--worker",str(i)],stdout=out,stderr=subprocess.STDOUT)
                        active[proc.pid]=(proc,i,log)
                        a.h.f.write_json(log.with_suffix(".json"),dict(index=i,gpu=gpu,pid=proc.pid,
                            policy=policy,shared_workers=len(workers),snapshot=stats,identity=identity))
                        time.sleep(3)
                        continue
            time.sleep(8)
if __name__=="__main__": main()

