"""Dispatch deterministic MI sweep with two independent teacher replay probes."""
from experiments.bidir import wcc_mi_perwin_sweep_v2b as a
from experiments.bidir.queue_wcc_final import RESOURCE_LOCK,shared_workers,settings,snapshot,eligible_gpus
import fcntl,os,subprocess,sys,time

def main():
    if os.getpriority(os.PRIO_PROCESS,0)<10: raise RuntimeError("Launch with nice")
    policy=settings()
    *_,doc=a.context()
    a.h.check(a.h.read(a.ROOT/"manifest.json")==doc,"Manifest changed")
    identity=a.h.f.digest(doc); jobs=a.v1.jobs()
    pending=[i for i,j in enumerate(jobs) if not a.valid(j,identity)]
    logs=a.ROOT/"logs"; logs.mkdir(parents=True,exist_ok=True)
    active={}; failures=[]; retries={}
    probe_gpu=None
    with (a.ROOT/"dispatch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for number in (1,2):
            file=a.ROOT/f"probe_{number}.json"
            if file.exists(): continue
            while True:
                with RESOURCE_LOCK.open("a") as rl:
                    fcntl.flock(rl,fcntl.LOCK_EX)
                    workers=shared_workers(); stats=snapshot()
                    choices=eligible_gpus(stats,workers,policy,preferred_gpu=probe_gpu)
                    if len(workers)<policy["shared_workers_limit"] and choices:
                        gpu=choices[0]["gpu"]; probe_gpu=gpu
                        log=logs/f"probe_{number}_{time.time_ns()}.log"
                        with log.open("x") as out:
                            proc=subprocess.Popen([sys.executable,"-B","-u","-m",
                                "experiments.bidir.wcc_mi_perwin_sweep_v2b","--folder",str(a.ROOT),
                                "--gpu",str(gpu),"--worker","7","--probe",str(number)],
                                stdout=out,stderr=subprocess.STDOUT)
                        time.sleep(3)
                        break
                time.sleep(8)
            rc=proc.wait()
            if rc or not file.exists(): raise RuntimeError(f"Probe {number} failed: {log}")
        p1=a.h.read(a.ROOT/"probe_1.json"); p2=a.h.read(a.ROOT/"probe_2.json")
        a.h.check(p1["identity"]==p2["identity"]==identity and p1["job"]==p2["job"],"Probe identity")
        for key in ("final_rng_sha","orders_sha","source","train_uid_sha","val_uid_sha"):
            a.h.check(p1["audit"][key]==p2["audit"][key],"Probe mismatch "+key)
        for key in ("target_sha256","initial_model_sha256","probe_initial_sha"):
            a.h.check(p1["audit"]["trace"][key]==p2["audit"]["trace"][key],"Probe mismatch "+key)
        print("Independent teacher replay probes match",flush=True)
        while pending or active:
            for pid,(proc,index,log) in list(active.items()):
                if proc.poll() is None: continue
                del active[pid]
                if proc.returncode or not a.valid(jobs[index],identity):
                    tail=log.read_text(errors="replace")[-4000:]
                    if "out of memory" in tail.lower() and retries.get(index,0)<3:
                        retries[index]=retries.get(index,0)+1; pending.append(index)
                    else: failures.append(dict(index=index,log=str(log),code=proc.returncode,tail=tail))
            complete=sum(a.valid(j,identity) for j in jobs)
            a.h.f.write_json(a.ROOT/"queue.json",dict(complete=complete,total=len(jobs),
                pending=len(pending),active=list(active),failures=failures,updated=time.time()))
            print("complete",complete,"active",list(active),"failures",len(failures),flush=True)
            if failures and not active: raise RuntimeError(str(failures))
            if pending and not failures:
                with RESOURCE_LOCK.open("a") as rl:
                    fcntl.flock(rl,fcntl.LOCK_EX)
                    workers=shared_workers(); stats=snapshot(); choices=eligible_gpus(stats,workers,policy)
                    if len(workers)<policy["shared_workers_limit"] and choices:
                        gpu=choices[0]["gpu"]; index=pending.pop(0)
                        log=logs/f"job_{index:03d}_{time.time_ns()}.log"
                        with log.open("x") as out:
                            proc=subprocess.Popen([sys.executable,"-B","-u","-m",
                                "experiments.bidir.wcc_mi_perwin_sweep_v2b","--folder",str(a.ROOT),
                                "--gpu",str(gpu),"--worker",str(index)],stdout=out,stderr=subprocess.STDOUT)
                        active[proc.pid]=(proc,index,log)
                        a.h.f.write_json(log.with_suffix(".json"),dict(index=index,gpu=gpu,pid=proc.pid,
                            policy=policy,shared_workers=len(workers),snapshot=stats,identity=identity))
                        time.sleep(3)
                        continue
            time.sleep(8)
if __name__=="__main__": main()

