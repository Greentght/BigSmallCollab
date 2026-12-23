"""Shared GPU dispatch for the MI-only WCC sweep."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import fcntl,subprocess,sys,time,ast,json
from experiments.bidir import wcc_mi_perwin_sweep as a
from experiments.bidir.queue_wcc_final import RESOURCE_LOCK,shared_workers,settings,snapshot,eligible_gpus
def original_gpu_map():
    found={}
    for log in (a.old.ROOT/"logs").glob("*.log"):
        meta=log.with_suffix(".json")
        if not meta.exists(): continue
        try: gpu=json.loads(meta.read_text())["gpu"]
        except (KeyError,ValueError): continue
        for line in log.read_text(errors="replace").splitlines():
            if not line.startswith("done "): continue
            try: job=ast.literal_eval(line[5:])
            except (ValueError,SyntaxError): continue
            if job[0]==a.DS: found[job]=gpu
    if set(found)!=set(a.jobs()): raise RuntimeError("Incomplete original GPU map")
    return found
def main():
    if os.getpriority(os.PRIO_PROCESS,0)<10: raise RuntimeError("Launch with nice")
    policy=settings()
    *_,doc=a.context()
    a.h.check(a.h.read(a.ROOT/"manifest.json")==doc,"Manifest changed")
    identity=a.h.f.digest(doc)
    jobs=a.jobs()
    original_gpu=original_gpu_map()
    a.h.f.write_json(a.ROOT/"original_gpu_map.json",[dict(job=list(j),gpu=original_gpu[j]) for j in jobs])
    pending=[i for i,j in enumerate(jobs) if not a.valid(j,identity)]
    logs=a.ROOT/"logs"; logs.mkdir(exist_ok=True,parents=True)
    active={}; failures=[]; retries={}
    with (a.ROOT/"dispatch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while pending or active:
            for pid,(proc,batch,log) in list(active.items()):
                if proc.poll() is None: continue
                del active[pid]
                left=[i for i in batch if not a.valid(jobs[i],identity)]
                if proc.returncode or left:
                    tail=log.read_text(errors="replace")[-4000:]
                    if left and "out of memory" in tail.lower() and all(retries.get(i,0)<3 for i in left):
                        for i in left: retries[i]=retries.get(i,0)+1
                        pending.extend(left)
                        print("retry CUDA OOM",left,flush=True)
                    elif left and "Teacher target replay mismatch" in tail and all(retries.get(i,0)<2 for i in left):
                        for i in left: retries[i]=retries.get(i,0)+1
                        pending.extend(left)
                        print("retry exact teacher replay in fresh process",left,flush=True)
                    else:
                        failures.append(dict(pid=pid,code=proc.returncode,remaining=left,log=str(log),tail=tail))
            complete=sum(a.valid(j,identity) for j in jobs)
            a.h.f.write_json(a.ROOT/"queue.json",dict(complete=complete,total=len(jobs),
                pending=len(pending),active=list(active),failures=failures,updated=time.time()))
            print("complete",complete,"active",list(active),"failures",len(failures),flush=True)
            if failures and not active: raise RuntimeError(str(failures))
            if pending and not failures:
                with RESOURCE_LOCK.open("a") as rl:
                    fcntl.flock(rl,fcntl.LOCK_EX)
                    workers=shared_workers()
                    stats=snapshot()
                    choices=eligible_gpus(stats,workers,policy)
                    eligible={v["gpu"] for v in choices}
                    index=next((i for i in pending if original_gpu[jobs[i]] in eligible),None)
                    if len(workers)<policy["shared_workers_limit"] and index is not None:
                        gpu=original_gpu[jobs[index]]
                        batch=[index]; pending.remove(index)
                        log=logs/("batch_%03d_%d.log"%(batch[0],time.time_ns()))
                        cmd=[sys.executable,"-B","-u","-m","experiments.bidir.wcc_mi_perwin_sweep",
                             "--folder",str(a.ROOT),"--gpu",str(gpu),"--worker",*map(str,batch)]
                        with log.open("x") as out:
                            proc=subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT)
                        active[proc.pid]=(proc,batch,log)
                        a.h.f.write_json(log.with_suffix(".json"),dict(batch=batch,pid=proc.pid,gpu=gpu,
                            policy=policy,shared_workers=len(workers),snapshot=stats,identity=identity))
                        time.sleep(3)
                        continue
            time.sleep(8)
if __name__=="__main__": main()

