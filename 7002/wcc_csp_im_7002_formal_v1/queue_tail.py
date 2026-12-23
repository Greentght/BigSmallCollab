import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS",
          "VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import fcntl,json,subprocess,sys,time
from pathlib import Path
from experiments.bidir import wcc_final_protocol as p
from experiments.bidir.run_wcc_csp_im_v1 import ROOT,ARMS,folder,valid,REF
from experiments.bidir.queue_wcc_final_window_shuffle_all45 import active_workers
from experiments.bidir.queue_utils import RESOURCE_LOCK,pid_start
from experiments.bidir.gpu_dispatch import snapshot,settings,eligible_gpus

HERE=Path(os.environ["WCC_CSP_IM_SOURCE"]).resolve()
MIG=Path("/data/llx/BigSmallcollab/migrations/wcc_csp_im_7002_formal_v1")
FRONTIER=MIG/"60022_min_pending_index.txt"
PAUSE=ROOT/"PAUSE_DISPATCH"
EXCLUDED={315,336,351,375,399}
ALLOWED_GPUS={3,6}
LOCAL_LIMIT=2
MARGIN=20

def write(path,obj):
    p.f.write_json(path,obj)

def read(path):
    return p.read(path)

def specs(g):
    return [p.job(g["teacher"]+"_"+s,g["dataset"],subject=g["subject"],seed=g["seed"]) for s in p.STUDENTS]

def complete(g):
    return all(valid(sp,a) for sp in specs(g) for a in ARMS)

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/"logs").mkdir(exist_ok=True)
    with (ROOT/"controller.lock").open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        groups=p.all_teacher_groups()
        assert len(groups)==423
        selected=[i for i in range(422,314,-1) if i not in EXCLUDED]
        assert len(selected)==103 and selected[0]==422 and selected[-1]==316
        for i in selected:
            g=groups[i]
            assert g["teacher"] in p.TEACHERS and g["dataset"] in p.DATASETS
            assert g["seed"] in p.SEEDS
        policy=settings()
        assert policy["shared_workers_limit"]==10 and policy["cpu_threads_per_worker"]==1
        if not (ROOT/"shard_plan.json").exists():
            write(ROOT/"shard_plan.json",dict(
                status="running",host="7002",source_code_commit="de675582de438a0ea588e4d4f6926c610db41d50",
                source_snapshot=str(HERE),source_snapshot_sha256="7f444acd7f960861da87dddcd9fdaae3fdea25c77e10ce4db62a7c114fe47fc9",
                indices=selected,excluded=sorted(EXCLUDED),total_groups=103,pairs_per_group=list(p.STUDENTS),
                arms=list(ARMS),epochs=100,local_worker_limit=LOCAL_LIMIT,allowed_physical_gpus=sorted(ALLOWED_GPUS),
                reserve_margin_groups=MARGIN,resource_policy=policy,created_unix=time.time()))
        runner=str((HERE/"experiments/bidir/run_wcc_csp_im_v1.py").resolve())
        if not (ROOT/"selftest.json").exists():
            r=subprocess.run([sys.executable,"-B","-m","experiments.bidir.run_wcc_csp_im_v1","--selftest"],
                             cwd=HERE,env=os.environ.copy(),capture_output=True,text=True,timeout=180)
            write(ROOT/"selftest.json",dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr,updated_unix=time.time()))
            if r.returncode: raise RuntimeError("runner selftest failed: "+r.stderr[-4000:])
        active={};failed=[]
        done={i for i in selected if complete(groups[i])}
        attempts={}
        while len(done)<len(selected) or active:
            for pid,v in list(active.items()):
                rc=v["proc"].poll()
                if rc is None: continue
                v["stream"].close()
                del active[pid]
                i=v["index"]
                if rc==0 and complete(groups[i]):
                    done.add(i)
                    record=dict(index=i,group=groups[i],gpu=v["gpu"],pid=pid,log=v["log"],
                                status="PASS",completed_unix=time.time())
                    with (ROOT/"group_events.jsonl").open("a") as out: out.write(json.dumps(record)+"\n")
                    print("PASS_GROUP",i,groups[i],flush=True)
                else:
                    info=dict(index=i,group=groups[i],gpu=v["gpu"],pid=pid,exit_code=rc,log=v["log"],
                              status="FAILED",completed_unix=time.time())
                    with (ROOT/"failure_history.jsonl").open("a") as out: out.write(json.dumps(info)+"\n")
                    write(ROOT/"failure.json",info)
                    print("FAILED",info,flush=True)
                    failed.append(info)
            if failed and not active:
                write(ROOT/"controller.json",dict(status="failed",failed=failed,updated_unix=time.time()))
                raise RuntimeError("formal tail group failed")
            busy={v["index"] for v in active.values()}
            pending=[i for i in selected if i not in done and i not in busy]
            frontier=int(FRONTIER.read_text().strip()) if FRONTIER.exists() else 0
            frontier_block=(bool(pending) and pending[0]-frontier<=MARGIN)
            if PAUSE.exists():
                frontier_block=True
            if pending and not frontier_block and len(active)<LOCAL_LIMIT:
                i=pending[0]
                with RESOURCE_LOCK.open("a") as lk:
                    fcntl.flock(lk,fcntl.LOCK_EX)
                    shared={**active_workers(),**{pid:dict(gpu=v["gpu"],start=pid_start(pid)) for pid,v in active.items()}}
                    records=snapshot()
                    choices=eligible_gpus(records,shared,policy) if len(shared)<policy["shared_workers_limit"] else []
                    choices=[r for r in choices if r["gpu"] in ALLOWED_GPUS]
                    if choices:
                        gpu=choices[0]["gpu"]
                        attempts[i]=attempts.get(i,0)+1
                        log=ROOT/"logs"/f"im_idx{i:03d}_{groups[i]['teacher']}_{groups[i]['dataset']}_s{groups[i]['subject']}_seed{groups[i]['seed']}_attempt{attempts[i]}.log"
                        stream=log.open("w")
                        env=os.environ.copy()
                        env.update(CUDA_VISIBLE_DEVICES=str(gpu),WCC_CSP_IM_ROOT=str(ROOT))
                        cmd=["nice","-n","19",sys.executable,"-u","-B","-m","experiments.bidir.run_wcc_csp_im_v1",
                             "--teacher",groups[i]["teacher"],"--dataset",groups[i]["dataset"],
                             "--subject",str(groups[i]["subject"]),"--seed",str(groups[i]["seed"]),"--gpu","0"]
                        proc=subprocess.Popen(cmd,cwd=HERE,env=env,stdin=subprocess.DEVNULL,
                                              stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                        active[proc.pid]=dict(proc=proc,stream=stream,index=i,gpu=gpu,log=str(log))
                        event=dict(index=i,group=groups[i],gpu_physical=gpu,pid=proc.pid,attempt=attempts[i],
                                   selected=choices[0],shared_workers_before=len(shared),log=str(log),updated_unix=time.time())
                        with (ROOT/"dispatch_events.jsonl").open("a") as out: out.write(json.dumps(event)+"\n")
                        print("LAUNCH",event,flush=True)
            write(ROOT/"controller.json",dict(status="frontier_hold" if frontier_block else "running",
                selected_groups=len(selected),completed_groups=len(done),next_index=pending[0] if pending else None,
                active={str(pid):dict(index=v["index"],gpu=v["gpu"],log=v["log"]) for pid,v in active.items()},
                frontier_60022=frontier,reserve_margin=MARGIN,updated_unix=time.time()))
            if (len(done)<len(selected) or active) and not failed: time.sleep(10)
        write(ROOT/"controller.json",dict(status="complete",selected_groups=len(selected),completed_groups=len(done),
            updated_unix=time.time()))
        print("ALL_SELECTED_GROUPS_PASS",len(done),flush=True)

if __name__=="__main__":
    main()
