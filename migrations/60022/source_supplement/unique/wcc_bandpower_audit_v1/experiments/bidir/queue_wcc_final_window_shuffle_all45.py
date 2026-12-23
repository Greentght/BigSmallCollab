"""Resumable shared-resource queue for the 45-cell WCC-Final window shuffle."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS",
          "VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import fcntl,json,subprocess,sys,time,hashlib
from pathlib import Path
from experiments.bidir import wcc_final_protocol as p
from experiments.bidir.queue_wcc_final import shared_workers
from experiments.bidir.queue_utils import RESOURCE_LOCK,pid_start
from experiments.bidir.gpu_dispatch import snapshot,settings,eligible_gpus
from experiments.storage import RESULTS_ROOT,require_external_output
ROOT=require_external_output(RESULTS_ROOT/"bidir/wcc_final_window_shuffle_all45_v1")
HERE=Path(__file__).resolve().parents[2]
SOURCE=Path("/home/lixinli/BigSmallCollab/results/wcc_final_all45_100_v1/summary.json")
FILES=("experiments/bidir/run_wcc_final_window_shuffle_all45.py","experiments/bidir/queue_wcc_final_window_shuffle_all45.py")
def sha(path):return p.f.sha(path)
def read(path):return p.read(path)
def write(path,obj):p.f.write_json(path,obj)
def folder(sp):return ROOT/"runs"/sp["pair"]/sp["dataset"]/"wcc_final_window_shuffle"/f's{sp["subject"]}_seed{sp["seed"]}'
def identity(sp):return f'{sp["pair"]}/{sp["dataset"]}/s{sp["subject"]}_seed{sp["seed"]}'
def active_workers():
    found=shared_workers()
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args=path.read_bytes().decode().split("\0")
            if "--gpu" not in args:continue
            is_training=any(("experiments.bidir.run_" in a or "experiments.bidir.tune_" in a or
                             "experiments.bidir.train_" in a) for a in args)
            if is_training:
                pid=int(path.parent.name)
                found.setdefault(pid,dict(gpu=int(args[args.index("--gpu")+1]),start=pid_start(pid),folder="discovered_training"))
        except (OSError,UnicodeDecodeError,ValueError,IndexError):continue
    return found
def valid(frozen,sp):
    from experiments.bidir.run_wcc_final_window_shuffle_all45 import valid as check
    return check(frozen,sp)
def verify_snapshot(frozen):
    from experiments.bidir.wcc_final_preprocessing import numeric_backend
    audit_path=Path("/data1/llx/BigSmallcollab/cache/wcc_final_window_shuffle_all45_v1/snapshot_audit.json")
    audit=read(audit_path)
    if audit["status"]!="PASS" or audit["snapshot"]!=str(HERE) or audit["exact_frozen_files"]!=63:
        raise ValueError("Snapshot audit mismatch")
    if audit["frozen_file_sha256"]!=sha(p.ROOT/"frozen.json") or frozen["numeric_backend"]!=numeric_backend():
        raise ValueError("Snapshot frozen/backend mismatch")
    for rel,expected in frozen["code_sha256"].items():
        got=sha(HERE/rel);entry=audit["files"][rel]
        if got!=entry["snapshot_sha256"] or entry["expected_sha256"]!=expected:
            raise ValueError("Snapshot file changed "+rel)
        if got!=expected and not (rel==audit["protocol_exception"]["path"] and got==audit["protocol_exception"]["current_sha256"]):
            raise ValueError("Unverified snapshot source "+rel)
    for rel,expected in audit.get("supplemental_files",{}).items():
        if sha(HERE/rel)!=expected:raise ValueError("Snapshot supplemental source changed "+rel)
    if sha(p.PARAMETERS)!=frozen["parameters_sha256"] or sha(p.REGISTRY)!=frozen["ce_registry_sha256"]:
        raise ValueError("Snapshot parameters changed")
    p.validate_parameter_rules(frozen["parameters"])
    for rec in frozen["weights"].values():
        st=Path(rec["path"]).stat()
        if p.content_sha(rec["path"])!=rec["sha256"] or (st.st_size,st.st_mtime_ns)!=(rec["bytes"],rec["mtime_ns"]):
            raise ValueError("Pretrained weights changed")
def prepare():
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/"logs").mkdir(exist_ok=True)
    frozen=read(p.ROOT/"frozen.json")
    verify_snapshot(frozen)
    original=read(SOURCE)
    index={identity(v["job"]):{k:v[k] for k in ("origin_path","evaluation_sha256","origin_version","actual_module",
                 "actual_effective_head_lr","actual_effective_probe_lr")} for v in original["provenance"]}
    assert len(index)==1269 and set(index)=={identity(s) for s in p.all_jobs()}
    for sp in p.all_jobs():
        r=index[identity(sp)];lr=p.learning_rates(frozen,sp)
        if abs(r["actual_effective_head_lr"]-lr["effective_head_lr"])>1e-12 or abs(r["actual_effective_probe_lr"]-lr["effective_probe_lr"])>1e-12:
            raise ValueError("Final actual LR differs "+identity(sp))
    ip=ROOT/"reference_index.json"
    if ip.exists():
        if read(ip)!=index:raise ValueError("Reference index changed")
    else:write(ip,index)
    manifest=dict(name=ROOT.name,scope="original_fixed_outer_test_endpoint",dataset=list(p.DATASETS),teachers=list(p.TEACHERS),
        students=list(p.STUDENTS),seeds=list(p.SEEDS),epochs=100,cells=45,student_jobs=1269,teacher_groups=423,
        original_frozen_file_sha256=sha(p.ROOT/"frozen.json"),original_summary_sha256=sha(SOURCE),
        snapshot_audit_sha256=sha("/data1/llx/BigSmallcollab/cache/wcc_final_window_shuffle_all45_v1/snapshot_audit.json"),
        reference_index_sha256=sha(ip),code_sha256={q:sha(HERE/q) for q in FILES},
        shuffle="WCC five-arm C fixed UID+seed SHA256 derangement of four windows; logits gathered before softmax and gate",
        target_source="fresh exact WCC-Final teacher CE + detached probe trajectory replay, original retained targets not persisted",
        endpoints="native main, auxiliary, averaged and folded, one original fixed test endpoint",
        output_schema="runs/{pair}/{dataset}/wcc_final_window_shuffle/s{subject}_seed{seed}/")
    mp=ROOT/"manifest.json"
    if mp.exists():
        if read(mp)!=manifest:raise ValueError("Run manifest changed")
    else:write(mp,manifest)
    return frozen
def launch(group,gpu,attempt):
    t,ds,s,z=(group[k] for k in ("teacher","dataset","subject","seed"))
    log=ROOT/"logs"/f"{t}_{ds}_s{s}_seed{z}_attempt{attempt}.log";stream=log.open("w")
    cmd=["nice","-n","10",sys.executable,"-u","-B","-m","experiments.bidir.run_wcc_final_window_shuffle_all45",
          "--teacher",t,"--dataset",ds,"--subject",str(s),"--seed",str(z),"--gpu",str(gpu)]
    proc=subprocess.Popen(cmd,cwd=HERE,env=os.environ.copy(),stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
                          start_new_session=True)
    return dict(proc=proc,stream=stream,group=group,gpu=gpu,attempt=attempt,log=str(log))
def group_specs(g):return [p.job(g["teacher"]+"_"+s,g["dataset"],subject=g["subject"],seed=g["seed"]) for s in p.STUDENTS]
def complete(frozen,g):return all(valid(frozen,sp) for sp in group_specs(g))
def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/"controller.lock").open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        frozen=prepare()
        subprocess.run([sys.executable,"-B","-c","from experiments.bidir.run_wcc_final_window_shuffle_all45 import selftest; selftest()"],
                       cwd=HERE,check=True)
        groups=p.all_teacher_groups();assert len(groups)==423 and sum(len(group_specs(g)) for g in groups)==1269
        policy=settings();assert policy["shared_workers_limit"]==10 and policy["min_free_gpu_mb"]==8192
        write(ROOT/"resource_policy.json",dict(policy=policy,local_worker_limit=4,shared_lock=str(RESOURCE_LOCK),
            discovery="shared_workers plus all project run/train/tune --gpu processes",queue_sha256=sha(__file__)))
        done={i for i,g in enumerate(groups) if complete(frozen,g)}
        pilot=0;active={};attempts={};avoid={};failed=[]
        while len(done)<len(groups) or active:
            for pid,v in list(active.items()):
                rc=v["proc"].poll()
                if rc is None:continue
                v["stream"].close();del active[pid];i=v["index"]
                if rc==0 and complete(frozen,groups[i]):
                    done.add(i);print("PASS_GROUP",i,groups[i],flush=True);continue
                tail=Path(v["log"]).read_text(errors="replace")[-16000:].lower()
                oom="out of memory" in tail and ("cuda" in tail or "cudnn" in tail)
                info=dict(group=groups[i],gpu=v["gpu"],attempt=v["attempt"],exit_code=rc,oom=oom,log=v["log"])
                with (ROOT/"failure_history.jsonl").open("a") as f:f.write(json.dumps(info)+"\n")
                if oom and v["attempt"]<4:
                    avoid[(i,v["gpu"])]=time.time()+180;print("OOM_RETRY",info,flush=True)
                else:
                    failed.append(info);write(ROOT/"failure.json",info);print("FAILED",info,flush=True)
            if failed and not active:raise RuntimeError(str(failed))
            if pilot in done and not (ROOT/"pilot_gate.json").exists():
                write(ROOT/"pilot_gate.json",dict(status="PASS",group=groups[pilot],jobs={
                    identity(sp):sha(folder(sp)/"completion.json") for sp in group_specs(groups[pilot])}))
            gate=(ROOT/"pilot_gate.json").exists()
            busy={v["index"] for v in active.values()}
            pending=[i for i in (range(len(groups)) if gate else [pilot]) if i not in done and i not in busy]
            if pending and not failed and len(active)<4:
                i=pending[0]
                with RESOURCE_LOCK.open("a") as lk:
                    fcntl.flock(lk,fcntl.LOCK_EX)
                    reservations={pid:dict(gpu=v["gpu"],start=pid_start(pid)) for pid,v in active.items()}
                    shared={**active_workers(),**reservations};records=snapshot()
                    choices=eligible_gpus(records,shared,policy) if len(shared)<policy["shared_workers_limit"] else []
                    choices=[r for r in choices if avoid.get((i,r["gpu"]),0)<=time.time()]
                    write(ROOT/"dispatch_snapshot.json",dict(shared_workers=len(shared),records=records,
                        eligible_gpus=[r["gpu"] for r in choices],updated_unix=time.time()))
                    if choices:
                        gpu=choices[0]["gpu"];attempts[i]=attempts.get(i,0)+1
                        v=launch(groups[i],gpu,attempts[i]);v["index"]=i;active[v["proc"].pid]=v
                        event=dict(group=groups[i],gpu=gpu,pid=v["proc"].pid,attempt=attempts[i],
                            shared_workers_before=len(shared),selected=choices[0],updated_unix=time.time(),log=v["log"])
                        with (ROOT/"dispatch_events.jsonl").open("a") as f:f.write(json.dumps(event)+"\n")
                        print("LAUNCH",event,flush=True)
            write(ROOT/"controller.json",dict(stage="full" if gate else "pilot",total_groups=len(groups),
                completed_groups=len(done),active={str(pid):dict(index=v["index"],gpu=v["gpu"],log=v["log"]) for pid,v in active.items()},
                updated_unix=time.time()))
            if len(done)<len(groups) or active:time.sleep(10)
        assert all(complete(frozen,g) for g in groups)
        write(ROOT/"completion.json",dict(status="PASS",groups=423,cells=45,runs=1269,seeds=list(p.SEEDS),
            manifest_sha256=sha(ROOT/"manifest.json"),
            completions={identity(sp):sha(folder(sp)/"completion.json") for sp in p.all_jobs()},
            completed_unix=time.time()))
        print("ALL_PASS 1269/1269",flush=True)
if __name__=="__main__":main()

