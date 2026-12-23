"""Shared GPU queue for WCC CSP window controls."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import fcntl,json,subprocess,sys,time
from pathlib import Path
from experiments.bidir import wcc_final_protocol as p
from experiments.bidir.run_wcc_channel_logvar_v1 import ROOT,ARMS,folder,valid,REF
from experiments.bidir.queue_wcc_final_window_shuffle_all45 import active_workers
from experiments.bidir.queue_utils import RESOURCE_LOCK,pid_start
from experiments.bidir.gpu_dispatch import snapshot,settings,eligible_gpus
from experiments.bidir.wcc_final_preprocessing import numeric_backend
HERE=Path(__file__).resolve().parents[2]
FILES=("experiments/bidir/run_wcc_csp_windows_v1.py","experiments/bidir/run_wcc_csp_windows_v2.py","experiments/bidir/run_wcc_csp_windows_v3.py","experiments/bidir/queue_wcc_csp_windows_v3.py","experiments/bidir/run_wcc_channel_logvar_v1.py","experiments/bidir/queue_wcc_channel_logvar_v1.py","reproducibility/wcc_channel_logvar_oof_v1.py")
def sha(path):return p.f.sha(path)
def write(path,obj):p.f.write_json(path,obj)
def read(path):return p.read(path)
def specs(g):return [p.job(g["teacher"]+"_"+s,g["dataset"],subject=g["subject"],seed=g["seed"]) for s in p.STUDENTS]
def complete(g,pilot=False):return all(valid(sp,a) for sp in specs(g) for a in (ARMS))
def prepare():
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/"logs").mkdir(exist_ok=True)
    frozen=read(p.ROOT/"frozen.json")
    audit=read("/data1/llx/BigSmallcollab/cache/wcc_final_window_shuffle_all45_v1/snapshot_audit.json")
    assert audit["status"]=="PASS" and audit["frozen_file_sha256"]==sha(p.ROOT/"frozen.json")
    assert frozen["numeric_backend"]==numeric_backend()
    for rel,entry in audit["files"].items():
        assert sha(HERE/rel)==entry["snapshot_sha256"],rel
    for rel,h in audit.get("supplemental_files",{}).items():assert sha(HERE/rel)==h,rel
    assert sha(p.PARAMETERS)==frozen["parameters_sha256"] and sha(p.REGISTRY)==frozen["ce_registry_sha256"]
    p.validate_parameter_rules(frozen["parameters"])
    for rec in frozen["weights"].values():assert p.content_sha(rec["path"])==rec["sha256"]
    idx=read(REF)
    assert len(idx)==1269
    for sp in p.all_jobs():
        r=idx[f'{sp["pair"]}/{sp["dataset"]}/s{sp["subject"]}_seed{sp["seed"]}'];lr=p.learning_rates(frozen,sp)
        for k in ("effective_head_lr","effective_probe_lr"):assert abs(r["actual_"+k]-lr[k])<1e-12
    from experiments.bidir.run_wcc_channel_logvar_v1 import CSP
    feature_index={}
    for g in p.all_teacher_groups():
        ds,s,z=g["dataset"],g["subject"],g["seed"]
        key=f"{ds}/s{s}_z{z}"
        if key in feature_index:continue
        path=CSP/ds/f"s{s}_z{z}.npz"; meta=read(path.with_suffix(".json"))
        assert meta["sha256"]==sha(path) and meta["feature_kind"]=="physical_channel_logvar" and meta["spatial_projection"] is False
        assert meta["source_script_sha256"]==sha(HERE/"reproducibility/wcc_channel_logvar_oof_v1.py")
        assert sha(meta["historical_csp_path"])==meta["historical_csp_sha256"]
        feature_index[key]=dict(path=str(path),sha256=sha(path),metadata_sha256=sha(path.with_suffix(".json")),historical_csp_sha256=meta["historical_csp_sha256"])
    assert len(feature_index)==141
    fp=ROOT/"feature_index_v1.json"
    if fp.exists():assert read(fp)==feature_index
    else:write(fp,feature_index)
    manifest=dict(scope="fixed_outer_test_endpoint",arms=list(ARMS),baseline_A="frozen CE references",baseline_B=str(REF),baseline_P="/data1/llx/BigSmallcollab/results/bidir/wcc_csp_strength_v1",
        groups=423,student_jobs_per_arm=1269,epochs=100,source_frozen_sha256=sha(p.ROOT/"frozen.json"),
        reference_index_sha256=sha(REF),feature_index_sha256=sha(fp),code_sha256={rel:sha(HERE/rel) for rel in FILES},
        feature_source="physical_channel_logvar",csp_interface="uid,y,p_true,fold,window_perm,trial_perm",lr="original WCC-Final effective rates",
        source_snapshot=str(HERE),pilot="all tasks and pairs plus special cases")
    mp=ROOT/"manifest_channel_v1.json"
    if mp.exists():assert read(mp)==manifest
    else:write(mp,manifest)
def launch(g,gpu,attempt,pilot):
    t,ds,s,z=(g[k] for k in ("teacher","dataset","subject","seed"))
    log=ROOT/"logs"/f"channel_v1_{t}_{ds}_s{s}_seed{z}_attempt{attempt}.log";stream=log.open("w")
    cmd=["nice","-n","10",sys.executable,"-u","-B","-m","experiments.bidir.run_wcc_channel_logvar_v1",
        "--teacher",t,"--dataset",ds,"--subject",str(s),"--seed",str(z),"--gpu",str(gpu)]
    if pilot:cmd.append("--pilot")
    proc=subprocess.Popen(cmd,cwd=HERE,env=os.environ.copy(),stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    return dict(proc=proc,stream=stream,gpu=gpu,attempt=attempt,log=str(log))
def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare()
        subprocess.run(["nice","-n","10",sys.executable,"-B","-m","experiments.bidir.run_wcc_channel_logvar_v1","--selftest"],cwd=HERE,check=True)
        groups=p.all_teacher_groups();assert len(groups)==423 and sum(len(specs(g)) for g in groups)==1269
        pilot={i for i,g in enumerate(groups) if (g["subject"]==0 and g["seed"]==666) or
               (g["dataset"]=="BNCI2014004" and g["teacher"]=="eegnet" and g["subject"]==1 and g["seed"]==666) or
               (g["teacher"]=="neurogpt" and g["dataset"]=="BNCI2015001" and g["subject"] in (0,7) and g["seed"]==666)}
        assert pilot
        policy=settings();assert policy["shared_workers_limit"]==10 and policy["min_free_gpu_mb"]==8192
        active={};attempts={};avoid={};failed=[]
        done={i for i,g in enumerate(groups) if complete(g)}
        pdone={i for i in pilot if complete(groups[i],True)}
        gatepath=ROOT/"pilot_gate_v2.json"
        while len(done)<len(groups) or active or len(pdone)<len(pilot):
            for pid,v in list(active.items()):
                rc=v["proc"].poll()
                if rc is None:continue
                v["stream"].close();del active[pid];i=v["index"]
                if rc==0 and complete(groups[i],i in pilot):
                    done.add(i)
                    if i in pilot:pdone.add(i)
                    print("PASS_GROUP",i,groups[i],flush=True);continue
                tail=Path(v["log"]).read_text(errors="replace")[-16000:].lower()
                oom="out of memory" in tail and ("cuda" in tail or "cudnn" in tail)
                info=dict(group=groups[i],gpu=v["gpu"],attempt=v["attempt"],exit_code=rc,oom=oom,log=v["log"])
                with (ROOT/"failure_history.jsonl").open("a") as f:f.write(json.dumps(info)+"\n")
                if oom and v["attempt"]<4:avoid[(i,v["gpu"])]=time.time()+180;print("OOM_RETRY",info,flush=True)
                else:failed.append(info);write(ROOT/"failure.json",info);print("FAILED",info,flush=True)
            if failed and not active:raise RuntimeError(str(failed))
            if len(pdone)==len(pilot) and not gatepath.exists():
                write(gatepath,dict(status="PASS",groups=sorted(pilot),jobs={str(i):{sp["pair"]+":"+a:sha(folder(sp,a)/"completion.json") for sp in specs(groups[i]) for a in ARMS} for i in sorted(pilot)}))
            gate=gatepath.exists()
            busy={v["index"] for v in active.values()}
            pending=[i for i in (range(len(groups)) if gate else sorted(pilot)) if i not in (done if gate else pdone) and i not in busy]
            if pending and not failed and len(active)<policy["shared_workers_limit"]:
                i=pending[0]
                with RESOURCE_LOCK.open("a") as lk:
                    fcntl.flock(lk,fcntl.LOCK_EX)
                    shared={**active_workers(),**{pid:dict(gpu=v["gpu"],start=pid_start(pid)) for pid,v in active.items()}}
                    records=snapshot()
                    choices=eligible_gpus(records,shared,policy) if len(shared)<policy["shared_workers_limit"] else []
                    choices=[r for r in choices if avoid.get((i,r["gpu"]),0)<=time.time()]
                    choices.sort(key=lambda r:(sum(v.get("gpu")==r["gpu"] for v in shared.values()),r.get("utilization_percent",100),-r.get("free_mb",0)))
                    if choices:
                        gpu=choices[0]["gpu"];attempts[i]=attempts.get(i,0)+1
                        v=launch(groups[i],gpu,attempts[i],not gate);v["index"]=i;active[v["proc"].pid]=v
                        event=dict(group=groups[i],gpu=gpu,pid=v["proc"].pid,attempt=attempts[i],shared_workers_before=len(shared),selected=choices[0],updated_unix=time.time(),log=v["log"])
                        with (ROOT/"dispatch_events.jsonl").open("a") as f:f.write(json.dumps(event)+"\n")
                        print("LAUNCH",event,flush=True)
            write(ROOT/"controller.json",dict(stage="full" if gate else "pilot",total_groups=len(groups),pilot_groups=len(pilot),
                completed_groups=len(done),pilot_completed=len(pdone),active={str(pid):dict(index=v["index"],gpu=v["gpu"],log=v["log"]) for pid,v in active.items()},updated_unix=time.time()))
            if len(done)<len(groups) or active or len(pdone)<len(pilot):time.sleep(10)
        assert all(complete(g) for g in groups)
        write(ROOT/"completion.json",dict(status="PASS",groups=423,runs_per_arm=1269,arms=list(ARMS),
            manifest_sha256=sha(ROOT/"manifest_channel_v1.json"),completed_unix=time.time()))
        print("ALL_PASS",flush=True)
if __name__=="__main__":main()
