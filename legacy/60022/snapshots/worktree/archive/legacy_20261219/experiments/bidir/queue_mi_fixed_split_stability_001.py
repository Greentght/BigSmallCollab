"""Persistent shared-resource queue for fixed-split training-seed stability."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import fcntl,json,subprocess,sys,time
from pathlib import Path
from experiments.storage import RESULTS_ROOT,require_external_output,require_report_output
from experiments.bidir.queue_mi_evidence_interventions_001 import snapshot,choices,sha,atomic_json,read_json,RESOURCE_LOCK
ROOT=require_external_output(RESULTS_ROOT/"bidir/mi_fixed_split_stability_001_10seed_v1")
REPORT=require_report_output("mi_fixed_split_stability_001_10seed_v1/completion.json").parent
MODELS=("cbramod","mirepnet","neurogpt","ifnet","eegnet","adfcnn")
SPECS=[(s,t) for t in range(666,676) for s in range(1,10)]
HERE=Path("/home/lixinli/BigSmallCollab")
FILES=("experiments/bidir/run_mi_fixed_split_stability_001.py","experiments/bidir/queue_mi_fixed_split_stability_001.py")
def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def folder(s,t):return ROOT/"folds"/f"s{s}_trainseed{t}"
def complete(s,t):
    d=folder(s,t);mk=d/"fold.complete.json"
    if not mk.exists():return False
    f=read_json(mk)
    check(f["status"]=="PASS" and f["subject"]==s and f["training_seed"]==t and f["split_seed"]==666,"Fold identity")
    for m in MODELS:
        p=d/(m+".complete.json")
        check(f["models"][m]==sha(p) and read_json(p)=={n:sha(d/n) for n in (m+".npz",m+".json")},"Model hash "+str(p))
        r=read_json(d/(m+".json"))
        check(r["status"]=="PASS" and r["subject"]==s and r["training_seed"]==t and r["model"]==m and
              r["reused_historical"]==(t==666) and r["no_outer_test"] and r["no_source_csv"],"Model protocol")
    return True
def pilot_check():
    for m in MODELS:
        x=read_json(folder(1,666)/(m+".json"));y=read_json(folder(1,667)/(m+".json"))
        for k in ("train_uid_sha256","val_uid_sha256","train_input_sha256","val_input_sha256"):
            check(x[k]==y[k],"Pilot fixed identity "+m+" "+k)
        for k in ("initial_model_sha256","order_sha256"):
            check(x[k]!=y[k],"Pilot RNG variation "+m+" "+k)
        if m in MODELS[3:]:
            check(x["initial_head_sha256"]!=y["initial_head_sha256"],"Pilot head seed "+m)
    atomic_json(ROOT/"pilot_gate.json",dict(status="PASS",subjects=[1],training_seeds=[666,667],
        fixed_inputs=True,initialization_and_order_differ=True,folds={str(t):sha(folder(1,t)/"fold.complete.json") for t in (666,667)}))
def launch(s,t,gpu,attempt):
    d=folder(s,t);d.mkdir(parents=True,exist_ok=True)
    log=ROOT/"logs"/f"s{s}_trainseed{t}_attempt{attempt}.log";stream=log.open("a")
    cmd=["nice","-n","10",sys.executable,"-u","-B","-m","experiments.bidir.run_mi_fixed_split_stability_001",
         "--subject",str(s),"--train-seed",str(t),"--gpu",str(gpu)]
    proc=subprocess.Popen(cmd,cwd=HERE,env=os.environ.copy(),stdin=subprocess.DEVNULL,stdout=stream,
                          stderr=subprocess.STDOUT,start_new_session=True)
    return dict(proc=proc,stream=stream,subject=s,seed=t,gpu=gpu,log=str(log),attempt=attempt,assigned=time.time())
def main():
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/"logs").mkdir(exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    check(os.getpriority(os.PRIO_PROCESS,0)==0,"Controller must have nice 0")
    with (ROOT/"controller.lock").open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=dict(name=ROOT.name,dataset="BNCI2014001",scope="inner_train29_validation14_only",
          split_seed=666,training_seeds=list(range(666,676)),subjects=list(range(1,10)),models=list(MODELS),
          expected_models=540,expected_historical_reuse=54,expected_new_training=486,no_outer_test=True,no_source_csv=True,
          code_sha256={p:sha(HERE/p) for p in FILES},
          whitelist_sha256=sha("/data1/llx/BigSmallcollab/results/bidir/mi_disagreement_eeg_001_3seed_v1/stable/calibration_whitelist.csv"),
          training="100 epochs; native teacher CE; student main CE + scheduled four-window label CE; fused scores")
        p=ROOT/"manifest.json"
        if p.exists():check(read_json(p)==manifest,"Manifest changed")
        else:atomic_json(p,manifest)
        atomic_json(ROOT/"resource_policy.json",dict(shared_worker_limit=10,local_worker_limit=4,
             min_free_gpu_mb=8192,full_gpu_process_limit=3,threads=1,dataloader_workers=0,shared_lock=str(RESOURCE_LOCK)))
        done={x for x in SPECS if complete(*x)};active={};attempts={};avoid={};fatal=[]
        while len(done)<len(SPECS) or active:
            for pid,v in list(active.items()):
                rc=v["proc"].poll()
                if rc is None:continue
                v["stream"].close();del active[pid];job=(v["subject"],v["seed"])
                if rc==0 and complete(*job):
                    done.add(job);print("PASS_FOLD",job,flush=True);continue
                tail=Path(v["log"]).read_text(errors="replace")[-16000:].lower()
                oom="out of memory" in tail and ("cuda" in tail or "cudnn" in tail)
                detail=dict(job=job,rc=rc,gpu=v["gpu"],attempt=v["attempt"],oom=oom,log=v["log"])
                with (ROOT/"failure_history.jsonl").open("a") as f:f.write(json.dumps(detail)+"\n")
                if oom and v["attempt"]<4:
                    avoid[(job,v["gpu"])]=time.time()+180;print("OOM_RETRY",detail,flush=True)
                else:
                    fatal.append(detail);atomic_json(ROOT/"failure.json",detail);print("FAILED",detail,flush=True)
            if fatal and not active:raise RuntimeError(str(fatal))
            pilot={(1,666),(1,667)}
            if pilot.issubset(done) and not (ROOT/"pilot_gate.json").exists():pilot_check()
            gated=(ROOT/"pilot_gate.json").exists()
            pending=[x for x in (SPECS if gated else [(1,666),(1,667)]) if x not in done and x not in {(v["subject"],v["seed"]) for v in active.values()}]
            if pending and not fatal and len(active)<4:
                job=pending[0]
                with RESOURCE_LOCK.open("a") as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    records=snapshot();shared,eligible=choices(records,active,10)
                    eligible=[r for r in eligible if avoid.get((job,r["gpu"]),0)<=time.time()]
                    atomic_json(ROOT/"dispatch_snapshot.json",dict(shared_training_workers=shared,eligible_gpus=[r["gpu"] for r in eligible],
                        records=records,updated_unix=time.time()))
                    if eligible:
                        gpu=eligible[0]["gpu"];attempts[job]=attempts.get(job,0)+1
                        v=launch(*job,gpu,attempts[job]);active[v["proc"].pid]=v
                        print("DISPATCH",job,"gpu",gpu,"pid",v["proc"].pid,flush=True)
            atomic_json(ROOT/"controller.json",dict(pid=os.getpid(),stage="full" if gated else "pilot",completed=len(done),total=90,
               active={str(pid):{k:v for k,v in a.items() if k not in ("proc","stream")} for pid,a in active.items()},updated_unix=time.time()))
            if len(done)<len(SPECS) or active:time.sleep(10)
        check(all(complete(*x) for x in SPECS),"Final fold verification")
        for s in range(1,10):
            for m in MODELS:
                rows=[read_json(folder(s,t)/(m+".json")) for t in range(666,676)]
                for k in ("train_uid_sha256","val_uid_sha256","train_input_sha256","val_input_sha256"):
                    check(len({r[k] for r in rows})==1,"Cross-seed fixed "+k)
                for k in ("initial_model_sha256","order_sha256"):
                    check(len({r[k] for r in rows})==10,"Cross-seed random "+k)
        result=dict(status="PASS",folds=90,models=540,historical_reuse=54,new_training=486,no_outer_test=True,no_source_csv=True,
          fold_markers={f"s{s}_trainseed{t}":sha(folder(s,t)/"fold.complete.json") for s,t in SPECS},completed_unix=time.time())
        atomic_json(ROOT/"completion.json",result)
        atomic_json(REPORT/"completion.json",result)
        print("ALL_PASS",flush=True)
if __name__=="__main__":main()

