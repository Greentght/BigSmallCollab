"""Persistent input-gated, shared-GPU dispatcher for MI evidence interventions."""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
           "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[_k]="1"
import argparse, csv, fcntl, hashlib, json, subprocess, sys, time
from pathlib import Path
from experiments.storage import RESULTS_ROOT, require_external_output
from experiments.bidir.queue_wcc_final import shared_workers

NAME="mi_evidence_interventions_001_3seed_v1"
ROOT=require_external_output(RESULTS_ROOT/"bidir"/NAME)
INPUT=ROOT/"inputs"
PAIRS=Path("/data1/llx/BigSmallcollab/results/bidir/mi_disagreement_eeg_001_3seed_v1/pairs.csv")
INDEX=Path("/data1/llx/BigSmallcollab/results/bidir/mi_disagreement_eeg_001_3seed_v1/stable")
RESOURCE_LOCK=RESULTS_ROOT/"bidir/tuning_resource_dispatch.lock"
MODELS=("cbramod","mirepnet","neurogpt","ifnet","eegnet","adfcnn")
SEEDS=(666,667,668)
EXPECTED_PAIRS_SHA="028e22255a7b548fd257936809b2a7b5adf7461d3688f64f78e797cf562d3506"
EXPECTED_WHITELIST_SHA="ec5c5135b93b40fe9cac427a20b498be1d890767300e0de018b6872f65d4e4b7"

def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def read_json(p): return json.loads(Path(p).read_text())
def atomic_json(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+".partial")
    q.write_text(json.dumps(d,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n")
    os.replace(q,p)
def fold_dir(s,seed): return ROOT/"runs"/"BNCI2014001"/f"s{s}_seed{seed}"
def input_dir(s,seed): return INPUT/"folds"/f"s{s}_seed{seed}"
def specs():
    return [dict(subject=s,seed=seed) for seed in SEEDS for s in range(1,10)]
def pilot_spec(): return dict(subject=1,seed=666)

def input_status(spec):
    d=input_dir(spec["subject"],spec["seed"]);mp=d/"fold_manifest.json"
    if not mp.is_file(): return False,"manifest_missing"
    try: fm=read_json(mp)
    except Exception as e: return False,"manifest_invalid:"+str(e)
    if fm.get("status")!="PASS" or fm.get("subject")!=spec["subject"] or fm.get("seed")!=spec["seed"]:
        return False,"manifest_identity_or_status"
    models=fm.get("models")
    if isinstance(models,dict): models=list(models)
    if models is not None and tuple(models)!=MODELS: return False,"model_order"
    files=fm.get("model_files",{})
    for m in MODELS:
        p=d/(m+".npz")
        if not p.is_file(): return False,"npz_missing:"+m
        expected=fm.get("files_sha256",{}).get(m)
        if not expected: return False,"model_sha_missing:"+m
        if sha(p)!=expected: return False,"model_sha_mismatch:"+m
    for name in ("dose_meta.csv","matched_dose_meta.csv","zero_path_audit.csv"):
        if not (d/name).is_file(): return False,"metadata_missing:"+name
    for name,n in (("main_variant_index.csv",57),("matched_variant_index.csv",28)):
        p=INPUT/name
        if not p.is_file(): return False,"index_missing:"+name
        try:
            with p.open(newline="") as f:
                if sum(1 for _ in csv.reader(f))-1 != n: return False,"index_size:"+name
        except Exception as e: return False,"index_invalid:"+name+":"+str(e)
    return True,"PASS"

def fold_complete(spec):
    d=fold_dir(spec["subject"],spec["seed"])
    marker=d/"fold.complete.json";audit=d/"fold_audit.json"
    if not marker.is_file() or not audit.is_file(): return False
    try:
        mk=read_json(marker); au=read_json(audit)
        if au.get("status")!="PASS" or au.get("subject")!=spec["subject"] or au.get("seed")!=spec["seed"]: return False
        if not au.get("no_outer_test") or not au.get("no_source_csv") or au.get("complete_models")!=6: return False
        if mk.get("audit_sha256")!=sha(audit): return False
        for m in MODELS:
            cp=d/(m+".complete.json")
            if not cp.is_file() or mk.get("model_markers",{}).get(m)!=sha(cp): return False
            identity=read_json(cp)
            if identity!={n:sha(d/n) for n in (m+".npz",m+".json")}: return False
            if read_json(d/(m+".json")).get("status")!="PASS": return False
        for name,digest in au.get("outputs",{}).items():
            if not (d/name).is_file() or sha(d/name)!=digest: return False
        return all((d/n).is_file() for n in ("predictions_long.csv","matched_predictions_long.csv","train_logits.csv","pair_metadata.csv"))
    except Exception:
        return False

def snapshot():
    info=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,utilization.gpu,memory.free","--format=csv,noheader,nounits"],text=True,timeout=15)
    apps=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader,nounits"],text=True,timeout=15)
    app_rows=[]
    for line in apps.splitlines():
        parts=[x.strip() for x in line.split(",")]
        if len(parts)>=2:
            try: app_rows.append((parts[0],int(parts[1])))
            except ValueError: pass
    rows=[]
    for line in info.splitlines():
        parts=[x.strip() for x in line.split(",")]
        if len(parts)!=4: continue
        idx,uuid,util,free=parts
        rows.append(dict(gpu=int(idx),uuid=uuid,utilization_percent=float(util),free_mb=int(free),
                         pids=sorted({pid for u,pid in app_rows if u==uuid})))
    return rows
def choices(records,active,limit):
    host={pid for r in records for pid in r["pids"]}
    workers=shared_workers()
    shared=len(set(workers)|set(active))
    if shared>=limit: return shared,[]
    possible=[]
    for r in records:
        pending=sum(v["gpu"]==r["gpu"] and pid not in r["pids"] for pid,v in active.items())
        if pending or r["free_mb"]<8192 or not 0<=r["utilization_percent"]<=100: continue
        if r["utilization_percent"]==100 and len(r["pids"])>=3: continue
        possible.append(dict(r,processes=len(r["pids"]),pending_cuda=0))
    return shared,sorted(possible,key=lambda r:(r["utilization_percent"],r["processes"],-r["free_mb"],r["gpu"]))

def launch(spec,gpu):
    d=fold_dir(spec["subject"],spec["seed"]);d.mkdir(parents=True,exist_ok=True)
    command=["nice","-n","10",sys.executable,"-u","-B","-m",
             "experiments.bidir.run_mi_evidence_interventions_001_worker",
             "--subject",str(spec["subject"]),"--seed",str(spec["seed"]),"--gpu",str(gpu)]
    env=os.environ.copy()
    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
              "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
        env[k]="1"
    logfile=d/"worker.log"
    offset=logfile.stat().st_size if logfile.exists() else 0
    stream=logfile.open("a")
    proc=subprocess.Popen(command,cwd="/home/lixinli/BigSmallCollab",env=env,stdin=subprocess.DEVNULL,
                          stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    return proc,stream,command,offset

def batch(job_list,worker_limit,poll,stage):
    active={};done={i for i,s in enumerate(job_list) if fold_complete(s)}
    attempts={};avoid={};failures=[]
    while len(done)<len(job_list) or active:
        for pid,v in list(active.items()):
            rc=v["proc"].poll()
            if rc is None: continue
            v["stream"].close();del active[pid]
            if rc!=0 or not fold_complete(v["spec"]):
                log=fold_dir(v["spec"]["subject"],v["spec"]["seed"])/"worker.log"
                with log.open("rb") as stream:
                    stream.seek(v["offset"]);tail=stream.read().decode(errors="replace")[-8000:]
                oom="out of memory" in tail.lower() and ("cuda" in tail.lower() or "cudnn" in tail.lower())
                count=attempts.get(v["index"],0)
                detail=dict(status="RETRY" if oom and count<3 else "FAILED",stage=stage,spec=v["spec"],
                    exit_code=rc,gpu=v["gpu"],attempt=count,log=str(log),updated_unix=time.time())
                with (ROOT/"failure_history.jsonl").open("a") as stream:stream.write(json.dumps(detail)+"\n")
                if oom and count<3:
                    avoid[(v["index"],v["gpu"])]=time.time()+180
                    print("CUDA_OOM_RETRY",detail,flush=True)
                    continue
                failures.append(detail)
                atomic_json(ROOT/"failure.json",detail)
                continue
            done.add(v["index"])
        if failures and not active:
            raise RuntimeError("worker failures: "+json.dumps(failures))
        active_view={str(pid):{k:v for k,v in r.items() if k not in ("proc","stream")} for pid,r in active.items()}
        atomic_json(ROOT/"controller.json",dict(pid=os.getpid(),stage=stage,total=len(job_list),completed=len(done),
            active=active_view,host_workers_limit=worker_limit,poll_seconds=poll,updated_unix=time.time()))
        busy={r["index"] for r in active.values()}
        pending=[i for i in range(len(job_list)) if i not in done and i not in busy]
        if pending and not failures:
            i=pending[0];spec=job_list[i]
            ready,why=input_status(spec)
            if ready:
                with RESOURCE_LOCK.open("a") as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    records=snapshot();shared,eligible=choices(records,active,10)
                    atomic_json(ROOT/"dispatch_snapshot.json",dict(updated_unix=time.time(),shared_training_workers=shared,
                        gpu_compute_process_count=len({p for r in records for p in r["pids"]}),records=records,eligible_gpus=[r["gpu"] for r in eligible]))
                    eligible=[r for r in eligible if avoid.get((i,r["gpu"]),0)<=time.time()]
                    if eligible and len(active)<worker_limit:
                        row=eligible[0]
                        proc,stream,command,offset=launch(spec,row["gpu"])
                        attempts[i]=attempts.get(i,0)+1
                        event=dict(updated_unix=time.time(),stage=stage,spec=spec,selected_gpu=row,
                            command=command,pid=proc.pid,shared_workers_before=shared,host_workers_limit=10,
                            worker_nice=10,CPU_threads=1,interop_environment="inherited; no setter called",
                            thread_environment={k:os.environ.get(k,"1") for k in
                              ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS")},
                            dispatcher_sha256=sha(__file__),host_gpu_snapshot=records)
                        atomic_json(fold_dir(spec["subject"],spec["seed"])/"dispatch.json",event)
                        with (ROOT/"dispatch_events.jsonl").open("a") as f: f.write(json.dumps(event)+"\n")
                        active[proc.pid]=dict(proc=proc,stream=stream,index=i,spec=spec,gpu=row["gpu"],offset=offset,
                                              assigned_unix=time.time(),input_status=why)
                        print(f"{stage}: dispatch pid={proc.pid} gpu={row['gpu']} {spec}",flush=True)
            else:
                print(f"{stage}: waiting for {spec}: {why}",flush=True)
        if len(done)<len(job_list) or active: time.sleep(poll)

def merge_csv(name,dest):
    paths=[fold_dir(s["subject"],s["seed"])/name for s in specs()]
    tmp=dest.with_name(dest.name+".partial")
    writer=None
    writer_header=None
    with tmp.open("w",newline="",encoding="utf-8") as out:
        for p in paths:
            if not p.is_file(): raise FileNotFoundError(p)
            with p.open(newline="",encoding="utf-8") as f:
                reader=csv.reader(f);header=next(reader)
                if writer is None:
                    writer=csv.writer(out);writer.writerow(header);writer_header=header
                elif header!=writer_header:
                    raise ValueError("CSV header mismatch: "+str(p))
                for row in reader: writer.writerow(row)
    os.replace(tmp,dest)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--poll-seconds",type=float,default=15)
    a=ap.parse_args()
    if not 1<=a.workers<=4 or a.poll_seconds<10: ap.error("workers must be 1..4 and poll >=10s")
    if os.getpriority(os.PRIO_PROCESS,0)!=0: raise RuntimeError("controller must have nice 0")
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/"logs").mkdir(parents=True,exist_ok=True)
    with (ROOT/"controller.lock").open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pair_sha=sha(PAIRS);whitelist_sha=sha(INDEX/"calibration_whitelist.csv")
        if pair_sha!=EXPECTED_PAIRS_SHA or whitelist_sha!=EXPECTED_WHITELIST_SHA:
            raise RuntimeError("Frozen calibration source hash mismatch")
        atomic_json(ROOT/"manifest.json",dict(name=NAME,dataset="BNCI2014001",scope="inner_train29_validation14_only",
            outer_test_access=False,source_csv_access=False,subjects=list(range(1,10)),seeds=list(SEEDS),
            folds=27,models=list(MODELS),model_replays=162,pair_metadata_sha256=pair_sha,
            calibration_whitelist_sha256=whitelist_sha,worker_module="experiments.bidir.run_mi_evidence_interventions_001_worker",
            worker_sha256=sha("/home/lixinli/BigSmallCollab/experiments/bidir/run_mi_evidence_interventions_001_worker.py"),
            input_root=str(INPUT),started_unix=time.time()))
        atomic_json(ROOT/"resource_policy.json",dict(host_worker_limit=10,queue_workers=a.workers,poll_seconds=a.poll_seconds,
            minimum_free_gpu_mb=8192,preferred_gpu_utilization_below_100=True,full_gpu_process_limit=3,
            numerical_threads=1,dataloader_workers=0,shared_dispatch_lock=str(RESOURCE_LOCK)))
        pilot=pilot_spec()
        if not fold_complete(pilot):
            while True:
                ready,why=input_status(pilot)
                atomic_json(ROOT/"controller.json",dict(pid=os.getpid(),stage="waiting_pilot_inputs",pilot=pilot,
                    input_status=why,updated_unix=time.time()))
                if ready: break
                print("waiting pilot input:",why,flush=True);time.sleep(a.poll_seconds)
            batch([pilot],1,a.poll_seconds,"pilot")
        if not fold_complete(pilot): raise RuntimeError("pilot gate failed")
        atomic_json(ROOT/"pilot_gate.json",dict(status="PASS",spec=pilot,fold_audit_sha256=sha(fold_dir(1,666)/"fold_audit.json"),
            model_markers={m:sha(fold_dir(1,666)/(m+".complete.json")) for m in MODELS},updated_unix=time.time()))
        rest=[s for s in specs() if s!=pilot]
        batch(rest,a.workers,a.poll_seconds,"full")
        if not all(fold_complete(s) for s in specs()): raise RuntimeError("not all folds passed")
        for name in ("predictions_long.csv","matched_predictions_long.csv","train_logits.csv","pair_metadata.csv"):
            merge_csv(name,ROOT/name)
        complete=dict(status="PASS",folds=27,model_replays=162,complete_models=162,no_outer_test=True,
            no_source_csv=True,fold_audits={f"s{s}_seed{seed}":sha(fold_dir(s,seed)/"fold_audit.json") for seed in SEEDS for s in range(1,10)},
            outputs={n:sha(ROOT/n) for n in ("predictions_long.csv","matched_predictions_long.csv","train_logits.csv","pair_metadata.csv")},
            completed_unix=time.time())
        atomic_json(ROOT/"completion.json",complete)
        atomic_json(ROOT/"controller.json",dict(pid=os.getpid(),stage="complete",completed=27,total=27,updated_unix=time.time()))
        print("ALL_FOLDS_PASS",json.dumps(complete,sort_keys=True),flush=True)

if __name__=="__main__": main()
