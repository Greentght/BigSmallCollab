"""Honest three-fold CE predictions on the frozen 29-trial WCC training set."""
from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
            "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS",
            "BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import argparse
import csv
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
DATASET = "BNCI2014001"
MODELS = ("cbramod","mirepnet","neurogpt","ifnet","eegnet","adfcnn")
SEEDS = (666,667,668)
LABPY = "/home/lixinli/anaconda3/envs/labram/bin/python"
MIREPY = "/home/lixinli/anaconda3/envs/mirepnet/bin/python"
def dependencies():
    from experiments.bidir import wcc_five_arm_001 as n, ce_rng_replay as replay
    from experiments.bidir import fixed_fewshot as fixed, wcc_final_preprocessing as prep
    from experiments.bidir import wcc_final_protocol as protocol
    from experiments.storage import RESULTS_ROOT, DATA_CACHE_ROOT, require_external_output, BNCI14001_SOURCE_ROOT
    return n,replay,fixed,prep,protocol,RESULTS_ROOT,DATA_CACHE_ROOT,require_external_output,BNCI14001_SOURCE_ROOT
def root():
    from experiments.storage import RESULTS_ROOT, require_external_output
    return require_external_output(RESULTS_ROOT / "bidir/wcc_oof_001_v1")
def frozen_config():
    from experiments.bidir import wcc_final_protocol as p
    return p.read(p.ROOT / "frozen.json")
def training_set(subject, seed):
    """Read raw EEG only for the 29 previously frozen training UIDs."""
    n,_,f,_,p,_,_,_,source = dependencies()
    if subject not in range(1,10) or seed not in SEEDS:
        raise ValueError("Unauthorized subject/seed")
    ref = n.ROOT / "runs" / DATASET / f"s{subject}_seed{seed}" / "cbramod" / "evaluation.json"
    record = p.read(ref)
    if (record["subject"],record["seed"],record["dataset"],record["scope"]) != (subject,seed,DATASET,"inner_validation"):
        raise ValueError("Unexpected source identity")
    uids = record["train_uids"]
    split = frozen_config()["splits"][f"{DATASET}:{subject-1}:{seed}"]
    if len(uids)!=29 or len(set(uids))!=29 or not set(uids)<=set(split["calibration_uids"]):
        raise ValueError("Invalid training whitelist")
    if f.uid_hash(uids)!=record["train_uid_sha256"] or f.sha(source/"manifest.json")!=split["source_manifest_sha256"]:
        raise ValueError("Source hash mismatch")
    wanted, rows = set(uids), {}
    with (source/"trials.csv").open(newline="") as stream:
        for index,row in enumerate(csv.DictReader(stream)):
            uid = row.get("trial_uid","")
            if uid not in wanted: continue
            subj = int(row.get("subject_zero_based",row.get("subject",-1)))
            if "subject_zero_based" not in row and subj>0: subj-=1
            if subj!=subject-1 or row.get("session")!="0train" or uid in rows:
                raise ValueError("Invalid source row")
            rows[uid] = (index,int(row["label_id"]))
    if set(rows)!=wanted: raise ValueError("Missing source UID")
    xmap = np.load(source/"X.npy",mmap_mode="r",allow_pickle=False)
    x = np.stack([xmap[rows[u][0],:,:1000] for u in uids])
    y = np.asarray([rows[u][1] for u in uids],dtype=np.int64)
    if x.shape!=(29,22,1000) or set(y.tolist())!={0,1}: raise ValueError("Unexpected data")
    return np.asarray(uids,dtype=str),x,y,dict(source_record_sha256=f.sha(ref),
        source_manifest_sha256=split["source_manifest_sha256"],train_uid_sha256=record["train_uid_sha256"])

def folds(y,seed):
    pairs=list(StratifiedKFold(n_splits=3,shuffle=True,random_state=seed).split(np.zeros(len(y)),y))
    ids=np.full(len(y),-1,dtype=np.int64)
    for k,(a,b) in enumerate(pairs):
        if set(a)&set(b) or set(y[a])!={0,1} or set(y[b])!={0,1} or np.any(ids[b]!=-1):
            raise ValueError("Invalid stratification")
        ids[b]=k
    if np.any(ids<0): raise ValueError("Missing fold")
    return pairs,ids

def mire_prepare(folder):
    from models import get_adapter
    from experiments.bidir.mirepnet_preprocessing import prepare_teacher
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1: torch.set_num_interop_threads(1)
    cfg=json.loads((folder/"config.json").read_text())
    adapter=get_adapter("mirepnet",device="cpu",**cfg)
    with np.load(folder/"raw.npz",allow_pickle=False) as d:
        a,b,ea=prepare_teacher(DATASET,dict(x_cal_raw=d["train"],x_test_raw=d["hold"]),adapter)
    np.savez(folder/"prepared.npz",train=adapter.preprocess(a).numpy(),hold=adapter.preprocess(b).numpy())
    (folder/"ea.json").write_text(json.dumps(dict(ea_sha256=ea)))

def prepare(model,adapter,split):
    _,_,f,prep,_,_,cache,external,_=dependencies()
    if model!="mirepnet": return prep.prepare_input(model,DATASET,split,adapter)
    tmp=external(cache/"wcc_oof_001_v1"/"temporary")
    tmp.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fold_",dir=tmp) as td:
        folder=Path(td)
        np.savez(folder/"raw.npz",train=split["x_cal_raw"],hold=split["x_test_raw"])
        (folder/"config.json").write_text(json.dumps(adapter.cfg))
        subprocess.run([MIREPY,"-B","-m","experiments.bidir.run_wcc_oof_001","--mode","prepare-mire",
                        "--folder",str(folder)],cwd=f.ROOT,check=True)
        with np.load(folder/"prepared.npz",allow_pickle=False) as d:
            a,b=torch.from_numpy(d["train"].copy()),torch.from_numpy(d["hold"].copy())
        details=json.loads((folder/"ea.json").read_text())
    return a,b,dict(policy="reference_mirepnet_filter_and_fold_training_EA",**details,fit_trials="fold_train_only")

def job_folder(subject,seed):
    return root()/f"s{subject}_seed{seed}"

def valid(subject,seed,model,verify_source=False):
    from experiments.bidir import fixed_fewshot as f
    folder=job_folder(subject,seed)
    npz,meta=folder/(model+".npz"),folder/(model+".json")
    if not npz.exists() or not meta.exists(): return False
    rec=json.loads(meta.read_text())
    if (rec["subject"],rec["seed"],rec["model"],rec["npz_sha256"])!=(subject,seed,model,f.sha(npz)):
        raise ValueError("Invalid output identity: "+str(meta))
    with np.load(npz,allow_pickle=False) as d:
        uid,y,logits,fold_id=[d[k] for k in ("uid","y","logits","fold")]
    if uid.shape!=(29,) or y.shape!=(29,) or logits.shape!=(29,2) or fold_id.shape!=(29,):
        raise ValueError("Invalid shapes")
    if len(set(uid.tolist()))!=29 or not np.isfinite(logits).all() or set(y.tolist())!={0,1}:
        raise ValueError("Invalid values")
    if not np.array_equal(fold_id,folds(y,seed)[1]): raise ValueError("Fold mismatch")
    if verify_source:
        u,_,yy,_=training_set(subject,seed)
        if not np.array_equal(uid,u) or not np.array_equal(y,yy): raise ValueError("Source mismatch")
    return True

def worker(subject,seed,model,gpu):
    n,replay,f,_,_,_,_,_,_=dependencies()
    from experiments.bidir.run_wcc_final import _setup_device
    device=_setup_device(gpu)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    folder=job_folder(subject,seed)
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/(model+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if valid(subject,seed,model): return
        uid,x,y,source=training_set(subject,seed)
        pairs,fold_id=folds(y,seed)
        frozen=frozen_config()
        if model in n.TEACHERS:
            cfg=n.opt_config(n.entry(frozen,model,"ifnet")["teacher"])
            ref=n.teacher_ref(frozen,model,subject,seed)
        else:
            cfg=n.opt_config(n.entry(frozen,"neurogpt",model)["student"])
            ref=n.student_ref(frozen,model,subject,seed)
        if cfg["batch_size"]!=int(ref["parameters"]["batch_size"]):
            raise ValueError("Native reference batch mismatch")
        logits=np.full((len(y),2),np.nan,dtype=np.float32)
        traces=[]
        for k,(a,b) in enumerate(pairs):
            split=dict(x_cal_raw=x[a],x_test_raw=x[b],y_cal=y[a],y_test=y[b])
            order_seed=seed+1009*(k+1)
            adapter,net,rng,init=replay.build(model,DATASET,split,2,seed,device,ref,frozen["protocol"])
            train,hold,details=prepare(model,adapter,split)
            train,hold=train.to(device),hold.to(device)
            labels=torch.as_tensor(y[a],dtype=torch.long,device=device)
            gen=torch.Generator(device="cpu").manual_seed(order_seed+int(frozen["protocol"]["shuffle_seed_offset"]))
            orders=[torch.randperm(len(a),generator=gen).to(device) for _ in range(100)]
            opt=n.optimizer(net,cfg)
            start=time.monotonic()
            for ep,order in enumerate(orders):
                net.train()
                for ix in order.split(cfg["batch_size"]):
                    opt.zero_grad(set_to_none=True)
                    with rng.use(len(ix)):
                        z=adapter.forward(net,train[ix])[1]
                        torch.nn.functional.cross_entropy(z,labels[ix],label_smoothing=cfg["label_smoothing"]).backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip_grad_norm"],error_if_nonfinite=True)
                    opt.step()
                n.old.cross.cosine(opt,ep+1,100)
            net.eval()
            with torch.no_grad():
                pred=torch.cat([adapter.forward(net,chunk)[1] for chunk in hold.split(cfg["batch_size"])])
            logits[b]=pred.detach().cpu().numpy()
            if not np.isfinite(logits[b]).all(): raise ValueError("Nonfinite logits")
            traces.append(dict(fold=k,order_seed=order_seed,train_uid_sha256=f.uid_hash(uid[a].tolist()),
                hold_uid_sha256=f.uid_hash(uid[b].tolist()),train_n=len(a),hold_n=len(b),
                preprocessing=details,initial_model_sha256=init["initial_model_sha256"],
                train_input_sha256=f.array_sha(train.cpu().numpy()),hold_input_sha256=f.array_sha(hold.cpu().numpy()),
                order_sha256=f.array_sha(torch.stack(orders).cpu().numpy()),train_seconds=time.monotonic()-start))
            del net,adapter,rng,train,hold,opt,labels,orders
            torch.cuda.empty_cache()
        path=folder/(model+".npz")
        n.save_npz(path,uid=uid,y=y,logits=logits,fold=fold_id)
        n.write_json(folder/(model+".json"),dict(subject=subject,seed=seed,model=model,dataset=DATASET,
            scope="training_29_only",npz_sha256=f.sha(path),source=source,
            protocol="stratified_3fold_shuffle_seed_v1",epochs=100,optimizer=cfg,
            code_sha256=f.sha(__file__),frozen_sha256=f.sha(n.protocol.ROOT/"frozen.json"),folds=traces))
        if not valid(subject,seed,model): raise ValueError("Post-write validation failed")
        print("COMPLETE",subject,seed,model,flush=True)

def tasks():
    return [(s,seed,m) for s in range(1,10) for seed in SEEDS for m in MODELS]

def queue():
    from experiments.bidir.queue_wcc_final import RESOURCE_LOCK,eligible_gpus,settings,shared_workers,snapshot
    from experiments.bidir.queue_utils import pid_start
    from experiments.bidir import wcc_five_arm_001 as n
    if os.getpriority(os.PRIO_PROCESS,0)<10: raise ValueError("Launch with nice -n 10")
    output=root()
    output.mkdir(parents=True,exist_ok=True)
    logs=output/"logs"
    logs.mkdir(exist_ok=True)
    policy=settings()
    if policy["shared_workers_limit"]>10: policy=dict(policy,shared_workers_limit=10)
    active,failed,attempts={ },[],{}
    with (output/"queue.lock").open("a") as qlock:
        fcntl.flock(qlock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            for pid,(proc,task,gpu,stream) in list(active.items()):
                code=proc.poll()
                if code is None: continue
                stream.close()
                del active[pid]
                if code or not valid(*task):
                    attempts[task]=attempts.get(task,0)+1
                    if attempts[task]>=2: failed.append(dict(task=task,code=code))
            done=[t for t in tasks() if valid(*t)]
            running=[entry[1] for entry in active.values()]
            pending=[t for t in tasks() if t not in done and t not in running and attempts.get(t,0)<2]
            n.write_json(output/"status.json",dict(completed=len(done),total=len(tasks()),active=running,
                pending=len(pending),failed=failed,updated=time.time(),policy=policy))
            if failed and not active: raise RuntimeError("Repeated failures: "+repr(failed))
            if not pending and not active:
                if len(done)!=len(tasks()): raise RuntimeError("Incomplete queue")
                print("QUEUE COMPLETE",flush=True)
                return
            if pending and not failed:
                with RESOURCE_LOCK.open("a") as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    workers=shared_workers()
                    for pid,(_,_,gpu,_) in active.items():
                        workers.setdefault(pid,dict(gpu=gpu,start=pid_start(pid),folder=str(output)))
                    choices=eligible_gpus(snapshot(),workers,policy)
                    if len(workers)<policy["shared_workers_limit"] and choices:
                        task,gpu=pending[0],choices[0]["gpu"]
                        subject,seed,model=task
                        folder=job_folder(subject,seed)
                        folder.mkdir(parents=True,exist_ok=True)
                        name=f"s{subject}_seed{seed}_{model}_{time.time_ns()}.log"
                        stream=(logs/name).open("x")
                        cmd=["nice","-n","10",LABPY,"-u","-B","-m",
                             "experiments.bidir.run_wcc_oof_001","--mode","worker",
                             "--subject",str(subject),"--seed",str(seed),"--model",model,
                             "--gpu",str(gpu),"--folder",str(folder)]
                        proc=subprocess.Popen(cmd,cwd=n.fixed.ROOT,stdout=stream,stderr=subprocess.STDOUT,
                                              env=os.environ.copy())
                        active[proc.pid]=(proc,task,gpu,stream)
                        n.write_json(logs/(name+".json"),dict(task=task,gpu=gpu,policy=policy,
                            selected=choices[0],pid=proc.pid,timestamp=time.time()))
                        print("LAUNCH",task,gpu,proc.pid,flush=True)
                        time.sleep(3)
                        continue
            time.sleep(10)

def verify():
    count=0
    for subject in range(1,10):
        for seed in SEEDS:
            reference=None
            for model in MODELS:
                if not valid(subject,seed,model,verify_source=True):
                    raise ValueError(f"Missing {subject} {seed} {model}")
                with np.load(job_folder(subject,seed)/(model+".npz"),allow_pickle=False) as d:
                    signature=tuple(d[k].tobytes() for k in ("uid","y","fold"))
                if reference is not None and signature!=reference:
                    raise ValueError("Model alignment mismatch")
                reference=signature
                count+=1
    print("VERIFIED",count,"model-subject-seed records",flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",required=True,choices=("queue","worker","verify","prepare-mire"))
    parser.add_argument("--subject",type=int)
    parser.add_argument("--seed",type=int)
    parser.add_argument("--model",choices=MODELS)
    parser.add_argument("--gpu",type=int)
    parser.add_argument("--folder",type=Path)
    args=parser.parse_args()
    if args.mode=="queue": queue()
    elif args.mode=="worker": worker(args.subject,args.seed,args.model,args.gpu)
    elif args.mode=="verify": verify()
    else: mire_prepare(args.folder)

if __name__=="__main__":
    main()
