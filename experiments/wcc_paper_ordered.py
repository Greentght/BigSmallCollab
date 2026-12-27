"""Ordered four-task paper experiments. All data-dependent fits use calibration only."""
from __future__ import annotations
import argparse, collections, concurrent.futures, copy, csv, fcntl, hashlib, itertools, json, math, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from collab import cg_tkd
from collab.temporal_heads import take
from collab.temporal_schedule import effective_kd_weight, student_objective
from experiments import runtime, records, tkd, cg_tkd as native_cg
from experiments.registry import Registry, digest
from experiments.native_core import Native, fixed
from experiments.storage import DATA_CACHE_ROOT, RESULTS_ROOT

ROOT=RESULTS_ROOT/"queues"/"wccpord4_20261225"
CACHE=DATA_CACHE_ROOT/"paper-within-20261225"
DATA=("BNCI2014001","BNCI2014001-4","BNCI2014004","BNCI2015001")
TEACHERS=("mirepnet","cbramod","neurogpt")
STUDENTS=("ifnet","eegnet","adfcnn")
ARMS=("student_ce","P","Temporal-CE","B","C","S","R","P-Shuffle")

def read(p): return json.loads(Path(p).read_text())
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(v,sort_keys=True,allow_nan=False)+chr(10));os.replace(tmp,p)

def seeds(d,s):
    return (0,1,2) if d=="BNCI2015001" and s=="eegnet" else (666,667,668)

def plan(m,d,k,s,z):
    return Registry(selection=(m,d,k)).plan(m,d,k,s,z)

def reserve(teacher):
    from experiments.dispatch import RESOURCE_LOCK, eligible_gpus, settings, shared_workers, snapshot
    need=6144 if teacher=="cbramod" else 4096
    def acquire(gpu=None):
        RESOURCE_LOCK.parent.mkdir(parents=True,exist_ok=True)
        while True:
            with RESOURCE_LOCK.open("a") as lock:
                fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
                active=shared_workers()
                for f in (runtime.ARTIFACTS/"active").glob("*.json"):
                    pid=int(f.stem)
                    if Path(f"/proc/{pid}").exists():active[pid]=read(f)
                    else:f.unlink(missing_ok=True)
                choices=[c for c in eligible_gpus(snapshot(),active,settings(),gpu)
                         if c["free_mb"]>=max(8192,need+1024)]
                if choices and len(active)<settings()["shared_workers_limit"]:
                    g=choices[0]["gpu"];torch.cuda.set_device(g)
                    try:torch.empty(1,device=f"cuda:{g}")
                    except RuntimeError as e:
                        if "out of memory" not in str(e).lower():raise
                        torch.cuda.empty_cache()
                    else:
                        write(runtime.ARTIFACTS/"active"/f"{os.getpid()}.json",dict(gpu=g))
                        return torch.device(f"cuda:{g}")
            time.sleep(10)
    return acquire

def cached_teacher(t):
    teacher=t.names[0]
    fields=("probe_lr","probe_wd","probe_clip","probe_head_seed_offset","probe_optimizer","probe_lr_schedule","target_steps")
    signature=dict(dataset=t.d,subject=t.plan["subject"],seed=t.seed,teacher=teacher,
        native=t.plan["native"][teacher],probe={k:t.p[k] for k in fields},
        source=t.trace["source"],arrays=t.trace["arrays"],calibration_uids=t.trace["calibration_uids"],
        test_uids=t.trace["test_uids"],protocol=t.protocol,implementation="ordered_cg_tkd_teacher_v1")
    key=digest(signature);CACHE.mkdir(parents=True,exist_ok=True)
    path=CACHE/(key+".npz");meta=CACHE/(key+".json")
    with (CACHE/(key+".lock")).open("a") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        if path.exists() and meta.exists():
            m=read(meta)
            if digest(m["signature"])!=digest(signature) or m["sha256"]!=fixed.sha(path):raise ValueError("teacher cache identity")
            with np.load(path,allow_pickle=False) as a:
                series=a["series"].copy();pred=a["pred"].copy()
            if [fixed.array_sha(x) for x in series]!=m["target_hashes"]:raise ValueError("teacher cache targets")
            t.trace["models"][teacher]=m["trace"]
            return [torch.as_tensor(x,device=t.device) for x in series],torch.as_tensor(pred,device=t.device)
        if path.exists() or meta.exists():raise ValueError("incomplete teacher cache")
        series,pred=ORIGINAL_TEACHER(t)
        a=np.stack([x.detach().cpu().numpy() for x in series]);b=pred.detach().cpu().numpy()
        tmp=path.with_name(path.name+f".{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp,series=a,pred=b);os.replace(tmp,path)
        write(meta,dict(signature=signature,sha256=fixed.sha(path),target_hashes=[fixed.array_sha(x) for x in a],
                        trace=t.trace["models"][teacher]))
        return series,pred

ORIGINAL_TEACHER=tkd.teacher

def cached_csp(x,y,seed):
    key=digest(dict(x=fixed.array_sha(np.asarray(x)),y=fixed.array_sha(np.asarray(y)),seed=seed,kind="csp"))
    CACHE.mkdir(parents=True,exist_ok=True)
    path=CACHE/(key+".npz");meta=CACHE/(key+".json")
    with (CACHE/(key+".lock")).open("a") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        if path.exists() and meta.exists():
            m=read(meta)
            if m["sha256"]!=fixed.sha(path):raise ValueError("CSP cache checksum")
            with np.load(path,allow_pickle=False) as a:return a["prob"].copy(),a["fold"].copy(),m["info"]
        if path.exists() or meta.exists():raise ValueError("incomplete CSP cache")
        prob,fold,info=ORIGINAL_CSP(x,y,seed)
        tmp=path.with_name(path.name+f".{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp,prob=prob,fold=fold);os.replace(tmp,path)
        write(meta,dict(sha256=fixed.sha(path),info=info))
        return prob,fold,info
ORIGINAL_CSP=cg_tkd.crossfit_csp

def temporal_ce(t):
    p=t.p;n=Native(t,t.names[1])
    head=tkd.receiver(n.net,n.name,"cam",t.classes,t.seed+p["head_seed_offset"]+p["head_model_seed_offset"],
                      n.train.shape[-1],p["target_steps"]).to(t.device)
    n.attach(head.parameters(),p["aux_head_lr"])
    try:
        for epoch in range(1,n.epochs+1):
            weight=effective_kd_weight(epoch,p["kd_weight"],p["warmup_epochs"],p["ramp_epochs"])
            def objective(idx,z,ce):
                _,maps=take(head,len(idx))
                maps=F.adaptive_avg_pool1d(maps,p["target_steps"])
                labels=t.y[idx,None].expand(-1,p["target_steps"])
                auxiliary=F.cross_entropy(maps,labels)
                return student_objective(ce,auxiliary,weight)
            n.epoch(epoch,objective)
        n.net.eval();head.eval()
        main,aux=n.scores(n.test,lambda size:take(head,size)[0])
        fused,error=native_cg.folded_scores(n,head,main,aux)
        t.trace["temporal_ce"]=dict(auxiliary_supervision="mean of four per-window label CE",warmup_epochs=p["warmup_epochs"],ramp_epochs=p["ramp_epochs"],max_weight=p["kd_weight"],folded_error=error)
        return {"main":main,"aux":aux,"fused":fused}
    finally:head.close()

def ablation(t,arm):
    p=t.p
    prob,fold,info=cg_tkd.crossfit_csp(t.split["x_cal_raw"],t.split["y_cal"],t.seed)
    if arm=="R":
        seed=int.from_bytes(hashlib.sha256(f'{t.d}:{t.plan["subject"]-1}:{t.seed}:csp_v1'.encode()).digest()[:8],"little")
        rng=np.random.default_rng(seed)
        derangements=[p for p in itertools.permutations(range(4)) if all(i!=v for i,v in enumerate(p))]
        perm=np.array([derangements[int(rng.integers(len(derangements)))] for _ in range(len(prob))],dtype=np.int64)
        if np.any(perm==np.arange(4)):raise ValueError("R permutation fixed point")
        prob=np.take_along_axis(prob,perm,axis=1)
        t.trace["csp_permutation_sha256"]=fixed.array_sha(perm)
        t.trace["csp_permutation_seed"]=seed
    if arm=="S":
        prob,fold,info=channel_power(t.split["x_cal_raw"],t.split["y_cal"],t.seed)
    t.trace["ablation"]=dict(arm=arm,prob_sha256=fixed.array_sha(prob),fold_sha256=fixed.array_sha(fold),fit_scope="calibration_only")
    prob=torch.as_tensor(prob,dtype=torch.float32,device=t.device)
    series,pred=tkd.teacher(t)
    n=Native(t,t.names[1]);head=tkd.receiver(n.net,n.name,"cam",t.classes,
        t.seed+p["head_seed_offset"]+p["head_model_seed_offset"],n.train.shape[-1],p["target_steps"]).to(t.device)
    n.attach(head.parameters(),p["aux_head_lr"])
    try:
        for epoch in range(1,n.epochs+1):
            weight=effective_kd_weight(epoch,p["kd_weight"],p["warmup_epochs"],p["ramp_epochs"])
            def objective(idx,z,ce):
                _,maps=take(head,len(idx));target=series[epoch-1][idx]
                if arm=="B":
                    from collab.window_class_cam_kd import WindowClassCAMKDLoss
                    criterion=WindowClassCAMKDLoss(temperature=p["temperature"],target_steps=4,use_entropy_gate=p["use_entropy_gate"])
                    kd,_=criterion(target,maps,compute_diagnostics=False)
                else:
                    kd=cg_tkd.loss(target,maps,t.y[idx],prob[idx],temperature=p["temperature"],
                                   strength=0 if arm=="C" else p["csp_strength"])
                return student_objective(ce,kd,weight)
            n.epoch(epoch,objective)
        n.net.eval();head.eval()
        main,aux=n.scores(n.test,lambda size:take(head,size)[0])
        fused,error=native_cg.folded_scores(n,head,main,aux)
        return {t.names[0]:pred,"main":main,"aux":aux,"fused":fused}
    finally:head.close()

def channel_power(x,y,seed):
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    bands=cg_tkd._bands(x);y=np.asarray(y);classes=np.unique(y)
    features=[]
    for a in bands:
        bounds=np.linspace(0,a.shape[-1],5,dtype=int)
        features.append(np.stack([np.log(np.maximum(a[...,lo:hi].var(-1),1e-15))
                                  for lo,hi in zip(bounds[:-1],bounds[1:])],axis=1))
    feat=np.concatenate(features,axis=-1);out=np.zeros((len(y),4));fold=np.full(len(y),-1)
    for fi,(tr,te) in enumerate(StratifiedKFold(3,shuffle=True,random_state=seed).split(feat,y)):
        scaler=StandardScaler().fit(feat[tr].reshape(-1,feat.shape[-1]))
        a=scaler.transform(feat[tr].reshape(-1,feat.shape[-1]))
        b=scaler.transform(feat[te].reshape(-1,feat.shape[-1]))
        lda=LinearDiscriminantAnalysis(solver="lsqr",shrinkage="auto",priors=np.full(len(classes),1/len(classes))).fit(a,np.repeat(y[tr],4))
        pr=lda.predict_proba(b).reshape(len(te),4,len(classes))
        out[te]=pr[np.arange(len(te))[:,None],np.arange(4)[None,:],y[te,None]];fold[te]=fi
    return out,fold,dict(kind="electrode_mu_beta_logvariance")

def method(t,arm):
    tkd.teacher=cached_teacher
    cg_tkd.crossfit_csp=cached_csp
    try:
        if arm=="P":return native_cg.run(t)
        if arm=="Temporal-CE":return temporal_ce(t)
        if arm=="P-Shuffle":
            from experiments import cg_tkd_shuffle
            return cg_tkd_shuffle.run(t)
        return ablation(t,arm)
    finally:
        tkd.teacher=ORIGINAL_TEACHER;cg_tkd.crossfit_csp=ORIGINAL_CSP

def job_plan(arm,d,s,z,teacher,student):
    if arm=="student_ce":return plan("student_ce",d,student,s,z)
    if arm=="Temporal-CE":return plan("cg_tkd",d,f"mirepnet_{student}",s,z)
    return plan("cg_tkd",d,f"{teacher}_{student}",s,z)

def base_id(arm,d,s,z,teacher,student):
    return f"wccpord4_{arm.replace('-','')}_{d}_s{s:02d}_z{z}_{teacher}_{student}"

def existing(base):
    for i in range(100):
        rid=base if not i else base+f"_r{i}"
        folder=runtime.ARTIFACTS/"runs"/rid
        if (folder/"run_record.json").is_file() and read(folder/"run_record.json").get("status")=="succeeded":
            return rid
        if not folder.exists() and not (runtime.REPORTS/"runs"/f"{rid}.json").exists():return None
    raise RuntimeError("attempt limit")

def reuse_5001(job,p):
    arm,d,s,z,teacher,student=job
    if d!="BNCI2015001" or arm not in ("student_ce","P"):return None
    import glob
    from experiments.native_core import load_task
    suffix=f"{student}_s{s:02d}_seed{z}"
    pattern=("mi5001ceord*" if arm=="student_ce" else f"cgtk5001ord*{teacher}_")+suffix+"*"
    found=[]
    for name in glob.glob(str(runtime.ARTIFACTS/"runs"/pattern)):
        f=Path(name)
        if not (f/"run_record.json").is_file():continue
        record=records.read_run_record(f,validate_artifacts=False)
        if record["status"]!="succeeded":continue
        old=record["configuration"]["resolved_plan"]
        if any(old.get(k)!=p.get(k) for k in set(old)|set(p) if k not in ("source","source_config_sha256")):continue
        found.append((f,record))
    if not found:return None
    if len(found)!=1:raise ValueError(f"ambiguous historical result for {job}, found {len(found)}")
    f,record=found[0]
    for name in ("plan.json","split.json","trace.json","predictions.npz","completed.json","sources.json"):
        if fixed.sha(f/name)!=record["artifacts"][name]["sha256"]:raise ValueError(f"historical artifact {name}")
    old_sources=read(f/"sources.json")["files"]
    root=Path(__file__).resolve().parents[1]
    infrastructure={"experiments/offline.py","experiments/records.py","experiments/registry.py","experiments/runtime.py"}
    for name,expected in old_sources.items():
        if name.startswith(("collab/","experiments/")) and name.endswith(".py") and name not in infrastructure:
            if not (root/name).is_file():raise ValueError(f"historical training source missing: {name}")
            if fixed.sha(root/name)!=expected:
                if name!="experiments/mi.py":raise ValueError(f"historical training source differs: {name}")
                import ast,zipfile
                archive=read(f/"sources.json")["source_archive"]
                if fixed.sha(Path(archive["path"]))!=archive["sha256"]:raise ValueError("historical source archive checksum")
                with zipfile.ZipFile(archive["path"]) as z:
                    member=next(n for n in z.namelist() if n.endswith("/"+name) or n==name)
                    previous=z.read(member).decode()
                def canonical(src):
                    tree=ast.parse(src)
                    tree.body=[n for n in tree.body if not isinstance(n,ast.FunctionDef) or n.name not in {"_sha256_array","_fit_ea","_apply_ea"}]
                    return ast.dump(tree,include_attributes=False)
                if canonical(previous)!=canonical((root/name).read_text()):raise ValueError("historical MI source changed beyond unused helpers")
    trace=read(f/"trace.json");completed=read(f/"completed.json")
    key=digest(dict(dataset=d,subject=s,protocol=p["protocol"],source_config=p["config_sha256"]))
    # Cache the verified current raw split once per subject and protocol.
    CACHE.mkdir(parents=True,exist_ok=True)
    with (CACHE/("split_"+key+".lock")).open("a") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        splitfile=CACHE/("split_"+key+".json")
        if splitfile.exists():current=read(splitfile)
        else:
            task=load_task(p,torch.device("cpu"))
            current={k:task.trace[k] for k in ("source","arrays","calibration_uids","test_uids")}
            write(splitfile,current)
    if any(trace[k]!=current[k] for k in current):raise ValueError("historical split mismatch")
    with np.load(f/"predictions.npz",allow_pickle=False) as arrays:
        if digest({k:fixed.array_sha(arrays[k]) for k in arrays.files})!=completed["prediction_sha256"]:
            raise ValueError("historical prediction mismatch")
    for model,info in trace["models"].items():
        if model in TEACHERS:
            path=Path(info["pretrained_path"])
            stat=path.stat()
            weight_key=digest(dict(path=str(path),size=stat.st_size,mtime_ns=stat.st_mtime_ns))
            with (CACHE/("weight_"+weight_key+".lock")).open("a") as lock:
                fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
                wp=CACHE/("weight_"+weight_key+".json")
                if wp.exists():actual=read(wp)["sha256"]
                else:
                    actual=fixed.sha(path);write(wp,dict(sha256=actual))
            if actual!=info["pretrained_sha256"]:raise ValueError("historical teacher weight mismatch")
    receipt=dict(run_id=f.name,record_sha256=fixed.sha(f/"run_record.json"),prediction_sha256=completed["prediction_sha256"],
                 plan_sha256=p["config_sha256"],split_sha256=digest(current),status="verified")
    write(ROOT/"reuse"/(base_id(*job)+".json"),receipt)
    return f.name

def receipt(job,rid,kind):
    folder=runtime.ARTIFACTS/"runs"/rid
    rec=records.read_run_record(folder,validate_artifacts=False)
    if rec["status"]!="succeeded":raise ValueError("unsuccessful receipt")
    completed=read(folder/"completed.json")
    for name in ("completed.json","predictions.npz","plan.json","trace.json"):
        if fixed.sha(folder/name)!=rec["artifacts"][name]["sha256"]:raise ValueError(f"receipt checksum {name}")
    write(ROOT/"receipts"/(base_id(*job)+".json"),
          dict(job=job,run_id=rid,kind=kind,record_sha256=fixed.sha(folder/"run_record.json"),
               prediction_sha256=completed["prediction_sha256"],status="succeeded"))
    return rid

def execute_job(job):
    arm,d,s,z,teacher,student=job
    base=base_id(*job)
    prior=existing(base)
    if prior:return receipt(job,prior,"trained")
    p=job_plan(*job)
    reused=reuse_5001(job,p)
    if reused:
        print("REUSE",base,reused,flush=True);return receipt(job,reused,"historical")
    rid=next(base if not i else base+f"_r{i}" for i in range(100)
             if not (runtime.ARTIFACTS/"runs"/(base if not i else base+f"_r{i}")).exists())
    old_method,old_reserve=runtime.run_method,runtime.reserve
    runtime.reserve=reserve(teacher)
    if arm not in ("student_ce","teacher_ce_100"):
        runtime.run_method=lambda t:method(t,arm)
    try:
        print("START",rid,flush=True)
        runtime.execute(p,rid,None,True)
        print("DONE",rid,flush=True)
    finally:runtime.run_method,runtime.reserve=old_method,old_reserve
    return receipt(job,rid,"trained")

def all_jobs(arms):
    out=[]
    for arm in arms:
        for d in DATA:
            n=Registry(selection=("student_ce",d,"ifnet")).protocols[d]["num_subjects"]
            for s in range(1,n+1):
                if arm=="student_ce":
                    for student in STUDENTS:
                        for z in seeds(d,student):out.append((arm,d,s,z,"none",student))
                elif arm=="Temporal-CE":
                    for student in STUDENTS:
                        for z in seeds(d,student):out.append((arm,d,s,z,"none",student))
                else:
                    for teacher,student in itertools.product(TEACHERS,STUDENTS):
                        for z in seeds(d,student):out.append((arm,d,s,z,teacher,student))
    return out

def worker(job):
    log=ROOT/"logs"/(base_id(*job)+".log");log.parent.mkdir(parents=True,exist_ok=True)
    with log.open("a",buffering=1) as f:
        proc=subprocess.run([sys.executable,"-B","-u","-m","experiments.wcc_paper_ordered","--job",*map(str,job)],
                            stdout=f,stderr=subprocess.STDOUT)
    return job,proc.returncode

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--job",nargs=6);ap.add_argument("--workers",type=int,default=5)
    ap.add_argument("--stage",choices=("pilot","core","ablations"),default="pilot")
    a=ap.parse_args()
    if a.job:
        arm,d,s,z,t,u=a.job;execute_job((arm,d,int(s),int(z),t,u));return
    if not os.environ.get("TMUX"):raise RuntimeError("tmux required")
    ROOT.mkdir(parents=True,exist_ok=True)
    arms=ARMS[:3] if a.stage=="core" else ARMS[3:] if a.stage=="ablations" else ARMS
    jobs=all_jobs(arms)
    if a.stage=="pilot":
        jobs=[j for j in jobs if j[1:3]==(DATA[0],1) and j[3]==666
              and j[4] in ("none","mirepnet") and j[5]=="ifnet"]
        jobs += [("student_ce",DATA[0],1,666,"none","eegnet"),("student_ce",DATA[0],1,666,"none","adfcnn")]
        jobs += [("P",DATA[2],2,666,"cbramod","adfcnn"),
                 ("P",DATA[3],1,0,"mirepnet","eegnet"),
                 ("P",DATA[3],1,666,"cbramod","adfcnn")]
    with (ROOT/(a.stage+".lock")).open("a") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(ROOT/(a.stage+"_plan.json"),dict(jobs=jobs))
        failed=[]
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            for i,(job,rc) in enumerate(pool.map(worker,jobs),1):
                print(i,"/",len(jobs),job,"exit",rc,flush=True)
                if rc:failed.append([job,rc])
        write(ROOT/(a.stage+"_completion.json"),dict(total=len(jobs),failed=failed,status="PASS" if not failed else "INCOMPLETE"))
        if failed:raise RuntimeError(f"{len(failed)} failed jobs")
if __name__=="__main__":main()
