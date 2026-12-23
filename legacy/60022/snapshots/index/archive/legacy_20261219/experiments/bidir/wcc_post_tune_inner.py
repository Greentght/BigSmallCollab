"""Balanced C-only Linear post-alignment search on calibration validation."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[key]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse
import fcntl
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from copy import deepcopy
from experiments.bidir import wcc_linear_alignment_inner as a
from experiments.bidir import wcc_linear_aggregate as l
from experiments.bidir import wcc_head_controls as b
from experiments.storage import RESULTS_ROOT, DATA_CACHE_ROOT, REPORTS_ROOT, require_external_output, require_report_output
from collab.all45_nocam_vs_kd import take
from collab.direct_fc_kd import effective_kd_weight

f=a.f
check=a.check
read=a.read
ROOT=require_external_output(RESULTS_ROOT/"bidir/wcc_post_tune_inner_v2")
CACHE=require_external_output(DATA_CACHE_ROOT/"wcc_post_tune_inner_v2")
REPORT=require_report_output(REPORTS_ROOT/"wcc_post_tune_inner_v2"/"report.md").parent
GRID=((4,.5,1,1),(4,.25,.5,.5),(4,1,.25,2),(4,.1,0,5),
      (1,.5,.5,2),(1,.25,1,5),(1,1,0,1),(1,.1,.25,.5),
      (2,.5,.25,5),(2,.25,0,2),(2,1,1,.5),(2,.1,.5,1),
      (8,.5,0,.5),(8,.25,.25,1),(8,1,.5,5),(8,.1,1,2),
      (4,.25,1,.1),(1,.1,0,.1),(2,1,.5,.1),(8,.5,.25,.1))
ALPHAS=tuple(i/10 for i in range(11))
def jobs(): return a.jobs()
def folder(job):
    ds,s,z=job
    return ROOT/"runs"/ds/("s%d_seed%d"%(s,z))
def context():
    m,x,old,old_doc=a.context()
    check(read(a.ROOT/"manifest.json")==old_doc,"Original alignment manifest drift")
    files=("wcc_post_tune_inner","queue_wcc_post_tune_inner","report_wcc_post_tune_inner")
    doc=dict(scope="calibration_inner_only",jobs=[list(j) for j in jobs()],grid=[list(v) for v in GRID],
        alphas=list(ALPHAS),epochs=100,source_manifest_sha=f.sha(a.ROOT/"manifest.json"),
        source_identity=f.digest(old_doc),code={"experiments/bidir/"+n+".py":f.sha(f.ROOT/("experiments/bidir/"+n+".py")) for n in files},
        selection="BA; seed means per subject, equal subjects; tolerance 1e-10; ties default 0 then alpha closest .5 then lower config then alpha",
        stability="LOSO selection on other subjects, all seeds; positive mean and all seed means against A and B, and majority jointly wins against both; unadjusted t CI",
        kd="post Linear KL T^2, original four-window gate sum per trial",torch=str(torch.__version__),numpy=str(np.__version__))
    return m,x,old,doc

def prepare():
    for name in ("wcc_post_tune_inner","queue_wcc_post_tune_inner","report_wcc_post_tune_inner"):
        path=f.ROOT/"experiments/bidir"/(name+".py")
        compile(path.read_text(),str(path),"exec")
    from itertools import combinations
    check(len(GRID)==20 and len(set(GRID))==20,"Invalid grid")
    for i,j in combinations(range(4),2):
        check({(v[i],v[j]) for v in GRID}=={(v[i],v[j]) for v in __import__('itertools').product(*[set(r[k] for r in GRID) for k in range(4)])},"Incomplete pair coverage")
    *_,doc=context()
    ROOT.mkdir(parents=True,exist_ok=True)
    path=ROOT/"manifest.json"
    if path.exists(): check(read(path)==doc,"Manifest changed")
    else: f.write_json(path,doc)
    print("prepared",len(jobs()),len(GRID),f.digest(doc),flush=True)

def valid(path,identity):
    if not (path/"done.json").exists(): return False
    v=read(path/"done.json")
    check(v["identity"]==identity and v["sha"]==f.sha(path/"scores.npz"),"Changed candidate")
    return True

def teacher_for(job,ctx,split,device,orders,y,k,weight,identity):
    ds,s,z=job
    m,x,old,doc=ctx
    baseline=read(a.folder(job)/"evaluation.json")
    directory=require_external_output(CACHE/"teacher_targets"/ds/("s%d_seed%d"%(s,z)))
    directory.mkdir(parents=True,exist_ok=True)
    meta=directory/"manifest.json"; path=directory/"targets.pt"
    key=f.digest(dict(identity=identity,train=split["train"],source=split["source"],job=list(job)))
    with (directory/"cache.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if meta.exists():
            rec=read(meta)
            check(rec["key"]==key and rec["sha"]==f.sha(path),"Changed teacher cache")
            data=torch.load(path,map_location=device,weights_only=True)
            targets=data["targets"]
            agg=l.Aggregate(k).to(device)
            agg.load_state_dict(data["aggregate"])
            agg.requires_grad_(False).eval()
            trace=rec["trace"]
        else:
            t=time.monotonic()
            entry=old["parameters"]["tasks"][ds]["ifnet"]["dual"]
            targets,pred,agg,trace=l.teacher(job,m,x,split,device,entry,orders,y,k,weight)
            trace["teacher_seconds"]=time.monotonic()-t
            with np.load(a.l.directory(job)/"predictions.npz",allow_pickle=False) as ref:
                before=ref["teacher"]; after=pred.cpu().numpy()
                trace["teacher_prediction_max_abs"]=float(np.max(np.abs(before-after)))
                trace["teacher_prediction_differences"]=int((before.argmax(1)!=after.argmax(1)).sum())
            tmp=directory/"targets.tmp.pt"
            torch.save(dict(targets=targets.cpu(),aggregate={n:v.detach().cpu() for n,v in agg.state_dict().items()}),tmp)
            tmp.replace(path)
            f.write_json(meta,dict(key=key,sha=f.sha(path),trace=trace,train_uids=split["train"]))
        check(f.array_sha(targets.cpu().numpy())==baseline["teacher"]["targets_sha"]==trace["targets_sha"],"Teacher targets differ from baseline")
        check(f.state_hash(agg)==baseline["teacher"]["aggregate_sha"]==trace["aggregate_sha"],"Teacher aggregate differs")
        check(trace["teacher_prediction_differences"]==0 and trace["teacher_prediction_max_abs"]<1e-6,"Teacher predictions differ")
    return targets,agg,trace

def train(ci,entry,start,device,seed,orders,y,weight,targets,teacher_agg):
    temp,lam_max,aux_weight,lr_mult=GRID[ci]
    cfg,mod=entry["student"],entry["module"]
    original,forward,original_rng,train_x,val,_=start
    net,rng=deepcopy(original),deepcopy(original_rng)
    k=targets.shape[1]
    head=b.wcc.receiver(net,"ifnet","cam",k,seed,train_x.shape[-1],4).to(device)
    with torch.random.fork_rng(devices=[]):
        agg=l.Aggregate(k).to(device)
    opt=b.optimizer(net,cfg)
    base=cfg["lr"]*mod["head_lr_mult"]*max(1.,mod["low_shot_lr_ref_trials"]/len(y))
    if lr_mult==1:
        params=list(head.parameters())+list(agg.parameters())
        opt.add_param_group(dict(params=params,lr=base,base_lr=base))
    else:
        params=list(head.parameters())+list(agg.parameters())
        opt.add_param_group(dict(params=head.parameters(),lr=base,base_lr=base))
        opt.add_param_group(dict(params=agg.parameters(),lr=base*lr_mult,base_lr=base*lr_mult))
    clip=list(net.parameters())+params
    trace=dict(candidate=ci,parameters=list(GRID[ci]),head_init=f.state_hash(head),
               initial_aggregate_sha=f.state_hash(agg),head_lr=base,aggregate_lr=base*lr_mult,updates=0)
    t=time.monotonic()
    for ep,order in enumerate(orders):
        net.train()
        lam=effective_kd_weight(ep+1,lam_max,mod["warmup_epochs"],mod["ramp_epochs"])
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)): native=forward(net,train_x[idx])
            _,maps=take(head,len(idx))
            maps=F.adaptive_avg_pool1d(maps,4)
            aux=agg(maps)
            loss=F.cross_entropy(native,y[idx],weight=weight,label_smoothing=cfg["label_smoothing"])
            loss=loss+aux_weight*F.cross_entropy(aux,y[idx],weight=weight)
            if lam:
                loss=loss+lam*a.post_loss(targets[idx],maps,teacher_agg,agg,temp)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clip,cfg["clip_grad_norm"],error_if_nonfinite=True)
            opt.step()
            trace["updates"]+=1
        b.cross.cosine(opt,ep+1,100)
    torch.cuda.synchronize(device)
    trace["train_seconds"]=time.monotonic()-t
    net.eval(); head.eval(); agg.eval()
    parts={s:[] for s in ("main","aux")}
    with torch.no_grad():
        for chunk in val.split(cfg["batch_size"]):
            native=forward(net,chunk)
            _,maps=take(head,len(chunk))
            aux=agg(F.adaptive_avg_pool1d(maps,4))
            parts["main"].append(native.cpu()); parts["aux"].append(aux.cpu())
    head.close()
    trace["final_aggregate_sha"]=f.state_hash(agg)
    return {k:torch.cat(v).numpy() for k,v in parts.items()},trace

def run(job,ctx,device):
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    t=time.monotonic()
    ds,s,z=job
    m,x,old,doc=ctx
    identity=f.digest(doc)
    check(a.valid(job,doc["source_identity"]),"Invalid original alignment")
    source=read(a.folder(job)/"evaluation.json")
    split=a.prior.calibration((ds,s-1,z),m) if ds in b.mi.DATASETS else b.inputs(job,m,x)
    check(source["train"]==split["train"] and source["val"]==split["val"] and source["source"]==split["source"],"Split mismatch")
    y=torch.tensor(split["y_cal"],dtype=torch.long,device=device)
    k=len(np.unique(split["y_cal"]))
    w=b.erp.class_weights(split["y_cal"],k,ds=="BNCI2014008")
    weight=None if w is None else torch.tensor(w,device=device,dtype=torch.float)
    protocol=m["protocol"] if ds in b.mi.DATASETS else x["parameters"]
    gen=torch.Generator().manual_seed(z+protocol["shuffle_seed_offset"])
    orders=[torch.randperm(len(y),generator=gen).to(device) for _ in range(100)]
    check(f.array_sha(torch.stack(orders).cpu().numpy())==source["orders_sha"],"Batch order changed")
    targets,agg,teacher_trace=teacher_for(job,ctx,split,device,orders,y,k,weight,identity)
    start=b.build(job,m,x,split,"ifnet",k,device)
    check(start[-1]==source["student"],"Student initialization or input changed")
    entry=old["parameters"]["tasks"][ds]["ifnet"]["dual"]
    seed=z+protocol["model_seed_offsets"]["ifnet"]+entry["module"]["head_seed_offset"]
    out=folder(job); out.mkdir(parents=True,exist_ok=True)
    with np.load(a.folder(job)/"predictions.npz",allow_pickle=False) as data:
        check(data["uids"].astype(str).tolist()==split["val"] and np.array_equal(data["y"],split["y_test"]),"Validation mismatch")
        default_main=data["post_main"].copy(); default_aux=data["post_aux"].copy()
    for ci in range(len(GRID)):
        path=out/str(ci)
        if valid(path,identity): continue
        scores,trace=train(ci,entry,start,device,seed,orders,y,weight,targets,agg)
        check(all(np.isfinite(v).all() for v in scores.values()),"Nonfinite validation")
        if ci==0:
            diff=max(float(np.max(np.abs(scores["main"]-default_main))),float(np.max(np.abs(scores["aux"]-default_aux))))
            same=all(np.array_equal(scores[h].argmax(1),v.argmax(1)) for h,v in (("main",default_main),("aux",default_aux)))
            trace["default_max_abs"]=diff
            check(diff<1e-6 and same,"Default C replay mismatch")
        path.mkdir(parents=True,exist_ok=True)
        tmp=path/"scores.tmp.npz"
        np.savez_compressed(tmp,**scores,y=split["y_test"],uids=np.asarray(split["val"]))
        tmp.replace(path/"scores.npz")
        f.write_json(path/"done.json",dict(identity=identity,job=list(job),trace=trace,sha=f.sha(path/"scores.npz")))
        print("candidate",job,ci,flush=True)
    f.write_json(out/"complete.json",dict(identity=identity,job=list(job),teacher=teacher_trace,
         student=start[-1],class_weights=None if w is None else w.tolist(),orders_sha=source["orders_sha"],
         seconds=time.monotonic()-t,train_uid_sha=f.digest(split["train"]),val_uid_sha=f.digest(split["val"])))

def complete(job,identity):
    path=folder(job)/"complete.json"
    if not path.exists(): return False
    v=read(path)
    check(v["identity"]==identity and v["job"]==list(job),"Changed group")
    return all(valid(folder(job)/str(ci),identity) for ci in range(len(GRID)))

def worker(gpu,indices):
    ctx=context()
    check(read(ROOT/"manifest.json")==ctx[-1],"Manifest drift")
    device=b.wcc._setup_device(gpu)
    torch.empty(1,device=device)
    identity=f.digest(ctx[-1])
    for i in indices:
        job=jobs()[i]
        out=folder(job); out.mkdir(parents=True,exist_ok=True)
        with (out/"run.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not complete(job,identity): run(job,ctx,device)
            check(complete(job,identity),"Incomplete group")
        print("done",job,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--worker",nargs="+",type=int)
    p.add_argument("--gpu",type=int)
    p.add_argument("--folder")
    args=p.parse_args()
    if args.prepare: prepare()
    elif args.worker:
        check(args.folder==str(ROOT),"Invalid worker root")
        worker(args.gpu,args.worker)
    else: p.error("Specify action")

