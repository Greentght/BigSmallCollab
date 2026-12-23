"""MI-only pre-window KD sweep with shared W and a learned student Linear."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[key]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"

import argparse, fcntl, time
from copy import deepcopy
import numpy as np
import torch
from torch.nn import functional as F
from experiments.bidir import wcc_linear_alignment_inner as a
from experiments.bidir import wcc_linear_aggregate as l
from experiments.bidir import wcc_head_controls as b
from experiments.bidir import wcc_post_tune_inner as post
from experiments.storage import RESULTS_ROOT, require_external_output
from collab.all45_nocam_vs_kd import take
from collab.direct_fc_kd import effective_kd_weight
from collab.window_class_cam_kd import WindowClassCAMKDLoss

f=a.f
check=a.check
read=a.read
ROOT=require_external_output(RESULTS_ROOT/"bidir/wcc_linear_pre_sweep_v2")
# KD, auxiliary CE, temperature, shared CAM W LR multiplier, Linear LR multiplier.
GRID=((.5,1,4,1,1),(.1,1,4,1,1),(.25,1,4,1,1),(1,1,4,1,1),
      (.5,.5,4,1,1),(.5,2,4,1,1),(.5,1,1,1,1),(.5,1,2,1,1),
      (.5,1,4,1,.25),(.5,1,4,1,4),(.5,1,4,.5,1),(.5,1,4,2,1),
      (.25,1,4,1,4),(.25,.5,2,1,1),(.25,1,4,2,1))
ALPHAS=tuple(j/20 for j in range(2,21))
def jobs(): return [("BNCI2014001",s,z) for s in range(1,10) for z in (666,667,668)]
def folder(job):
    ds,s,z=job
    return ROOT/"runs"/ds/f"s{s}_seed{z}"
def context():
    m,x,old,orig=a.context()
    check(read(a.ROOT/"manifest.json")==orig,"Alignment manifest changed")
    pm=read(post.ROOT/"manifest.json")
    check(pm["source_identity"]==f.digest(orig) and pm["source_manifest_sha"]==f.sha(a.ROOT/"manifest.json"),"Teacher cache source changed")
    files=("wcc_linear_pre_sweep","queue_wcc_linear_pre_sweep")
    doc=dict(scope="MI_001_calibration_inner_only",jobs=[list(j) for j in jobs()],
             grid=[list(v) for v in GRID],alphas=list(ALPHAS),epochs=100,
             source_identity=f.digest(orig),source_manifest_sha=f.sha(a.ROOT/"manifest.json"),
             cache_manifest_sha=f.sha(post.ROOT/"manifest.json"),cache_identity=f.digest(pm),
             code={"experiments/bidir/"+n+".py":f.sha(f.ROOT/("experiments/bidir/"+n+".py")) for n in files},
             design="shared CAM W + student learned Linear; native CE + aux CE + pre window KL",
             selection="BA subject mean of three seeds, LOSO; 1e-10 ties default then alpha nearest .5 then index then smaller alpha",
             torch=str(torch.__version__),numpy=str(np.__version__))
    return m,x,old,doc
def prepare():
    check(len(set(GRID))==15 and len(jobs())==27 and all(v[0]>0 and v[1]>0 for v in GRID),"Grid")
    for n in ("wcc_linear_pre_sweep","queue_wcc_linear_pre_sweep"):
        p=f.ROOT/("experiments/bidir/"+n+".py"); compile(p.read_text(),str(p),"exec")
    *_,doc=context()
    ROOT.mkdir(parents=True,exist_ok=True)
    path=ROOT/"manifest.json"
    if path.exists(): check(read(path)==doc,"Manifest changed")
    else: f.write_json(path,doc)
    print("prepared",len(jobs()),len(GRID),f.digest(doc),flush=True)
def valid(path,identity):
    if not (path/"done.json").exists(): return False
    d=read(path/"done.json")
    check(d["identity"]==identity and d["sha"]==f.sha(path/"scores.npz"),"Candidate changed")
    return True
def complete(job,identity):
    p=folder(job)/"complete.json"
    if not p.exists(): return False
    d=read(p)
    check(d["identity"]==identity and d["job"]==list(job),"Group changed")
    return all(valid(folder(job)/str(i),identity) for i in range(len(GRID)))
def teacher_cache(job,doc,split,device,baseline):
    ds,s,z=job
    d=post.CACHE/"teacher_targets"/ds/f"s{s}_seed{z}"
    meta=read(d/"manifest.json")
    key=f.digest(dict(identity=doc["cache_identity"],train=split["train"],source=split["source"],job=list(job)))
    check(meta["key"]==key and meta["sha"]==f.sha(d/"targets.pt") and meta["train_uids"]==split["train"],"Cache identity")
    data=torch.load(d/"targets.pt",map_location=device,weights_only=True)
    targets=data["targets"]
    tr=meta["trace"]
    check(f.array_sha(targets.cpu().numpy())==tr["targets_sha"]==baseline["teacher"]["targets_sha"],"Teacher target mismatch")
    check(tr["aggregate_sha"]==baseline["teacher"]["aggregate_sha"],"Teacher aggregate mismatch")
    check(tr["teacher_prediction_differences"]==0 and tr["teacher_prediction_max_abs"]<1e-6,"Teacher prediction mismatch")
    return targets,dict(trace=tr,cache_sha=meta["sha"],cache_key=key)
def train(ci,entry,start,device,seed,orders,y,weight,targets):
    kd,aux_weight,temp,wm,lm=GRID[ci]
    cfg,mod=entry["student"],entry["module"]
    original,forward,original_rng,train_x,val,_=start
    net,rng=deepcopy(original),deepcopy(original_rng)
    k=targets.shape[1]
    head=b.wcc.receiver(net,"ifnet","cam",k,seed,train_x.shape[-1],4).to(device)
    with torch.random.fork_rng(devices=[]): agg=l.Aggregate(k).to(device)
    opt=b.optimizer(net,cfg)
    base=cfg["lr"]*mod["head_lr_mult"]*max(1.,mod["low_shot_lr_ref_trials"]/len(y))
    hp=list(head.parameters()); ap=list(agg.parameters())
    if wm==lm:
        opt.add_param_group(dict(params=hp+ap,lr=base*wm,base_lr=base*wm))
    else:
        opt.add_param_group(dict(params=hp,lr=base*wm,base_lr=base*wm))
        opt.add_param_group(dict(params=ap,lr=base*lm,base_lr=base*lm))
    clip=list(net.parameters())+hp+ap
    crit=WindowClassCAMKDLoss(temp,4,mod["use_entropy_gate"])
    trace=dict(candidate=ci,parameters=list(GRID[ci]),head_init=f.state_hash(head),
               initial_aggregate_sha=f.state_hash(agg),head_lr=base*wm,linear_lr=base*lm,updates=0)
    t=time.monotonic()
    for ep,order in enumerate(orders):
        net.train()
        lam=effective_kd_weight(ep+1,kd,mod["warmup_epochs"],mod["ramp_epochs"])
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)): native=forward(net,train_x[idx])
            _,maps=take(head,len(idx))
            maps=F.adaptive_avg_pool1d(maps,4)
            aux=agg(maps)
            loss=F.cross_entropy(native,y[idx],weight=weight,label_smoothing=cfg["label_smoothing"])
            loss=loss+aux_weight*F.cross_entropy(aux,y[idx],weight=weight)
            if lam:
                dist,_=crit(targets[idx],maps,compute_diagnostics=False)
                loss=loss+lam*dist
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clip,cfg["clip_grad_norm"],error_if_nonfinite=True)
            opt.step()
            trace["updates"]+=1
        b.cross.cosine(opt,ep+1,100)
    torch.cuda.synchronize(device)
    trace.update(train_seconds=time.monotonic()-t,final_aggregate_sha=f.state_hash(agg))
    net.eval(); head.eval(); agg.eval()
    parts={"main":[],"aux":[]}
    with torch.no_grad():
        for chunk in val.split(cfg["batch_size"]):
            native=forward(net,chunk)
            _,maps=take(head,len(chunk))
            aux=agg(F.adaptive_avg_pool1d(maps,4))
            parts["main"].append(native.cpu()); parts["aux"].append(aux.cpu())
    head.close()
    return {k:torch.cat(v).numpy() for k,v in parts.items()},trace
def run(job,ctx,device):
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    ds,s,z=job
    m,x,old,doc=ctx
    identity=f.digest(doc)
    check(a.valid(job,doc["source_identity"]),"Original alignment incomplete")
    source=read(a.folder(job)/"evaluation.json")
    split=a.prior.calibration((ds,s-1,z),m)
    check(source["train"]==split["train"] and source["val"]==split["val"] and source["source"]==split["source"],"Split mismatch")
    y=torch.tensor(split["y_cal"],dtype=torch.long,device=device)
    k=len(np.unique(split["y_cal"]))
    w=b.erp.class_weights(split["y_cal"],k,False)
    weight=None if w is None else torch.tensor(w,device=device,dtype=torch.float)
    gen=torch.Generator().manual_seed(z+m["protocol"]["shuffle_seed_offset"])
    orders=[torch.randperm(len(y),generator=gen).to(device) for _ in range(100)]
    check(f.array_sha(torch.stack(orders).cpu().numpy())==source["orders_sha"],"Order mismatch")
    targets,teacher=teacher_cache(job,doc,split,device,source)
    start=b.build(job,m,x,split,"ifnet",k,device)
    check(start[-1]==source["student"],"Student initialization mismatch")
    entry=old["parameters"]["tasks"][ds]["ifnet"]["dual"]
    seed=z+m["protocol"]["model_seed_offsets"]["ifnet"]+entry["module"]["head_seed_offset"]
    reference_net=deepcopy(start[0])
    reference_head=b.wcc.receiver(reference_net,"ifnet","cam",k,seed,start[3].shape[-1],4).to(device)
    expected_head_sha=f.state_hash(reference_head)
    reference_head.close()
    del reference_head,reference_net
    out=folder(job); out.mkdir(parents=True,exist_ok=True)
    with np.load(a.folder(job)/"predictions.npz",allow_pickle=False) as data:
        check(data["uids"].astype(str).tolist()==split["val"] and np.array_equal(data["y"],split["y_test"]),"Validation mismatch")
        default={h:data["pre_"+h].copy() for h in ("main","aux")}
    for ci in range(len(GRID)):
        path=out/str(ci)
        if valid(path,identity): continue
        if ci==0:
            scores=default
            trace=dict(candidate=0,parameters=list(GRID[0]),reused=True,
                       source_completion_sha=f.sha(a.folder(job)/"completion.json"),
                       source_predictions_sha=f.sha(a.folder(job)/"predictions.npz"),
                       original_trace=source["arms"]["pre"])
        else:
            scores,trace=train(ci,entry,start,device,seed,orders,y,weight,targets)
            check(trace["head_init"]==expected_head_sha and
                  trace["initial_aggregate_sha"]==source["arms"]["pre"]["initial_aggregate_sha"] and
                  trace["updates"]==source["arms"]["pre"]["updates"],"Student head or update mismatch")
        check(all(np.isfinite(v).all() for v in scores.values()),"Nonfinite scores")
        path.mkdir(parents=True,exist_ok=True)
        tmp=path/"scores.tmp.npz"
        np.savez_compressed(tmp,**scores,y=split["y_test"],uids=np.asarray(split["val"]))
        tmp.replace(path/"scores.npz")
        f.write_json(path/"done.json",dict(identity=identity,job=list(job),trace=trace,sha=f.sha(path/"scores.npz")))
        print("candidate",job,ci,flush=True)
    f.write_json(out/"complete.json",dict(identity=identity,job=list(job),teacher=teacher,
        student=start[-1],orders_sha=source["orders_sha"],source=split["source"],
        train_uid_sha=f.digest(split["train"]),val_uid_sha=f.digest(split["val"]),
        source_completion_sha=f.sha(a.folder(job)/"completion.json")))
def worker(gpu,indices):
    ctx=context()
    check(read(ROOT/"manifest.json")==ctx[-1],"Manifest changed")
    device=b.wcc._setup_device(gpu)
    torch.empty(1,device=device)
    identity=f.digest(ctx[-1])
    for i in indices:
        job=jobs()[i]; out=folder(job); out.mkdir(parents=True,exist_ok=True)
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
