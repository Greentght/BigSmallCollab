"""Native MI CE and CSP mutual training. Each peer retains its own batch and RNG stream."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import fcntl,random
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from experiments.bidir import mi001_csp_features as old, mi001_csp_mutual as loss
from experiments.bidir import ce_rng_replay as replay, wcc_final_preprocessing as prep, wcc_head_controls as controls
from experiments.storage import RESULTS_ROOT, require_external_output

ROOT=require_external_output(RESULTS_ROOT/"bidir/mi001_csp_mutual_43_101_v1")
BIG=old.MODELS[:3]
SMALL=old.MODELS[3:]
def jobs():
    return [dict(arm="B",model=m,subject=s,seed=z) for s,z in old.JOBS for m in old.MODELS]+[
        dict(arm=a,big=b,small=n,subject=s,seed=z) for s,z in old.JOBS for b in BIG for n in SMALL for a in "CDEF"]
def parity_jobs():
    return [dict(arm="A",model=m,subject=1,seed=666) for m in old.MODELS]
def folder(j):
    s,z,a=j["subject"],j["seed"],j["arm"]
    if a=="A": return ROOT/"parity"/j["model"]/f"s{s}_seed{z}"
    if a=="B": return ROOT/"models"/j["model"]/f"s{s}_seed{z}"
    return ROOT/"pairs"/(j["big"]+"_"+j["small"])/f"s{s}_seed{z}"
def names(j):
    return [j["model"]] if j["arm"] in "AB" else [j["big"],j["small"]]
def oldfile(m,s,z):
    return old.ROOT/"features"/f"s{s}_seed{z}"/(m+".npz")
def identity(j):
    a,s,z=j["arm"],j["subject"],j["seed"]
    sources={m:old.f.sha(oldfile(m,s,z).with_suffix(".json")) for m in names(j)}
    dep={}
    if a in "CD":
        m=j["big"] if a=="C" else j["small"]
        p=folder(dict(arm="B",model=m,subject=s,seed=z))/"B.json"
        if not p.exists(): return None
        dep[m]=old.f.sha(p)
    return dict(job=j,old_metadata=sources,dependencies=dep,
        code=old.f.sha(__file__),loss=old.f.sha(loss.__file__),config=old.f.sha(loss.CONFIG_PATH),
        torch=str(torch.__version__),numpy=str(np.__version__))
def valid(j):
    p=folder(j); a=j["arm"]; meta=p/(a+".json"); data=p/(a+".npz")
    if not meta.exists() and not data.exists(): return False
    if not meta.exists() or not data.exists(): raise ValueError("Partial output "+str(p))
    r=old.p.read(meta)
    if r["identity"]!=identity(j) or r["sha256"]!=old.f.sha(data) or not r["complete"]:
        raise ValueError("Output identity mismatch "+str(p))
    if a=="A" and not r["parity"]["pass"]: raise ValueError("A parity failed")
    return True
def build(m,s,z,sp,device,aux):
    frozen=old.frozen()
    ref=old.ref_for(m,s,z,frozen)
    meta=old.p.read(oldfile(m,s,z).with_suffix(".json"))
    adapter,net,rng,trace=replay.build(m,old.DS,sp,2,z,device,ref,frozen["protocol"])
    controls.mi.validate_initial_trace(trace,m,ref)
    old.check(trace["initial_model_sha256"]==meta["initial"]["initial_model_sha256"],"initial drift")
    train,test,pp=prep.prepare_input(m,old.DS,sp,adapter)
    cfg=ref["parameters"]
    head=loss.make_csp_head(meta["dimensions"][0][1],z+930011+old.MODELS.index(m)*1000,device) if aux else None
    opt=controls.optimizer(net,dict(optimizer=cfg["optimizer_type"],**{k:cfg[k] for k in ("lr","weight_decay","optimizer_eps","optimizer_betas","clip_grad_norm","batch_size","label_smoothing")}))
    if head is not None: opt.add_param_group(dict(params=head.parameters(),base_lr=cfg["lr"]))
    captured=[]
    hook=old.classifier(net,m).register_forward_pre_hook(lambda mod,args:captured.append(args[0].flatten(1))) if aux else None
    return dict(net=net,adapter=adapter,rng=rng,train=train.to(device),test=test.to(device),head=head,opt=opt,
        cfg=cfg,captured=captured,hook=hook,trace=trace,preprocessing=pp,
        generator=torch.Generator().manual_seed(z+frozen["protocol"]["shuffle_seed_offset"]))
def forward(o,x):
    o["captured"].clear()
    logits=o["adapter"].forward(o["net"],x)[1]
    csp=o["head"](o["captured"][0]) if o["head"] is not None else None
    return logits,csp
def evaluate(o,values,device):
    net=o["net"]; head=o["head"]
    # Native max norm layers modify weight.data during eval. Restore only these
    # weights, and isolate RNG, so snapshots cannot change training trajectories.
    saved=[(m,m.weight.detach().clone()) for m in net.modules()
           if type(m).__name__ in ("LinearWithConstraint","Conv2dWithConstraint")]
    was=net.training
    result=[]
    try:
        net.eval()
        if head is not None: head.eval()
        with torch.random.fork_rng(devices=[device.index]),torch.no_grad():
            for x in values:
                ls,cs=[],[]
                for chunk in x.split(o["cfg"]["batch_size"]):
                    l,c=forward(o,chunk); ls.append(l.detach())
                    if c is not None: cs.append(c.detach())
                result.append((torch.cat(ls),torch.cat(cs) if cs else None))
    finally:
        with torch.no_grad():
            for m,w in saved: m.weight.copy_(w)
        net.train(was)
        if head is not None: head.train(was)
    return result
def subset(snapshot,idx):
    return tuple(v[idx] for v in snapshot)
def step(o,idx,objective):
    opt=o["opt"]; net=o["net"]; head=o["head"]
    opt.zero_grad(set_to_none=True)
    with o["rng"].use(len(idx)): l,c=forward(o,o["train"][idx])
    value=objective(l,c)
    if not torch.isfinite(value): raise FloatingPointError("nonfinite loss")
    value.backward()
    params=list(net.parameters())+([] if head is None else list(head.parameters()))
    torch.nn.utils.clip_grad_norm_(params,o["cfg"]["clip_grad_norm"],error_if_nonfinite=True)
    opt.step()
def run_job(j,device):
    if j not in jobs() and j not in parity_jobs(): raise ValueError("invalid job")
    device=torch.device(device)
    if device.type!="cuda" or os.getpriority(os.PRIO_PROCESS,0)<10: raise ValueError("CUDA and nice>=10 required")
    torch.cuda.set_device(device); torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1: torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    a,s,z=j["arm"],j["subject"],j["seed"]
    random.seed(z); np.random.seed(z); torch.random.default_generator.manual_seed(z); torch.cuda.manual_seed(z)
    p=folder(j); p.mkdir(parents=True,exist_ok=True)
    with (p/(a+".lock")).open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        if valid(j): return
        ident=identity(j)
        if ident is None: raise ValueError("missing B dependency")
        src,sp=old.split_for(s,z,old.frozen())
        raw=old.CACHE/"raw"/f"s{s}_seed{z}.npz"
        target=torch.as_tensor(loss.load_train_targets(s,z,sp["train"],sp["y_cal"],raw),device=device)
        y=torch.as_tensor(sp["y_cal"],dtype=torch.long,device=device)
        active_names=([j["small"]] if a=="C" else [j["big"]] if a=="D" else names(j))
        models={m:build(m,s,z,sp,device,a!="A") for m in active_names}
        snapshots={}
        if a in "CD":
            donor=j["big"] if a=="C" else j["small"]
            bp=folder(dict(arm="B",model=donor,subject=s,seed=z))
            bj=dict(arm="B",model=donor,subject=s,seed=z)
            if not valid(bj): raise ValueError("invalid B donor")
            with np.load(bp/"B.npz",allow_pickle=False) as d:
                np.testing.assert_array_equal(d["train_uid"].astype(str),np.asarray(sp["train"]).astype(str))
                snapshots[donor]=(torch.as_tensor(d["snapshot_logits"],device=device),torch.as_tensor(d["snapshot_csp"],device=device))
                prefix="big_" if a=="C" else "small_"
                donor_final={prefix+k:d[k].copy() for k in ("train_logits","test_logits","train_csp","test_csp")}
        arrays=dict(train_uid=np.asarray(sp["train"],dtype=str),test_uid=np.asarray(sp["val"],dtype=str),
            train_y=np.asarray(sp["y_cal"]),test_y=np.asarray(sp["y_test"]))
        saved_l=[];saved_c=[];diags={}
        for ep in range(1,101):
            current={}
            for m,o in models.items():
                current[m]=evaluate(o,[o["train"]],device)[0]
                o["net"].train()
                if o["head"] is not None: o["head"].train()
            if a=="B":
                snap=next(iter(current.values()))
                saved_l.append(snap[0].cpu().numpy()); saved_c.append(snap[1].cpu().numpy())
            if a in "CD":
                donor=j["big"] if a=="C" else j["small"]
                current[donor]=tuple(v[ep-1] for v in snapshots[donor])
            if a in "EF":
                b,n=j["big"],j["small"]
                _,_,diag=loss.mutual_losses(a,big_logits=current[b][0],small_logits=current[n][0],
                    big_csp=current[b][1],small_csp=current[n][1],target=target,labels=y,
                    big_snapshot=current[b],small_snapshot=current[n],epoch=ep)
                if a=="F":
                    for k,v in diag.items():
                        if torch.is_tensor(v): diags.setdefault(k,[]).append(v.cpu().numpy())
            for m,o in models.items():
                order=torch.randperm(len(y),generator=o["generator"]).to(device)
                for idx in order.split(o["cfg"]["batch_size"]):
                    def objective(l,c):
                        ce=F.cross_entropy(l,y[idx],label_smoothing=o["cfg"]["label_smoothing"])
                        if a=="A": return ce
                        if a=="B": return ce+loss.CSP_WEIGHT*F.mse_loss(c,target[idx])
                        b,n=j["big"],j["small"]
                        bs=subset(current[b],idx); ss=subset(current[n],idx)
                        bl,bc=(l,c) if m==b else bs
                        sl,sc=(l,c) if m==n else ss
                        lb,ls,_=loss.mutual_losses(a,big_logits=bl,small_logits=sl,big_csp=bc,small_csp=sc,
                            target=target[idx],labels=y[idx],big_snapshot=bs,small_snapshot=ss,epoch=ep,
                            ce_big=ce if m==b else None,ce_small=ce if m==n else None)
                        return lb if m==b else ls
                    step(o,idx,objective)
                for group in o["opt"].param_groups: group["lr"]=o["cfg"]["lr"]*.5*(1+np.cos(np.pi*ep/100))
        parity={}
        for m,o in models.items():
            vals=evaluate(o,[o["train"],o["test"]],device)
            prefix="" if a in "AB" else ("big_" if m==j["big"] else "small_")
            for split,(l,c) in zip(("train","test"),vals):
                arrays[prefix+split+"_logits"]=l.cpu().numpy()
                if c is not None: arrays[prefix+split+"_csp"]=c.cpu().numpy()
            if o["hook"] is not None: o["hook"].remove()
            if a=="A":
                with np.load(oldfile(m,s,z),allow_pickle=False) as ref:
                    diffs={sp_:float(np.max(np.abs(arrays[sp_+"_logits"]-ref[sp_+"_logits"]))) for sp_ in ("train","test")}
                parity=dict(pass_=max(diffs.values())<=1e-6,max_abs=diffs)
                if not parity["pass_"]: raise ValueError("A native parity mismatch "+str(diffs))
        if a=="B":
            arrays.update(snapshot_logits=np.stack(saved_l),snapshot_csp=np.stack(saved_c))
        if a in "CD": arrays.update(donor_final)
        arrays.update({"diagnostic_"+k:np.stack(v) for k,v in diags.items()})
        data=p/(a+".npz"); old.atomic_npz(data,**arrays)
        record=dict(identity=ident,sha256=old.f.sha(data),complete=True,parity={"pass":True,**parity} if a=="A" else {})
        old.f.write_json(p/(a+".json"),record)
        print("COMPLETE",j,flush=True)
    del models
    torch.cuda.empty_cache()

