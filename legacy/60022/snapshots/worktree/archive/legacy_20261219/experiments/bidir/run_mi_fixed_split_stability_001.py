"""Fixed calibration split, independent training seeds, native CE / temporal CE."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse, copy, hashlib, json, fcntl
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from collab.all45_nocam_vs_kd import take
from collab.direct_fc_kd import effective_kd_weight
from collab.unified_pack4_probe import UnifiedPack4TeacherProbe
from experiments.bidir import run_mi_discriminative_complementarity_001 as base
from experiments.bidir import run_mi_evidence_interventions_001_worker as direct
from experiments.bidir import wcc_five_arm_001 as old, ce_rng_replay as replay
from experiments.bidir import fixed_fewshot as fixed, run_wcc_global_controls_001 as glob
from experiments.bidir.run_wcc_final import receiver
from experiments.storage import RESULTS_ROOT, require_external_output

ROOT=require_external_output(RESULTS_ROOT/"bidir/mi_fixed_split_stability_001_10seed_v1")
MODELS=tuple(old.TEACHERS)+tuple(old.STUDENTS)
def folder(s,t): return ROOT/"folds"/f"s{s}_trainseed{t}"
def read(p): return json.loads(Path(p).read_text())
def check(ok,msg):
    if not ok: raise ValueError(msg)
def write(p,obj): direct.atomic_json(p,obj)
def save_npz(p,arrays):
    tmp=p.with_name(p.name+".partial")
    with tmp.open("wb") as f: np.savez_compressed(f,**arrays)
    os.replace(tmp,p)
def valid(s,t,m):
    d=folder(s,t); marker=d/(m+".complete.json")
    if not marker.is_file(): return False
    rec=read(marker)
    check(rec=={n:direct.sha(d/n) for n in (m+".npz",m+".json")},"Invalid model marker "+str(marker))
    meta=read(d/(m+".json"))
    check(meta["status"]=="PASS" and meta["subject"]==s and meta["training_seed"]==t and meta["model"]==m,"Model identity")
    return True
def fold_valid(s,t):
    d=folder(s,t);p=d/"fold.complete.json"
    if not p.exists(): return False
    mk=read(p)
    check(mk["models"]=={m:direct.sha(d/(m+".complete.json")) for m in MODELS} and all(valid(s,t,m) for m in MODELS),"Fold marker")
    return True
def prep(frozen,m,split,device):
    a=replay.adapter(m,old.DATASET,int(split["x_cal_raw"].shape[1]),device)
    fn=old.prepare_teacher_input if m in old.TEACHERS else fixed.prepare_input
    x,v,details=fn(m,old.DATASET,split,a)
    return x,v,details
def historical_trace(frozen,m,s):
    if m in old.TEACHERS:
        p=old.teacher_cache_dir(m,s,666)/"evaluation.json"
        r=read(p)
        check(r["scope"]=="inner_train_targets_only","Teacher reference scope")
        return r["trace"]
    r=read(old.prev.folder(s,666,"none")/"evaluation.json") if hasattr(old,"prev") else None
    if r is None:
        from experiments.bidir import run_wcc_consistency_001 as prev
        r=read(prev.folder(s,666,"none")/"evaluation.json")
    check(r["scope"]=="inner_validation","Student reference scope")
    return r["students"][m]["I_temporal_ce"]["trace"]
def getref(frozen,m,s):
    ref=old.teacher_ref(frozen,m,s,666) if m in old.TEACHERS else old.student_ref(frozen,m,s,666)
    ref=copy.deepcopy(ref)
    # Historical initialization hashes belong exclusively to seed 666.
    if ref["identity"].get("initial_hashes"): ref["identity"].pop("initial_hashes")
    return ref
def eval_scores(a,net,x,batch,arch,head=None,alpha=None):
    from collab.all45_nocam_vs_kd import ensemble_scores
    net.eval()
    if head is not None: head.eval()
    out={"main_logits":[]}
    if head is not None: out.update(aux_logits=[],fused_logits=[])
    with torch.no_grad():
        for c in x.split(batch):
            main=a.forward(net,c)[1]
            out["main_logits"].append(main.cpu())
            if head is not None:
                aux,_=take(head,len(c))
                out["aux_logits"].append(aux.cpu())
                out["fused_logits"].append(ensemble_scores(main,aux,arch,float(alpha)).cpu())
    return {k:torch.cat(v).numpy() for k,v in out.items()}
def process(frozen,m,s,t,inputs,orders,order_sha,device):
    split=inputs["split"]
    x0,v0,details=prep(frozen,m,split,device)
    sx,sv=fixed.array_sha(x0.numpy()),fixed.array_sha(v0.numpy())
    tr=historical_trace(frozen,m,s)
    check(sx==tr["train_sha"] and sv==tr["val_sha"],"Native input differs from historical "+m)
    common=dict(status="PASS",subject=s,training_seed=t,split_seed=666,model=m,scope="inner_train_and_validation_only",
                no_outer_test=True,no_source_csv=True,train_uid_sha256=inputs["train_uid_sha256"],
                val_uid_sha256=inputs["val_uid_sha256"],train_input_sha256=sx,val_input_sha256=sv,
                order_sha256=order_sha,preprocessing=details,reused_historical=(t==666))
    if t==666:
        d=base.folder(s,666)
        check(base.finished(d,m),"Historical result incomplete "+m)
        meta=read(d/(m+".json"))
        check(meta["scope"]=="inner_train_and_validation_only" and meta["train_uid_sha256"]==inputs["train_uid_sha256"] and
              meta["val_uid_sha256"]==inputs["val_uid_sha256"] and meta["order_sha256"]==order_sha,"Historical result identity")
        with np.load(d/(m+".npz"),allow_pickle=False) as z:
            out={k:z[k].copy() for k in z.files if k.startswith(("train_","val_")) and not k.endswith("features")}
        common.update(initial_model_sha256=meta["initial_model_sha256"],initial_head_sha256=meta.get("head_init"),
                      optimizer=meta["optimizer"],updates=meta["updates"],stream_end=meta.get("stream_end"),
                      source_npz=str(d/(m+".npz")),source_npz_sha256=direct.sha(d/(m+".npz")),
                      source_marker_sha256=direct.sha(d/(m+".complete.json")))
        return out,common
    a,net,rng,init=replay.build(m,old.DATASET,split,2,t,device,getref(frozen,m,s),frozen["protocol"])
    x,v=x0.to(device),v0.to(device)
    y=torch.as_tensor(split["y_cal"],dtype=torch.long,device=device)
    head=None;mod=None;hi=None
    if m in old.TEACHERS:
        raw=old.entry(frozen,m,"ifnet")
        cfg,mod=old.opt_config(raw["teacher"]),raw["module"]
        ps=t+int(mod["probe_head_seed_offset"])+int(frozen["protocol"]["model_seed_offsets"][m])
        probe=UnifiedPack4TeacherProbe(net,m,2,x.shape[1],ps,target_steps=int(mod["target_steps"])).to(device)
        plr=float(mod["probe_lr"])*max(1.,float(mod["low_shot_lr_ref_trials"])/len(x))
        po=torch.optim.AdamW(probe.parameters(),lr=plr,weight_decay=float(mod["probe_wd"]))
        po.param_groups[0]["base_lr"]=plr
        opt=old.optimizer(net,cfg)
        updates=0
        for ep,order in enumerate(orders):
            net.train()
            for idx in order.split(cfg["batch_size"]):
                opt.zero_grad(set_to_none=True)
                with rng.use(len(idx)): logits=a.forward(net,x[idx])[1]
                pooled,_=probe.take(len(idx))
                F.cross_entropy(logits,y[idx],label_smoothing=cfg["label_smoothing"]).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip_grad_norm"],error_if_nonfinite=True)
                opt.step();po.zero_grad(set_to_none=True)
                F.cross_entropy(pooled,y[idx]).backward()
                torch.nn.utils.clip_grad_norm_(probe.parameters(),float(mod["probe_clip"]),error_if_nonfinite=True)
                po.step();updates+=1
            old.old.cross.cosine(opt,ep+1,100);old.old.cross.cosine(po,ep+1,100)
        probe.close()
    else:
        raw=old.entry(frozen,old.TEACHERS[0],m)
        cfg,mod=old.opt_config(raw["student"]),raw["module"]
        hs=t+int(frozen["protocol"]["model_seed_offsets"][m])+int(mod["head_seed_offset"])
        head=receiver(net,m,"cam",2,hs,input_samples=x.shape[-1],target_steps=int(mod["target_steps"])).to(device)
        hi=fixed.state_hash(head)
        lr=cfg["lr"]*float(mod["head_lr_mult"])*max(1.,float(mod["low_shot_lr_ref_trials"])/len(x))
        opt=old.optimizer(net,cfg);opt.add_param_group(dict(params=head.parameters(),lr=lr,base_lr=lr))
        clip=[p for g in opt.param_groups for p in g["params"] if p.requires_grad]
        updates=0
        for ep,order in enumerate(orders):
            net.train()
            lam=effective_kd_weight(ep+1,mod["kd_weight"],mod["warmup_epochs"],mod["ramp_epochs"])
            for idx in order.split(cfg["batch_size"]):
                opt.zero_grad(set_to_none=True)
                with rng.use(len(idx)): main=a.forward(net,x[idx])[1]
                _,maps=take(head,len(idx));z=F.adaptive_avg_pool1d(maps,4)
                ce=F.cross_entropy(main,y[idx],label_smoothing=cfg["label_smoothing"])
                loss=ce if not lam else ce+lam*F.cross_entropy(z,y[idx,None].expand(-1,4))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(clip,cfg["clip_grad_norm"],error_if_nonfinite=True)
                opt.step();updates+=1
            old.old.cross.cosine(opt,ep+1,100)
    torch.cuda.synchronize(device)
    out={}
    for prefix,xx,yy,uu in (("train",x,split["y_cal"],inputs["train_uids"]),("val",v,split["y_test"],inputs["val_uids"])):
        scores=eval_scores(a,net,xx,cfg["batch_size"],m,head,mod["alpha"] if head is not None else None)
        out.update({prefix+"_"+k:v for k,v in scores.items()})
        out[prefix+"_y"]=np.asarray(yy,dtype=np.int64);out[prefix+"_uids"]=np.asarray(uu,dtype=str)
    if head is not None: head.close()
    common.update(initial_model_sha256=init["initial_model_sha256"],initial_head_sha256=hi,optimizer=cfg,
                  updates=updates,stream_end=old.stream_digest(rng),randomness=init)
    return out,common
def run(s,t,gpu):
    check(1<=s<=9 and 666<=t<=675,"Job bounds")
    check(os.getpriority(os.PRIO_PROCESS,0)>=10,"Worker nice")
    check(torch.get_num_threads()==1 and torch.get_num_interop_threads()==1,"Torch thread policy")
    device=torch.device(f"cuda:{gpu}");torch.cuda.set_device(device)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    inputs,_,_=direct.build_direct_fold(s,666)
    frozen=glob.load_frozen()
    orders,order_sha=old.make_orders(inputs,t,frozen,device)
    d=folder(s,t);d.mkdir(parents=True,exist_ok=True)
    with (d/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for m in MODELS:
            if valid(s,t,m): print("REUSE_MODEL",s,t,m,flush=True);continue
            print("START_MODEL",s,t,m,flush=True)
            arrays,meta=process(frozen,m,s,t,inputs,orders,order_sha,device)
            for k,v in arrays.items():
                if v.dtype.kind not in "US": check(np.isfinite(v).all(),"Nonfinite "+k)
            meta["array_sha256"]={k:fixed.array_sha(v) for k,v in arrays.items() if v.dtype.kind not in "US"}
            save_npz(d/(m+".npz"),arrays);write(d/(m+".json"),meta)
            write(d/(m+".complete.json"),{n:direct.sha(d/n) for n in (m+".npz",m+".json")})
            print("PASS_MODEL",s,t,m,flush=True)
        write(d/"fold.complete.json",dict(status="PASS",subject=s,training_seed=t,split_seed=666,
              models={m:direct.sha(d/(m+".complete.json")) for m in MODELS}))
    print("PASS_FOLD",s,t,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--subject",type=int,required=True)
    p.add_argument("--train-seed",type=int,required=True);p.add_argument("--gpu",type=int,required=True)
    args=p.parse_args();run(args.subject,args.train_seed,args.gpu)

