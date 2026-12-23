"""Calibration-only temporal supervision and consistency controls."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS",
          "LOKY_MAX_CPU_COUNT"):
    os.environ[k]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import argparse
import copy
import math
import time
import fcntl
import numpy as np
import torch
from torch.nn import functional as F
from collab.all45_nocam_vs_kd import ensemble_scores, take
from collab.direct_fc_kd import effective_kd_weight
from experiments.bidir import wcc_five_arm_001 as old
from experiments.bidir import run_wcc_global_controls_001 as glob
from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import wcc_final_protocol as protocol
from experiments.bidir.run_wcc_final import _setup_device, receiver, fold
from experiments.storage import RESULTS_ROOT, require_external_output

ROOT = require_external_output(RESULTS_ROOT / "bidir/wcc_temporal_regularization_001_9pair_3seed_v2")
MANIFEST = ROOT / "manifest.json"
FILES=("experiments/bidir/run_wcc_consistency_001.py","experiments/bidir/queue_wcc_consistency_001.py",
       "experiments/bidir/wcc_five_arm_001.py","experiments/bidir/run_wcc_global_controls_001.py",
       "experiments/bidir/fixed_fewshot.py","collab/all45_nocam_vs_kd.py","collab/temporal_cam.py",
       "collab/wcc_final_adfcnn.py","collab/direct_fc_kd.py","experiments/bidir/ce_rng_replay.py")
ARMS=("I_temporal_ce","J_pooled_ce","K_consistency")
L="L_hard_gated"

def check(ok,msg):
    if not ok: raise ValueError(msg)

def manifest(persist=False):
    doc=dict(name=ROOT.name, scope="inner_validation_only", dataset=old.DATASET,
             subjects=list(range(1,10)),seeds=list(old.SEEDS),teachers=list(old.TEACHERS),
             students=list(old.STUDENTS),unconditional_arms=list(ARMS),gated_arm=L,
             old_manifest_sha256=fixed.sha(old.MANIFEST_PATH),global_manifest_sha256=fixed.sha(glob.MANIFEST),
             code_sha256={p:fixed.sha(fixed.ROOT/p) for p in FILES},
             recipe=dict(epochs=100,alpha=.5,temperature=4.,
                         I="mean CE of four pooled logits at T1, no teacher",
                         J="CE of mean four pooled logits at T1, no teacher",
                         K="T^2 mean KL(softmax(mean pooled logits/T)||softmax(pooled logits/T)); both paths differentiated; no teacher or auxiliary labels",
                         L="B weighted KL replaced q by hard onehot; same T4, T2 and per-trial mass",
                         optimizer="B native and auxiliary settings; same lambda warmup and ramp",
                         fusion="B linear folding and alpha; native CE retained"))
    if MANIFEST.exists():
        check(protocol.read(MANIFEST)==doc,"Manifest changed")
    elif persist:
        old.write_json(MANIFEST,doc)
    else:
        raise ValueError("Missing manifest")
    return doc

def folder(subject,seed,teacher="none"):
    return ROOT/"runs"/old.DATASET/f"s{subject}_seed{seed}"/teacher

def complete(path):
    if not (path/"completion.json").exists(): return False
    check(protocol.read(path/"completion.json")=={n:fixed.sha(path/n) for n in ("evaluation.json","predictions.npz")},
          "Corrupt completion "+str(path))
    return True

def consistency(z,temperature):
    p=F.softmax(z.mean(-1)/temperature,dim=1)
    log_s=F.log_softmax(z/temperature,dim=1)
    # Both distributions retain their gradient paths.
    return (p[:,:,None]*(p.clamp_min(1e-12).log()[:,:,None]-log_s)).sum(1).mean()*temperature**2

def diagnostics(z):
    # z is [trial, class, window], at T=1.
    p=F.softmax(z,dim=1)[:,0,:]
    return dict(left_probability_mean=float(p.mean()),left_probability_trial_std=float(p.mean(-1).std(unbiased=False)),
                mean_window_abs_difference=float(torch.stack([(p[:,a]-p[:,b]).abs().mean()
                     for a in range(4) for b in range(a+1,4)]).mean()),
                predicted_left_fraction=float((p.mean(-1)>=.5).float().mean()),
                probability_std_all=float(p.std(unbiased=False)))

def train(frozen,student,arm,seed,inputs,start,orders,device,ref,teacher_targets=None):
    teacher=old.TEACHERS[0]
    cfg=old.opt_config(old.entry(frozen,teacher,student)["student"])
    mod=old.entry(frozen,teacher,student)["module"]
    adapter,original,original_rng,x,v,init=start
    net,rng=copy.deepcopy(original),copy.deepcopy(original_rng)
    opt=old.optimizer(net,cfg)
    hs=seed+int(frozen["protocol"]["model_seed_offsets"][student])+int(mod["head_seed_offset"])
    head=receiver(net,student,"cam",2,hs,input_samples=x.shape[-1],target_steps=int(mod["target_steps"])).to(device)
    hinit=fixed.state_hash(head)
    lr=cfg["lr"]*float(mod["head_lr_mult"])*max(1.,float(mod["low_shot_lr_ref_trials"])/len(inputs["split"]["y_cal"]))
    check(hinit==ref["head_init"] and abs(lr-ref["head_lr"])<1e-15 and cfg==ref["optimizer"],"B head/optimizer mismatch")
    opt.add_param_group(dict(params=head.parameters(),lr=lr,base_lr=lr))
    clip=[p for g in opt.param_groups for p in g["params"] if p.requires_grad]
    y=torch.as_tensor(inputs["split"]["y_cal"],dtype=torch.long,device=device)
    temp=float(mod["temperature"])
    check(temp==4.,"Unexpected B temperature")
    updates=0
    t0=time.monotonic()
    for ep,order in enumerate(orders):
        net.train()
        lam=effective_kd_weight(ep+1,mod["kd_weight"],mod["warmup_epochs"],mod["ramp_epochs"])
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)):
                main=adapter.forward(net,x[idx])[1]
            _,maps=take(head,len(idx))
            z=F.adaptive_avg_pool1d(maps,4)
            ce=F.cross_entropy(main,y[idx],label_smoothing=cfg["label_smoothing"])
            loss=ce
            if lam:
                if arm==ARMS[0]:
                    aux=F.cross_entropy(z,y[idx,None].expand(-1,4))
                elif arm==ARMS[1]:
                    aux=F.cross_entropy(z.mean(-1),y[idx])
                elif arm==ARMS[2]:
                    aux=consistency(z,temp)
                elif arm==L:
                    _,mass=glob.global_target(teacher_targets[ep,idx],temp)
                    q=F.one_hot(y[idx],2).to(z.dtype)
                    bins=F.kl_div(F.log_softmax(z/temp,dim=1),q[:,:,None].expand_as(z),reduction="none").sum(1)*temp**2
                    aux=(mass[:,None]*bins/4).sum()/(mass.sum()+1e-8)
                else: raise ValueError(arm)
                loss=ce+lam*aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clip,cfg["clip_grad_norm"],error_if_nonfinite=True)
            opt.step()
            updates+=1
        old.old.cross.cosine(opt,ep+1,100)
    torch.cuda.synchronize(device)
    stream=old.stream_digest(rng)
    check(init["initial_model_sha256"]==ref["initial_model_sha256"] and init["train_sha"]==ref["train_sha"]
          and init["val_sha"]==ref["val_sha"] and stream==ref["stream_end"] and updates==ref["updates"],
          "B initialization/input/random stream/update mismatch")
    net.eval(); head.eval()
    folded=fold(net,head,student,"cam",float(mod["alpha"]))
    parts={k:[] for k in ("main","aux","fused","windows")}
    err=0.
    with torch.no_grad():
        for chunk in v.split(cfg["batch_size"]):
            main=adapter.forward(net,chunk)[1]
            aux,maps=take(head,len(chunk))
            z=F.adaptive_avg_pool1d(maps,4)
            fused=ensemble_scores(main,aux,student,float(mod["alpha"]))
            pred=adapter.forward(folded,chunk)[1]
            err=max(err,float((fused-pred).abs().max()))
            check(err<1e-4 and torch.equal(fused.argmax(1),pred.argmax(1)),"Fold mismatch")
            for k,t in (("main",main),("aux",aux),("fused",fused),("windows",z)):
                parts[k].append(t)
    vals={k:torch.cat(a) for k,a in parts.items()}
    diag=diagnostics(vals["windows"])
    vals={k:v.cpu().numpy() for k,v in vals.items()}
    trace=dict(head_init=hinit,head_lr=lr,initial_model_sha256=init["initial_model_sha256"],
               train_sha=init["train_sha"],val_sha=init["val_sha"],stream_end=stream,updates=updates,
               optimizer=cfg,temperature=temp,kd_weight=mod["kd_weight"],warmup_epochs=mod["warmup_epochs"],
               ramp_epochs=mod["ramp_epochs"],alpha=mod["alpha"],max_abs_fold_error=err,
               train_seconds=time.monotonic()-t0)
    head.close()
    return vals,trace,diag

def run(subject,seed,teacher,gpu):
    device=_setup_device(gpu)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    frozen=glob.load_frozen()
    manifest()
    inputs=old.inner_split(frozen,subject,seed)
    orders,order_sha=old.make_orders(inputs,seed,frozen,device)
    source_teacher=old.TEACHERS[0] if teacher=="none" else teacher
    rf=old.group_dir(source_teacher,subject,seed)
    check(glob.completed(rf,("evaluation.json","predictions.npz")),"Old reference incomplete")
    ref=protocol.read(rf/"evaluation.json")
    check(ref["scope"]=="inner_validation" and ref["train_uids"]==inputs["train_uids"]
          and ref["val_uids"]==inputs["val_uids"] and ref["order_sha256"]==order_sha,"Split mismatch")
    out=folder(subject,seed,teacher)
    out.mkdir(parents=True,exist_ok=True)
    with (out/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if complete(out): return
        with np.load(rf/"predictions.npz",allow_pickle=False) as z:
            y,uids=z["y"].copy(),z["uids"].astype(str).copy()
        check(np.array_equal(y,inputs["split"]["y_test"]) and uids.tolist()==inputs["val_uids"],"Validation mismatch")
        targets=None
        if teacher!="none":
            tf=old.teacher_cache_dir(teacher,subject,seed)
            check(glob.completed(tf,("evaluation.json","targets.npz")),"Teacher cache incomplete")
            te=protocol.read(tf/"evaluation.json")
            check(te["scope"]=="inner_train_targets_only" and te["train_uid_sha256"]==inputs["train_uid_sha256"]
                  and te["val_uid_sha256"]==inputs["val_uid_sha256"] and te["order_sha256"]==order_sha,
                  "Teacher cache identity mismatch")
            with np.load(tf/"targets.npz",allow_pickle=False) as z: arr=z["targets"]
            check(fixed.array_sha(arr)==te["trace"]["target_sha256"]==ref["teacher_targets_sha256"],"Teacher targets mismatch")
            targets=torch.as_tensor(arr,device=device)
        arrays=dict(y=y,uids=uids)
        students={}
        for student in old.STUDENTS:
            start=old.build_student(frozen,student,subject,seed,inputs["split"],device)
            b=ref["students"][student]["arms"]["B_global"]
            arms={}
            for arm in ARMS if teacher=="none" else (L,):
                vals,tr,diag=train(frozen,student,arm,seed,inputs,start,orders,device,b,targets)
                arms[arm]=dict(trace=tr,diagnostics=diag,metrics={k:old.metric(y,vals[k]) for k in ("main","aux","fused")})
                for k,a in vals.items(): arrays[f"{student}_{arm}_{k}"]=a
            students[student]=arms
            del start
        ev=dict(scope="inner_validation",dataset=old.DATASET,subject=subject,seed=seed,teacher=teacher,
                manifest_sha256=fixed.sha(MANIFEST),source_evaluation_sha256=fixed.sha(rf/"evaluation.json"),
                train_uid_sha256=inputs["train_uid_sha256"],val_uid_sha256=inputs["val_uid_sha256"],
                order_sha256=order_sha,students=students)
        old.save_npz(out/"predictions.npz",**arrays)
        old.write_json(out/"evaluation.json",ev)
        old.write_json(out/"completion.json",{n:fixed.sha(out/n) for n in ("evaluation.json","predictions.npz")})
        print("completed",subject,seed,teacher,flush=True)
    torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--subject",type=int,choices=range(1,10),required=True)
    p.add_argument("--seed",type=int,choices=old.SEEDS,required=True)
    p.add_argument("--teacher",choices=("none",)+old.TEACHERS,required=True)
    p.add_argument("--gpu",type=int,required=True)
    a=p.parse_args()
    run(a.subject,a.seed,a.teacher,a.gpu)

if __name__=="__main__": main()
