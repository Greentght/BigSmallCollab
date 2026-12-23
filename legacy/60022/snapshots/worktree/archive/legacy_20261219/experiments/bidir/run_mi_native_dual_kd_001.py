"""Native trial KD and matched auxiliary readouts, calibration only."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[k]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import argparse, copy, fcntl, time
import numpy as np
import torch
from torch.nn import functional as F
from collab.all45_nocam_vs_kd import take, ensemble_scores
from collab.direct_fc_kd import DirectFCKDLoss, effective_kd_weight
from experiments.bidir import wcc_five_arm_001 as old
from experiments.bidir import run_wcc_global_controls_001 as glob
from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import wcc_final_protocol as protocol
from experiments.bidir.run_wcc_final import _setup_device, fold
from experiments.storage import RESULTS_ROOT, require_external_output

ROOT=require_external_output(RESULTS_ROOT/"bidir/mi_native_dual_kd_001_v1")
MANIFEST=ROOT/"manifest.json"
ARMS=("direct_kd","fc_kd","temporal_kd","temporal_ce","fc_ce","temporal_detach","temporal_kd_wcc")
FILES=("experiments/bidir/run_mi_native_dual_kd_001.py",
       "experiments/bidir/queue_mi_native_dual_kd_001.py",
       "experiments/bidir/report_mi_native_dual_kd_001.py","docs/mi_native_dual_kd_001.md")

def check(ok,msg):
    if not ok: raise ValueError(msg)

def manifest(persist=False):
    glob.load_frozen()
    d=dict(name=ROOT.name,scope="inner_validation",dataset=old.DATASET,subjects=list(range(1,10)),
           seeds=list(old.SEEDS),teachers=list(old.TEACHERS),students=list(old.STUDENTS),arms=list(ARMS),
           global_manifest_sha256=fixed.sha(glob.MANIFEST),source_manifest_sha256=fixed.sha(old.MANIFEST_PATH),
           code_sha256={p:fixed.sha(fixed.ROOT/p) for p in FILES},
           recipe=dict(epochs=100,temperature=4.,alpha=.5,schedule="frozen per-student WCC KD schedule",
             target="verified native teacher training trajectory; no gates",
             head_lr="native base LR and schedule for both auxiliary heads",
             clipping="main and auxiliary blocks independently clipped",initialization="FC folded from initial temporal readout",
             temporal="original receiver time mean; ADFCNN branch-aligned mapping",
             ce="native CE plus scheduled auxiliary CE, no auxiliary label smoothing",
             detach="temporal KD features detached; no shared gradients",
             wcc="native teacher target, original WCC head LR and global clipping; no gate"))
    if MANIFEST.exists(): check(protocol.read(MANIFEST)==d,"Manifest changed")
    elif persist: old.write_json(MANIFEST,d)
    else: raise ValueError("Missing manifest")
    return d

def folder(teacher,subject,seed):
    return ROOT/"runs"/old.DATASET/f"s{subject}_seed{seed}"/teacher

def native_targets(teacher,subject,seed,inputs,order_sha,device):
    p=glob.native_folder(teacher,subject,seed)
    check(glob.completed(p,("evaluation.json","native_logits.npz")),"Missing native cache")
    r=protocol.read(p/"evaluation.json")
    check(r["scope"]=="inner_train_targets_only" and r["teacher"]==teacher and r["subject"]==subject
          and r["seed"]==seed and r["manifest_sha256"]==fixed.sha(glob.MANIFEST)
          and r["train_uid_sha256"]==inputs["train_uid_sha256"]
          and r["val_uid_sha256"]==inputs["val_uid_sha256"] and r["order_sha256"]==order_sha,
          "Native teacher identity mismatch")
    with np.load(p/"native_logits.npz",allow_pickle=False) as z: v=z["native_logits"].copy()
    check(v.shape==(100,29,2) and np.isfinite(v).all() and fixed.array_sha(v)==r["native_array_sha256"],
          "Invalid native teacher array")
    return torch.as_tensor(v,device=device),r

def train_arm(frozen,teacher,student,arm,seed,inputs,start,orders,targets,device,baseline,base_trace):
    cfg=old.opt_config(old.entry(frozen,teacher,student)["student"])
    mod=old.entry(frozen,teacher,student)["module"]
    adapter,original,original_rng,x,val,init=start
    net,rng=copy.deepcopy(original),copy.deepcopy(original_rng)
    opt=old.optimizer(net,cfg)
    head=hop=None
    info={}
    if arm!="direct_kd":
        hs=seed+int(frozen["protocol"]["model_seed_offsets"][student])+int(mod["head_seed_offset"])
        kind="G_global_fc" if arm in ("fc_kd","fc_ce") else "F_pooled"
        head,info=glob.init_head(net,student,hs,x.shape[-1],adapter,x,device,kind)
        if arm=="temporal_kd_wcc":
            hlr=cfg["lr"]*float(mod["head_lr_mult"])*max(1.,float(mod["low_shot_lr_ref_trials"])/len(x))
            opt.add_param_group(dict(params=head.parameters(),lr=hlr,base_lr=hlr))
        else:
            hop=old.optimizer(head,cfg)
    kd=DirectFCKDLoss(temperature=4.,use_entropy_gate=False)
    y=torch.as_tensor(inputs["split"]["y_cal"],dtype=torch.long,device=device)
    updates=0
    started=time.monotonic()
    for ep,order in enumerate(orders):
        net.train()
        if head is not None: head.train()
        lam=effective_kd_weight(ep+1,mod["kd_weight"],mod["warmup_epochs"],mod["ramp_epochs"])
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            if hop is not None: hop.zero_grad(set_to_none=True)
            with rng.use(len(idx)): main=adapter.forward(net,x[idx])[1]
            ce=F.cross_entropy(main,y[idx],label_smoothing=cfg["label_smoothing"])
            loss=ce
            if head is not None:
                if arm=="temporal_detach": head._feature=head._feature.detach()
                aux,_=take(head,len(idx))
                if lam:
                    extra=F.cross_entropy(aux,y[idx]) if arm in ("temporal_ce","fc_ce") else kd(aux,targets[ep,idx])[0]
                    loss=ce+lam*extra
            elif lam: loss=ce+lam*kd(main,targets[ep,idx])[0]
            loss.backward()
            clip=list(net.parameters())
            if arm=="temporal_kd_wcc": clip+=list(head.parameters())
            torch.nn.utils.clip_grad_norm_(clip,cfg["clip_grad_norm"],error_if_nonfinite=True)
            if head is not None and lam and arm!="temporal_kd_wcc":
                torch.nn.utils.clip_grad_norm_(head.parameters(),cfg["clip_grad_norm"],error_if_nonfinite=True)
            opt.step()
            if hop is not None and lam: hop.step()
            updates+=1
        old.old.cross.cosine(opt,ep+1,100)
        if hop is not None: old.old.cross.cosine(hop,ep+1,100)
    torch.cuda.synchronize(device)
    stream=old.stream_digest(rng)
    check(init["initial_model_sha256"]==base_trace["initial_model_sha256"] and init["train_sha"]==base_trace["train_sha"]
          and init["val_sha"]==base_trace["val_sha"] and stream==base_trace["stream_end"]
          and updates==base_trace["updates"],"Baseline identity mismatch")
    net.eval()
    if head is not None: head.eval()
    folded=None
    if head is not None:
        folded=glob.fold_full(net,head,student,.5) if arm in ("fc_kd","fc_ce") else fold(net,head,student,"cam",.5)
    maxerr=0.
    parts={k:[] for k in ("main","aux","fused")}
    with torch.no_grad():
        for chunk in val.split(cfg["batch_size"]):
            main=adapter.forward(net,chunk)[1]
            aux=main if head is None else take(head,len(chunk))[0]
            fused=ensemble_scores(main,aux,student,.5)
            if folded is not None:
                fp=adapter.forward(folded,chunk)[1]
                maxerr=max(maxerr,float((fused-fp).abs().max()))
                check(maxerr<1e-4 and torch.equal(fused.argmax(1),fp.argmax(1)),"Folding mismatch")
            for k,t in (("main",main),("aux",aux),("fused",fused)): parts[k].append(t.cpu())
    scores={k:torch.cat(v).numpy() for k,v in parts.items()}
    err=None
    if arm=="temporal_detach":
        err=float(np.max(np.abs(scores["main"]-baseline)))
        check(err<1e-5 and np.array_equal(scores["main"].argmax(1),baseline.argmax(1)),f"Detached main differs from A: {err}")
    tr=dict(initial_model_sha256=init["initial_model_sha256"],train_sha=init["train_sha"],val_sha=init["val_sha"],
            stream_end=stream,updates=updates,optimizer=cfg,auxiliary_lr=(hlr if arm=="temporal_kd_wcc" else cfg["lr"]) if head is not None else None,
            max_abs_fold_error=maxerr,max_detached_main_error=err,train_seconds=time.monotonic()-started,**info)
    if head is not None: head.close()
    return scores,tr

def run(teacher,subject,seed,gpu):
    device=_setup_device(gpu)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    manifest()
    frozen=glob.load_frozen()
    inputs=old.inner_split(frozen,subject,seed)
    orders,order_sha=old.make_orders(inputs,seed,frozen,device)
    targets,tr=native_targets(teacher,subject,seed,inputs,order_sha,device)
    rp=old.group_dir(teacher,subject,seed)
    check(glob.completed(rp,("evaluation.json","predictions.npz")),"Missing A reference")
    ref=protocol.read(rp/"evaluation.json")
    check(ref["scope"]=="inner_validation" and ref["train_uids"]==inputs["train_uids"]
          and ref["val_uids"]==inputs["val_uids"] and ref["order_sha256"]==order_sha,"A split mismatch")
    out=folder(teacher,subject,seed)
    out.mkdir(parents=True,exist_ok=True)
    with (out/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if glob.completed(out,("evaluation.json","predictions.npz")): return
        with np.load(rp/"predictions.npz",allow_pickle=False) as z:
            y=z["y"].copy()
            uids=z["uids"].astype(str).copy()
            baselines={s:z[f"{s}_A_native_native"].copy() for s in old.STUDENTS}
        check(np.array_equal(y,inputs["split"]["y_test"]) and uids.tolist()==inputs["val_uids"],"A UID mismatch")
        arrays=dict(y=y,uids=uids)
        students={}
        for student in old.STUDENTS:
            start=old.build_student(frozen,student,subject,seed,inputs["split"],device)
            b=baselines[student]
            arrays[f"{student}_A_native"]=b
            bt=ref["students"][student]["native"]["trace"]
            rec={}
            for arm in ARMS:
                scores,trace=train_arm(frozen,teacher,student,arm,seed,inputs,start,orders,targets,device,b,bt)
                for h,v in scores.items(): arrays[f"{student}_{arm}_{h}"]=v
                rec[arm]=trace
            students[student]=rec
            del start
        old.save_npz(out/"predictions.npz",**arrays)
        ev=dict(scope="inner_validation",teacher=teacher,subject=subject,seed=seed,manifest_sha256=fixed.sha(MANIFEST),
                train_uid_sha256=inputs["train_uid_sha256"],val_uid_sha256=inputs["val_uid_sha256"],
                order_sha256=order_sha,native_target_sha256=tr["native_array_sha256"],
                baseline_evaluation_sha256=fixed.sha(rp/"evaluation.json"),students=students)
        old.write_json(out/"evaluation.json",ev)
        glob.complete(out,("evaluation.json","predictions.npz"))
    print("completed",teacher,subject,seed,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--teacher",choices=old.TEACHERS,required=True)
    p.add_argument("--subject",type=int,choices=range(1,10),required=True)
    p.add_argument("--seed",type=int,choices=old.SEEDS,required=True)
    p.add_argument("--gpu",type=int,required=True)
    a=p.parse_args()
    run(a.teacher,a.subject,a.seed,a.gpu)
if __name__=="__main__": main()
