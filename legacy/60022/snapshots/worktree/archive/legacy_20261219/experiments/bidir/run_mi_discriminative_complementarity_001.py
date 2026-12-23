"""Replay independent CE teachers and Temporal CE students for calibration-only analysis."""
from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
            "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS",
            "BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[key]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import argparse,copy,fcntl,time
import numpy as np
import torch
from torch.nn import functional as F
from collab.all45_nocam_vs_kd import ensemble_scores,take
from collab.direct_fc_kd import effective_kd_weight
from collab.unified_pack4_probe import UnifiedPack4TeacherProbe
from experiments.bidir import wcc_five_arm_001 as old
from experiments.bidir import run_wcc_global_controls_001 as glob
from experiments.bidir import run_wcc_consistency_001 as prev
from experiments.bidir import run_mi_within_class_relations_001 as rel
from experiments.bidir import ce_rng_replay as replay
from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import wcc_final_protocol as protocol
from experiments.bidir.run_wcc_final import _setup_device,receiver,fold
from experiments.storage import RESULTS_ROOT,require_external_output

ROOT=require_external_output(RESULTS_ROOT/"bidir/mi_discriminative_complementarity_001_3seed_v1")
MANIFEST=ROOT/"manifest.json"
SEEDS=(666,667,668)
FILES=("experiments/bidir/run_mi_discriminative_complementarity_001.py",
       "experiments/bidir/queue_mi_discriminative_complementarity_001.py",
       "experiments/bidir/run_mi_within_class_relations_001.py",
       "experiments/bidir/run_wcc_consistency_001.py",
       "experiments/bidir/run_wcc_global_controls_001.py",
       "experiments/bidir/wcc_five_arm_001.py","experiments/bidir/ce_rng_replay.py",
       "experiments/bidir/fixed_fewshot.py","collab/temporal_cam.py","collab/wcc_final_adfcnn.py")

def check(ok,msg): 
    if not ok: raise ValueError(msg)

def manifest(persist=False):
    doc=dict(name=ROOT.name,scope="inner_train_and_validation_only",dataset=old.DATASET,
             subjects=list(range(1,10)),seeds=list(SEEDS),teachers=list(old.TEACHERS),
             students=list(old.STUDENTS),source_I_manifest_sha256=fixed.sha(prev.MANIFEST),
             source_teacher_manifest_sha256=fixed.sha(old.MANIFEST_PATH),
             frozen_global_manifest_sha256=fixed.sha(glob.MANIFEST),
             code_sha256={p:fixed.sha(fixed.ROOT/p) for p in FILES},
             teacher="Independent native CE, replay prior trajectory with detached window probe for identity audit",
             student="Previous I Temporal CE, identical main CE + scheduled four-window label CE",
             features="Actual native final classifier input, flattened; eval mode; no gradient",
             scores="Native logits for teachers, native/auxiliary/fused scores for students",
             split="Frozen 29 training + 14 inner validation per subject/seed; no outer test",
             schema="train/val features, main_logits, y, uids; students additionally aux_logits and fused_logits")
    if MANIFEST.exists(): check(protocol.read(MANIFEST)==doc,"Manifest changed")
    elif persist: old.write_json(MANIFEST,doc)
    else: raise ValueError("Missing manifest")
    return doc

def folder(subject,seed): return ROOT/"features"/old.DATASET/f"s{subject}_seed{seed}"
def finished(p,model):
    marker=p/(model+".complete.json")
    if not marker.exists(): return False
    check(protocol.read(marker)=={n:fixed.sha(p/n) for n in (model+".npz",model+".json")},
          "Invalid completed feature "+model)
    rec=protocol.read(p/(model+".json"))
    check(rec["manifest_sha256"]==fixed.sha(MANIFEST) and rec["model"]==model,"Feature identity mismatch")
    return True

def extract(adapter,net,arch,x,y,uids,batch,device,head=None,alpha=None):
    net.eval()
    if head is not None: head.eval()
    cap=rel.NativeFeatures(net,arch)
    parts={"features":[],"main_logits":[]}
    if head is not None: parts.update(aux_logits=[],fused_logits=[])
    with torch.no_grad():
        for chunk in x.split(batch):
            main=adapter.forward(net,chunk)[1]
            feat=cap.take(len(chunk))
            parts["features"].append(feat.detach().cpu())
            parts["main_logits"].append(main.detach().cpu())
            if head is not None:
                aux,_=take(head,len(chunk))
                fused=ensemble_scores(main,aux,arch,float(alpha))
                parts["aux_logits"].append(aux.detach().cpu())
                parts["fused_logits"].append(fused.detach().cpu())
    cap.close()
    result={k:torch.cat(v).numpy() for k,v in parts.items()}
    result.update(y=np.asarray(y,dtype=np.int64),uids=np.asarray(uids,dtype=str))
    for k,v in result.items():
        if k!="uids": check(np.isfinite(v).all(),"Nonfinite "+arch+" "+k)
    return result

def pack(train,val):
    return {**{"train_"+k:v for k,v in train.items()},**{"val_"+k:v for k,v in val.items()}}

def save(p,model,arrays,record):
    p.mkdir(parents=True,exist_ok=True)
    record.update(model=model,manifest_sha256=fixed.sha(MANIFEST),
                  arrays={k:dict(shape=list(v.shape),dtype=str(v.dtype),sha256=fixed.array_sha(v))
                          for k,v in arrays.items() if v.dtype.kind not in "US"},
                  feature_location=rel.NativeFeatures.NAMES[model]+" input, flattened, eval")
    old.save_npz(p/(model+".npz"),**arrays)
    old.write_json(p/(model+".json"),record)
    old.write_json(p/(model+".complete.json"),{n:fixed.sha(p/n) for n in (model+".npz",model+".json")})

def teacher(frozen,arch,subject,seed,inputs,orders,order_sha,device):
    tf=old.teacher_cache_dir(arch,subject,seed)
    check(glob.completed(tf,("evaluation.json","targets.npz")),"Teacher cache incomplete")
    te=protocol.read(tf/"evaluation.json")
    check(te["scope"]=="inner_train_targets_only" and te["train_uid_sha256"]==inputs["train_uid_sha256"]
          and te["val_uid_sha256"]==inputs["val_uid_sha256"] and te["order_sha256"]==order_sha,
          "Teacher cache split mismatch")
    with np.load(tf/"targets.npz",allow_pickle=False) as z: original=z["targets"].copy()
    tr=te["trace"]
    check(fixed.array_sha(original)==tr["target_sha256"],"Teacher cache hash mismatch")
    raw=old.entry(frozen,arch,"ifnet")
    adapter,net,rng,init=replay.build(arch,old.DATASET,inputs["split"],2,seed,device,
                                    old.teacher_ref(frozen,arch,subject,seed),frozen["protocol"])
    x,v,_=old.prepare_teacher_input(arch,old.DATASET,inputs["split"],adapter)
    x,v=x.to(device),v.to(device)
    cfg,mod=old.opt_config(raw["teacher"]),raw["module"]
    ps=seed+int(mod["probe_head_seed_offset"])+int(frozen["protocol"]["model_seed_offsets"][arch])
    probe=UnifiedPack4TeacherProbe(net,arch,2,x.shape[1],ps,target_steps=int(mod["target_steps"])).to(device)
    plr=float(mod["probe_lr"])*max(1.,float(mod["low_shot_lr_ref_trials"])/len(x))
    po=torch.optim.AdamW(probe.parameters(),lr=plr,weight_decay=float(mod["probe_wd"]))
    po.param_groups[0]["base_lr"]=plr
    opt=old.optimizer(net,cfg)
    y=torch.as_tensor(inputs["split"]["y_cal"],dtype=torch.long,device=device)
    maps_all=torch.empty((100,len(x),2,4),device=device)
    check(init["initial_model_sha256"]==tr["initial_model_sha256"] and
          fixed.state_hash(probe)==tr["probe_initial_sha"] and ps==tr["probe_seed"] and
          abs(plr-tr["probe_lr"])<1e-15 and fixed.array_sha(x.cpu().numpy())==tr["train_sha"] and
          fixed.array_sha(v.cpu().numpy())==tr["val_sha"],"Teacher initialization or inputs mismatch")
    updates=0
    for ep,order in enumerate(orders):
        net.train()
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)): logits=adapter.forward(net,x[idx])[1]
            pooled,maps=probe.take(len(idx));maps_all[ep,idx]=maps.detach()
            F.cross_entropy(logits,y[idx],label_smoothing=cfg["label_smoothing"]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip_grad_norm"],error_if_nonfinite=True)
            opt.step();po.zero_grad(set_to_none=True)
            F.cross_entropy(pooled,y[idx]).backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(),float(mod["probe_clip"]),error_if_nonfinite=True)
            po.step();updates+=1
        old.old.cross.cosine(opt,ep+1,100);old.old.cross.cosine(po,ep+1,100)
    torch.cuda.synchronize(device)
    actual=maps_all.cpu().numpy()
    delta=np.abs(actual.astype(np.float64)-original.astype(np.float64))
    maxerr,meanerr=float(delta.max()),float(delta.mean())
    check(updates==tr["updates"] and maxerr<=glob.MAX_WINDOW_ATOL and meanerr<=glob.MEAN_WINDOW_ATOL,
          f"Teacher replay window mismatch {arch}: {maxerr}, {meanerr}")
    probe.close();del maps_all
    train=extract(adapter,net,arch,x,inputs["split"]["y_cal"],inputs["train_uids"],cfg["batch_size"],device)
    val=extract(adapter,net,arch,v,inputs["split"]["y_test"],inputs["val_uids"],cfg["batch_size"],device)
    rec=dict(kind="teacher_native_ce",subject=subject,seed=seed,scope="inner_train_and_validation_only",
             train_uid_sha256=inputs["train_uid_sha256"],val_uid_sha256=inputs["val_uid_sha256"],
             order_sha256=order_sha,source_target_sha256=tr["target_sha256"],
             replay_target_sha256=fixed.array_sha(actual),exact_window_hash=fixed.array_sha(actual)==tr["target_sha256"],
             max_window_abs_error=maxerr,mean_window_abs_error=meanerr,updates=updates,
             initial_model_sha256=init["initial_model_sha256"],optimizer=cfg)
    return pack(train,val),rec

def student(frozen,arch,subject,seed,inputs,orders,order_sha,device):
    refp=prev.folder(subject,seed,"none")
    check(prev.complete(refp),"I reference incomplete")
    ref=protocol.read(refp/"evaluation.json")
    check(ref["scope"]=="inner_validation" and ref["order_sha256"]==order_sha and
          ref["train_uid_sha256"]==inputs["train_uid_sha256"] and
          ref["val_uid_sha256"]==inputs["val_uid_sha256"],"I reference split mismatch")
    b=ref["students"][arch]["I_temporal_ce"]["trace"]
    start=old.build_student(frozen,arch,subject,seed,inputs["split"],device)
    adapter,net,rng,x,v,init=start
    cfg=old.opt_config(old.entry(frozen,old.TEACHERS[0],arch)["student"])
    mod=old.entry(frozen,old.TEACHERS[0],arch)["module"]
    hs=seed+int(frozen["protocol"]["model_seed_offsets"][arch])+int(mod["head_seed_offset"])
    head=receiver(net,arch,"cam",2,hs,input_samples=x.shape[-1],target_steps=int(mod["target_steps"])).to(device)
    hi=fixed.state_hash(head)
    lr=cfg["lr"]*float(mod["head_lr_mult"])*max(1.,float(mod["low_shot_lr_ref_trials"])/len(x))
    check(hi==b["head_init"] and abs(lr-b["head_lr"])<1e-15 and cfg==b["optimizer"],"I head mismatch")
    opt=old.optimizer(net,cfg)
    opt.add_param_group(dict(params=head.parameters(),lr=lr,base_lr=lr))
    clip=[p for g in opt.param_groups for p in g["params"] if p.requires_grad]
    y=torch.as_tensor(inputs["split"]["y_cal"],dtype=torch.long,device=device)
    updates=0
    for ep,order in enumerate(orders):
        net.train()
        lam=effective_kd_weight(ep+1,mod["kd_weight"],mod["warmup_epochs"],mod["ramp_epochs"])
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)): main=adapter.forward(net,x[idx])[1]
            _,maps=take(head,len(idx))
            z=F.adaptive_avg_pool1d(maps,4)
            ce=F.cross_entropy(main,y[idx],label_smoothing=cfg["label_smoothing"])
            loss=ce if not lam else ce+lam*F.cross_entropy(z,y[idx,None].expand(-1,4))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clip,cfg["clip_grad_norm"],error_if_nonfinite=True)
            opt.step();updates+=1
        old.old.cross.cosine(opt,ep+1,100)
    torch.cuda.synchronize(device)
    stream=old.stream_digest(rng)
    check(init["initial_model_sha256"]==b["initial_model_sha256"] and init["train_sha"]==b["train_sha"]
          and init["val_sha"]==b["val_sha"] and stream==b["stream_end"] and updates==b["updates"],
          "I initialization, inputs, RNG or updates mismatch")
    net.eval();head.eval()
    train=extract(adapter,net,arch,x,inputs["split"]["y_cal"],inputs["train_uids"],cfg["batch_size"],device,head,mod["alpha"])
    val=extract(adapter,net,arch,v,inputs["split"]["y_test"],inputs["val_uids"],cfg["batch_size"],device,head,mod["alpha"])
    with np.load(refp/"predictions.npz",allow_pickle=False) as z:
        check(np.array_equal(z["y"],val["y"]) and np.array_equal(z["uids"].astype(str),val["uids"]),
              "I validation labels or UIDs mismatch")
        diffs={}
        for h in ("main","aux","fused"):
            old_scores=z[f"{arch}_I_temporal_ce_{h}"]
            cur=val[h+"_logits"]
            err=float(np.max(np.abs(cur-old_scores)))
            check(err<1e-5 and np.array_equal(cur.argmax(1),old_scores.argmax(1)),f"I {h} prediction mismatch {err}")
            diffs[h]=err
    head.close()
    rec=dict(kind="student_temporal_ce",subject=subject,seed=seed,scope="inner_train_and_validation_only",
             train_uid_sha256=inputs["train_uid_sha256"],val_uid_sha256=inputs["val_uid_sha256"],
             order_sha256=order_sha,source_I_sha256=fixed.sha(refp/"evaluation.json"),
             initial_model_sha256=init["initial_model_sha256"],head_init=hi,head_lr=lr,
             stream_end=stream,updates=updates,optimizer=cfg,max_val_logit_error=diffs)
    return pack(train,val),rec

def run(subject,seed,gpu):
    device=_setup_device(gpu)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    manifest();frozen=glob.load_frozen()
    inputs=old.inner_split(frozen,subject,seed)
    orders,order_sha=old.make_orders(inputs,seed,frozen,device)
    p=folder(subject,seed);p.mkdir(parents=True,exist_ok=True)
    with (p/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for arch in old.TEACHERS+old.STUDENTS:
            if finished(p,arch):
                print("reuse",arch,subject,seed,flush=True);continue
            fn=teacher if arch in old.TEACHERS else student
            arrays,rec=fn(frozen,arch,subject,seed,inputs,orders,order_sha,device)
            rec["order_sha256"]=order_sha
            save(p,arch,arrays,rec)
            print("saved",arch,subject,seed,flush=True)
            del arrays,rec
            torch.cuda.empty_cache()
        check(all(finished(p,a) for a in old.TEACHERS+old.STUDENTS),"Incomplete group")
        old.write_json(p/"completion.json",{a:fixed.sha(p/(a+".complete.json")) for a in old.TEACHERS+old.STUDENTS})
    print("completed",subject,seed,flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--subject",type=int,choices=range(1,10),required=True)
    ap.add_argument("--seed",type=int,choices=SEEDS,required=True)
    ap.add_argument("--gpu",type=int,required=True)
    a=ap.parse_args();run(a.subject,a.seed,a.gpu)

if __name__=="__main__": main()
