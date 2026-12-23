"""Within-class relational distillation pilot on calibration training trials only."""
from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
            "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS",
            "BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[key]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import argparse
import copy
import fcntl
import time
import numpy as np
import torch
from torch.nn import functional as F
from collab.all45_nocam_vs_kd import ensemble_scores,take
from collab.direct_fc_kd import effective_kd_weight
from collab.unified_pack4_probe import UnifiedPack4TeacherProbe
from experiments.bidir import wcc_five_arm_001 as old
from experiments.bidir import run_wcc_global_controls_001 as glob
from experiments.bidir import run_wcc_consistency_001 as prev
from experiments.bidir import ce_rng_replay as replay
from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import wcc_final_protocol as protocol
from experiments.bidir.run_wcc_final import _setup_device,receiver,fold
from experiments.storage import RESULTS_ROOT,require_external_output

ROOT=require_external_output(RESULTS_ROOT/"bidir/mi_within_class_relations_001_seed666_v1")
MANIFEST=ROOT/"manifest.json"
ARMS=("R_true","S_shuffled")
SEED=666
FILES=("experiments/bidir/run_mi_within_class_relations_001.py",
       "experiments/bidir/queue_mi_within_class_relations_001.py",
       "experiments/bidir/run_wcc_consistency_001.py",
       "experiments/bidir/run_wcc_global_controls_001.py",
       "experiments/bidir/wcc_five_arm_001.py",
       "experiments/bidir/ce_rng_replay.py","experiments/bidir/fixed_fewshot.py")

def check(ok,msg):
    if not ok: raise ValueError(msg)

def manifest(persist=False):
    doc=dict(name=ROOT.name,scope="inner_validation_only",dataset=old.DATASET,seed=SEED,
             subjects=list(range(1,10)),teachers=list(old.TEACHERS),students=list(old.STUDENTS),
             old_manifest_sha256=fixed.sha(prev.MANIFEST),
             old_global_manifest_sha256=fixed.sha(glob.MANIFEST),
             code_sha256={p:fixed.sha(fixed.ROOT/p) for p in FILES},
             recipe=dict(base="I temporal CE T1 on four shared-head windows, as previous run",
                         loss="native CE + lambda(epoch)*(mean window CE + mean class relational loss)",
                         rel="1-Pearson upper triangle of class-centered L2-normalized sample cosine matrices",
                         min_class_batch=4,eps=1e-8,teacher="final CE eval pre-native-classifier, training trials only",
                         shuffle="fixed within-class derangement per subject/seed, same across teachers/students",
                         permutation_seed_offset=99371,optimizer="previous I; no projector, no extra student forward",
                         inference="same folded 0.5 fusion as I"))
    if MANIFEST.exists(): check(protocol.read(MANIFEST)==doc,"Manifest changed")
    elif persist: old.write_json(MANIFEST,doc)
    else: raise ValueError("Missing manifest")
    return doc

def folder(teacher,subject):
    return ROOT/"runs"/old.DATASET/f"s{subject}_seed{SEED}"/teacher

def done(path):
    names=("evaluation.json","predictions.npz")
    if not (path/"completion.json").exists(): return False
    check(protocol.read(path/"completion.json")=={n:fixed.sha(path/n) for n in names},
          "Corrupt completion "+str(path))
    return True

class NativeFeatures:
    """Capture actual native classifier input; preserve student autograd."""
    NAMES={"cbramod":"classifier","mirepnet":"clshead","neurogpt":"final_layer",
           "ifnet":"fc","eegnet":"fc1","adfcnn":"classifier"}
    def __init__(self,net,arch):
        self.value=None
        layer=getattr(net,self.NAMES[arch])
        if arch=="adfcnn": layer=layer[0]
        self.handle=layer.register_forward_pre_hook(self.capture)
    def capture(self,module,inputs):
        check(len(inputs)==1 and isinstance(inputs[0],torch.Tensor),"Unexpected classifier input")
        self.value=inputs[0].reshape(inputs[0].shape[0],-1)
    def take(self,batch):
        v,self.value=self.value,None
        check(v is not None and v.shape[0]==batch,"Missing native pre-classifier feature")
        return v
    def close(self):
        self.handle.remove()
        self.value=None

def derangement(y,subject):
    y=np.asarray(y)
    generator=np.random.default_rng(np.random.SeedSequence([SEED,subject,99371]))
    p=np.arange(len(y),dtype=np.int64)
    for label in sorted(np.unique(y)):
        ix=np.flatnonzero(y==label)
        check(len(ix)>1,"Class too small for derangement")
        while True:
            candidate=generator.permutation(ix)
            if np.all(candidate!=ix): break
        p[ix]=candidate
    check(np.all(p!=np.arange(len(y))) and np.array_equal(y[p],y)
          and len(np.unique(p))==len(y),"Invalid within-class derangement")
    return p

def relation(student,teacher,y,eps=1e-8):
    losses=[]
    stats=dict(eligible=0,small=0,teacher_degenerate=0,student_degenerate=0)
    for label in (0,1):
        idx=torch.where(y==label)[0]
        if len(idx)<4:
            stats["small"]+=1
            continue
        stats["eligible"]+=1
        s=student[idx]
        t=teacher[idx].detach()
        s=F.normalize(s-s.mean(0,keepdim=True),p=2,dim=1,eps=eps)
        t=F.normalize(t-t.mean(0,keepdim=True),p=2,dim=1,eps=eps)
        tri=torch.triu_indices(len(idx),len(idx),offset=1,device=y.device)
        sv=(s@s.T)[tri[0],tri[1]]
        tv=(t@t.T)[tri[0],tri[1]]
        sv=sv-sv.mean()
        tv=tv-tv.mean()
        sn=torch.linalg.vector_norm(sv)
        tn=torch.linalg.vector_norm(tv)
        if float(tn.detach())<=eps:
            stats["teacher_degenerate"]+=1
            continue
        if float(sn.detach())<=eps:
            stats["student_degenerate"]+=1
        corr=(sv@tv)/(sn*tn+eps)
        losses.append(1-corr.clamp(-1.,1.))
    if not losses: return student.sum()*0, None,stats
    loss=torch.stack(losses).mean()
    return loss, float((1-loss).detach()),stats

def teacher_features(frozen,teacher,subject,inputs,orders,order_sha,device):
    """Replay the original CE trajectory, verify window targets, then evaluate train only."""
    out=ROOT/"teacher_features"/old.DATASET/f"s{subject}_seed{SEED}"/teacher
    tf=old.teacher_cache_dir(teacher,subject,SEED)
    check(glob.completed(tf,("evaluation.json","targets.npz")),"Incomplete original teacher targets")
    te=protocol.read(tf/"evaluation.json")
    check(te["scope"]=="inner_train_targets_only" and
          te["train_uid_sha256"]==inputs["train_uid_sha256"] and
          te["val_uid_sha256"]==inputs["val_uid_sha256"] and te["order_sha256"]==order_sha,
          "Teacher source split/order mismatch")
    with np.load(tf/"targets.npz",allow_pickle=False) as z: orig=z["targets"].copy()
    check(fixed.array_sha(orig)==te["trace"]["target_sha256"],"Original target hash mismatch")
    identity=dict(manifest_sha256=fixed.sha(MANIFEST),source_target_sha256=fixed.array_sha(orig),
                  train_uid_sha256=inputs["train_uid_sha256"],order_sha256=order_sha,
                  teacher=teacher,subject=subject,seed=SEED,scope="inner_train_features_only")
    if (out/"completion.json").exists():
        rec=protocol.read(out/"evaluation.json")
        check(rec["identity"]==identity and protocol.read(out/"completion.json")=={
              n:fixed.sha(out/n) for n in ("evaluation.json","features.npz")},"Teacher feature cache mismatch")
        with np.load(out/"features.npz",allow_pickle=False) as z: feat=z["features"].copy()
        check(fixed.array_sha(feat)==rec["feature_sha256"],"Feature hash mismatch")
        return torch.as_tensor(feat,device=device),rec
    raw=old.entry(frozen,teacher,"ifnet")
    adapter,net,rng,init=replay.build(teacher,old.DATASET,inputs["split"],2,SEED,device,
                                    old.teacher_ref(frozen,teacher,subject,SEED),frozen["protocol"])
    train,val,_=old.prepare_teacher_input(teacher,old.DATASET,inputs["split"],adapter)
    train,val=train.to(device),val.to(device)
    cfg,mod=old.opt_config(raw["teacher"]),raw["module"]
    probe_seed=SEED+int(mod["probe_head_seed_offset"])+int(frozen["protocol"]["model_seed_offsets"][teacher])
    probe=UnifiedPack4TeacherProbe(net,teacher,2,train.shape[1],probe_seed,
                                    target_steps=int(mod["target_steps"])).to(device)
    plr=float(mod["probe_lr"])*max(1.,float(mod["low_shot_lr_ref_trials"])/29)
    po=torch.optim.AdamW(probe.parameters(),lr=plr,weight_decay=float(mod["probe_wd"]))
    po.param_groups[0]["base_lr"]=plr
    opt=old.optimizer(net,cfg)
    y=torch.as_tensor(inputs["split"]["y_cal"],dtype=torch.long,device=device)
    maps_all=torch.empty((100,29,2,4),device=device)
    tr=te["trace"]
    check(init["initial_model_sha256"]==tr["initial_model_sha256"] and
          fixed.state_hash(probe)==tr["probe_initial_sha"] and probe_seed==tr["probe_seed"] and
          abs(plr-tr["probe_lr"])<1e-15 and
          fixed.array_sha(train.cpu().numpy())==tr["train_sha"] and
          fixed.array_sha(val.cpu().numpy())==tr["val_sha"],"Teacher initialization/inputs differ")
    del val
    updates=0
    for ep,order in enumerate(orders):
        net.train()
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)):
                logits=adapter.forward(net,train[idx])[1]
            pooled,maps=probe.take(len(idx))
            maps_all[ep,idx]=maps.detach()
            F.cross_entropy(logits,y[idx],label_smoothing=cfg["label_smoothing"]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip_grad_norm"],error_if_nonfinite=True)
            opt.step()
            po.zero_grad(set_to_none=True)
            F.cross_entropy(pooled,y[idx]).backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(),float(mod["probe_clip"]),error_if_nonfinite=True)
            po.step()
            updates+=1
        old.old.cross.cosine(opt,ep+1,100)
        old.old.cross.cosine(po,ep+1,100)
    torch.cuda.synchronize(device)
    replay_maps=maps_all.cpu().numpy()
    delta=np.abs(replay_maps.astype(np.float64)-orig.astype(np.float64))
    maxerr,meanerr=float(delta.max()),float(delta.mean())
    check(updates==tr["updates"] and maxerr<=glob.MAX_WINDOW_ATOL and meanerr<=glob.MEAN_WINDOW_ATOL,
          f"Teacher replay mismatch max={maxerr} mean={meanerr}")
    probe.close()
    net.eval()
    cap=NativeFeatures(net,teacher)
    feats=[]
    with torch.no_grad():
        for chunk in train.split(cfg["batch_size"]):
            adapter.forward(net,chunk)
            feats.append(cap.take(len(chunk)).detach().cpu())
    cap.close()
    feats=torch.cat(feats).numpy()
    check(feats.shape[0]==29 and np.isfinite(feats).all(),"Invalid teacher features")
    rec=dict(identity=identity,feature_sha256=fixed.array_sha(feats),shape=list(feats.shape),
             replay_window_sha256=fixed.array_sha(replay_maps),
             exact_window_hash=fixed.array_sha(replay_maps)==tr["target_sha256"],
             max_window_abs_error=maxerr,mean_window_abs_error=meanerr,
             initial_model_sha256=init["initial_model_sha256"],updates=updates,
             feature_location=NativeFeatures.NAMES[teacher]+" input; eval, no_grad, train only")
    out.mkdir(parents=True,exist_ok=True)
    old.save_npz(out/"features.npz",features=feats)
    old.write_json(out/"evaluation.json",rec)
    old.write_json(out/"completion.json",{n:fixed.sha(out/n) for n in ("evaluation.json","features.npz")})
    return torch.as_tensor(feats,device=device),rec

def train_arm(frozen,student,arm,subject,inputs,start,orders,device,ref,features,perm):
    cfg=old.opt_config(old.entry(frozen,old.TEACHERS[0],student)["student"])
    mod=old.entry(frozen,old.TEACHERS[0],student)["module"]
    adapter,original,original_rng,x,v,init=start
    net,rng=copy.deepcopy(original),copy.deepcopy(original_rng)
    opt=old.optimizer(net,cfg)
    hs=SEED+int(frozen["protocol"]["model_seed_offsets"][student])+int(mod["head_seed_offset"])
    head=receiver(net,student,"cam",2,hs,input_samples=x.shape[-1],target_steps=int(mod["target_steps"])).to(device)
    hinit=fixed.state_hash(head)
    lr=cfg["lr"]*float(mod["head_lr_mult"])*max(1.,float(mod["low_shot_lr_ref_trials"])/29)
    check(hinit==ref["head_init"] and abs(lr-ref["head_lr"])<1e-15 and cfg==ref["optimizer"],
          "I head/optimizer mismatch")
    opt.add_param_group(dict(params=head.parameters(),lr=lr,base_lr=lr))
    clip=[p for g in opt.param_groups for p in g["params"] if p.requires_grad]
    y=torch.as_tensor(inputs["split"]["y_cal"],dtype=torch.long,device=device)
    p=torch.as_tensor(perm,dtype=torch.long,device=device)
    teacher=features if arm==ARMS[0] else features[p]
    check(not teacher.requires_grad,"Teacher feature must be detached")
    cap=NativeFeatures(net,student)
    counts=dict(eligible=0,small=0,teacher_degenerate=0,student_degenerate=0)
    sums=[0.,0.]
    updates=0
    for ep,order in enumerate(orders):
        net.train()
        lam=effective_kd_weight(ep+1,mod["kd_weight"],mod["warmup_epochs"],mod["ramp_epochs"])
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)):
                main=adapter.forward(net,x[idx])[1]
            sf=cap.take(len(idx))
            _,maps=take(head,len(idx))
            z=F.adaptive_avg_pool1d(maps,4)
            ce=F.cross_entropy(main,y[idx],label_smoothing=cfg["label_smoothing"])
            loss=ce
            if lam:
                aux=F.cross_entropy(z,y[idx,None].expand(-1,4))
                rel,corr,stat=relation(sf,teacher[idx],y[idx])
                for k in ("eligible","small","teacher_degenerate","student_degenerate"): counts[k]+=stat[k]
                if corr is not None:
                    stage=0 if ep<50 else 1
                    # Equal weighting of each available minibatch diagnostic.
                    sums[stage]+=corr
                    counts.setdefault("n_early",0); counts.setdefault("n_late",0)
                    counts["n_early" if stage==0 else "n_late"]+=1
                loss=ce+lam*(aux+rel)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clip,cfg["clip_grad_norm"],error_if_nonfinite=True)
            opt.step()
            updates+=1
        old.old.cross.cosine(opt,ep+1,100)
    torch.cuda.synchronize(device)
    stream=old.stream_digest(rng)
    check(init["initial_model_sha256"]==ref["initial_model_sha256"] and
          init["train_sha"]==ref["train_sha"] and init["val_sha"]==ref["val_sha"] and
          stream==ref["stream_end"] and updates==ref["updates"],"I stream/input/update mismatch")
    net.eval();head.eval()
    folded=fold(net,head,student,"cam",float(mod["alpha"]))
    # Diagnostic eval on training trials only; no updates or additional training forward.
    with torch.no_grad():
        train_f=[]
        for chunk in x.split(cfg["batch_size"]):
            adapter.forward(net,chunk)
            train_f.append(cap.take(len(chunk)))
        sf=torch.cat(train_f)
        _,true_corr,_=relation(sf,features,y)
        _,shuffle_corr,_=relation(sf,features[p],y)
    cap.close()
    parts={k:[] for k in ("main","aux","fused")}
    err=0.
    with torch.no_grad():
        for chunk in v.split(cfg["batch_size"]):
            main=adapter.forward(net,chunk)[1]
            aux,_=take(head,len(chunk))
            fused=ensemble_scores(main,aux,student,float(mod["alpha"]))
            pred=adapter.forward(folded,chunk)[1]
            err=max(err,float((fused-pred).abs().max()))
            check(err<1e-4 and torch.equal(fused.argmax(1),pred.argmax(1)),"Fold mismatch")
            for k,t in (("main",main),("aux",aux),("fused",fused)): parts[k].append(t)
    vals={k:torch.cat(a).cpu().numpy() for k,a in parts.items()}
    trace=dict(initial_model_sha256=init["initial_model_sha256"],train_sha=init["train_sha"],
               val_sha=init["val_sha"],stream_end=stream,updates=updates,head_init=hinit,head_lr=lr,
               optimizer=cfg,alpha=mod["alpha"],kd_weight=mod["kd_weight"],
               warmup_epochs=mod["warmup_epochs"],ramp_epochs=mod["ramp_epochs"],
               permutation_sha256=fixed.array_sha(perm),max_abs_fold_error=err,
               rel_counts=counts,mean_corr_early=sums[0]/max(counts.get("n_early",0),1),
               mean_corr_late=sums[1]/max(counts.get("n_late",0),1),
               final_train_eval_true_corr=true_corr,final_train_eval_shuffled_corr=shuffle_corr)
    head.close()
    return vals,trace

def run(teacher,subject,gpu):
    device=_setup_device(gpu)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    manifest()
    frozen=glob.load_frozen()
    inputs=old.inner_split(frozen,subject,SEED)
    orders,order_sha=old.make_orders(inputs,SEED,frozen,device)
    rf=prev.folder(subject,SEED,"none")
    check(prev.complete(rf),"I baseline incomplete")
    ref=protocol.read(rf/"evaluation.json")
    check(ref["scope"]=="inner_validation" and ref["order_sha256"]==order_sha and
          ref["train_uid_sha256"]==inputs["train_uid_sha256"] and
          ref["val_uid_sha256"]==inputs["val_uid_sha256"],"I baseline split mismatch")
    out=folder(teacher,subject)
    out.mkdir(parents=True,exist_ok=True)
    with (out/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if done(out): return
        with np.load(rf/"predictions.npz",allow_pickle=False) as z:
            y,uids=z["y"].copy(),z["uids"].astype(str).copy()
        check(np.array_equal(y,inputs["split"]["y_test"]) and uids.tolist()==inputs["val_uids"],
              "Validation identity mismatch")
        perm=derangement(inputs["split"]["y_cal"],subject)
        features,trec=teacher_features(frozen,teacher,subject,inputs,orders,order_sha,device)
        arrays=dict(y=y,uids=uids)
        students={}
        for student in old.STUDENTS:
            start=old.build_student(frozen,student,subject,SEED,inputs["split"],device)
            b=ref["students"][student]["I_temporal_ce"]["trace"]
            arms={}
            for arm in ARMS:
                vals,tr=train_arm(frozen,student,arm,subject,inputs,start,orders,device,b,features,perm)
                arms[arm]=dict(trace=tr,metrics={k:old.metric(y,a) for k,a in vals.items()})
                for k,a in vals.items(): arrays[f"{student}_{arm}_{k}"]=a
            students[student]=arms
            del start
        ev=dict(scope="inner_validation",teacher=teacher,subject=subject,seed=SEED,
                manifest_sha256=fixed.sha(MANIFEST),source_I_sha256=fixed.sha(rf/"evaluation.json"),
                train_uid_sha256=inputs["train_uid_sha256"],val_uid_sha256=inputs["val_uid_sha256"],
                order_sha256=order_sha,teacher_feature_sha256=trec["feature_sha256"],
                permutation_sha256=fixed.array_sha(perm),students=students)
        old.save_npz(out/"predictions.npz",**arrays)
        old.write_json(out/"evaluation.json",ev)
        old.write_json(out/"completion.json",{n:fixed.sha(out/n) for n in ("evaluation.json","predictions.npz")})
    print("completed",teacher,subject,flush=True)
    torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--teacher",choices=old.TEACHERS,required=True)
    p.add_argument("--subject",type=int,choices=range(1,10),required=True)
    p.add_argument("--gpu",type=int,required=True)
    a=p.parse_args()
    run(a.teacher,a.subject,a.gpu)

if __name__=="__main__": main()
