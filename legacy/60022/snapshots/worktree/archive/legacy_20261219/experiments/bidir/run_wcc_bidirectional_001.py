"""Bidirectional window-class CAM KD with native nested minibatch schedules."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[k]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import argparse, copy, fcntl, math, time
import numpy as np
import torch
from torch.nn import functional as F
from collab.unified_pack4_probe import UnifiedPack4TeacherProbe, pack_4_windows
from collab.window_class_cam_kd import WindowClassCAMKDLoss
from collab.direct_fc_kd import effective_kd_weight
from collab.all45_nocam_vs_kd import take, ensemble_scores
from experiments.bidir import wcc_five_arm_001 as old
from experiments.bidir import run_wcc_global_controls_001 as glob
from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import wcc_final_protocol as protocol
from experiments.bidir import ce_rng_replay as replay
from experiments.bidir.run_wcc_final import _setup_device, fold
from experiments.storage import RESULTS_ROOT, require_external_output

ROOT=require_external_output(RESULTS_ROOT/"bidir/wcc_bidirectional_001_v1")
MANIFEST=ROOT/"manifest.json"
ARMS=("oneway","bidirectional","reverse_label_ce")
FILES=("experiments/bidir/run_wcc_bidirectional_001.py",
       "experiments/bidir/queue_wcc_bidirectional_001.py","experiments/bidir/report_wcc_bidirectional_001.py","docs/wcc_bidirectional_001.md")

def check(ok,msg):
    if not ok: raise ValueError(msg)

def manifest(persist=False):
    glob.load_frozen()
    d=dict(name=ROOT.name,scope="inner_validation",dataset=old.DATASET,subjects=list(range(1,10)),
           seeds=list(old.SEEDS),teachers=list(old.TEACHERS),students=list(old.STUDENTS),arms=list(ARMS),
           source_manifest_sha256=fixed.sha(old.MANIFEST_PATH),global_manifest_sha256=fixed.sha(glob.MANIFEST),
           code_sha256={p:fixed.sha(fixed.ROOT/p) for p in FILES},
           recipe=dict(epochs=100,temperature=4.,weight=.5,alpha=.5,
              forward="original WCC teacher-to-student, entropy gate and native student clipping/LR",
              reverse="student window maps detached, T1 donor entropy gate, T4 squared KL through teacher readout and backbone",
              reverse_label="T1 equal-weight four-window label CE, same scheduled scalar, no student dependence",
              teacher_probe="original detached feature CE and separate optimizer/clipping retained",
              batching="native sizes, shared UID order; nested batches hold larger graph until smaller batches finish",
              randomness="independent native replay streams for teacher and student",
              zero="pilot paired implementation vs historical D; other groups reuse verified historical D",
              teacher="separate evolving teacher per bidirectional pair, shared across students for label control"))
    if MANIFEST.exists(): check(protocol.read(MANIFEST)==d,"Manifest changed")
    elif persist: old.write_json(MANIFEST,d)
    else: raise ValueError("Missing manifest")
    return d

def folder(teacher,subject,seed):
    return ROOT/"runs"/old.DATASET/f"s{subject}_seed{seed}"/teacher

class LiveProbe(UnifiedPack4TeacherProbe):
    """Keep a differentiable feature reference for reverse supervision only."""
    def _capture(self,module,inputs,output):
        self.live=output
        self._feature=output.detach()

    def live_maps(self,batch):
        x,self.live=self.live,None
        check(x is not None,"Missing live teacher feature")
        if self.architecture=="cbramod":
            check(x.ndim==4 and x.shape[0]==batch and x.shape[2:]==(4,200),"Bad CBraMod feature")
            seq=x.permute(0,2,1,3).reshape(batch,4,-1)
        elif self.architecture=="mirepnet":
            check(x.ndim==3 and x.shape[0]==batch,"Bad MIRepNet feature")
            seq=x
        elif self.architecture=="neurogpt":
            check(x.ndim==3 and x.shape[0]==2*batch and x.shape[2]==40,"Bad NeuroGPT feature")
            seq=x.reshape(batch,2,x.shape[1],40).flatten(1,2)
        else: raise ValueError("Unsupported teacher")
        packed=seq if seq.shape[1]==1 else pack_4_windows(seq,self.target_steps)
        return self.readout(packed).transpose(1,2)

    def close(self):
        self.live=None
        super().close()

def teacher_start(frozen,teacher,subject,seed,inputs,device):
    raw=old.entry(frozen,teacher,"ifnet")
    adapter,net,rng,init=replay.build(teacher,old.DATASET,inputs["split"],2,seed,device,
                                      old.teacher_ref(frozen,teacher,subject,seed),frozen["protocol"])
    x,v,prep=old.prepare_teacher_input(teacher,old.DATASET,inputs["split"],adapter)
    x,v=x.to(device),v.to(device)
    cfg,mod=old.opt_config(raw["teacher"]),raw["module"]
    ps=seed+int(mod["probe_head_seed_offset"])+int(frozen["protocol"]["model_seed_offsets"][teacher])
    probe=LiveProbe(net,teacher,2,x.shape[1],ps,target_steps=int(mod["target_steps"])).to(device)
    plr=float(mod["probe_lr"])*max(1.,float(mod["low_shot_lr_ref_trials"])/len(x))
    po=torch.optim.AdamW(probe.parameters(),lr=plr,weight_decay=float(mod["probe_wd"]))
    po.param_groups[0]["base_lr"]=plr
    return dict(adapter=adapter,net=net,rng=rng,init=init,x=x,v=v,cfg=cfg,mod=mod,probe=probe,
                opt=old.optimizer(net,cfg),po=po,plr=plr,ps=ps,prep=prep)

def tfwd(t,idx,live):
    with t["rng"].use(len(idx)):
        main=t["adapter"].forward(t["net"],t["x"][idx])[1]
    pooled,maps=t["probe"].take(len(idx))
    if live:
        lm=t["probe"].live_maps(len(idx))
        if not t.get("live_checked"):
            check(torch.allclose(lm.detach(),maps.detach(),atol=1e-6,rtol=1e-6),"Live/detached probe mismatch")
            t["live_checked"]=True
    else:
        t["probe"].live=None
        lm=None
    return main,pooled,maps,lm

def tstep(t,out,idx,y,lam,mode,student_maps,grad_info):
    main,pooled,maps,live=out
    cfg,mod=t["cfg"],t["mod"]
    t["opt"].zero_grad(set_to_none=True)
    t["po"].zero_grad(set_to_none=True)
    loss=F.cross_entropy(main,y[idx],label_smoothing=cfg["label_smoothing"])
    if lam and mode!="oneway":
        if mode=="bidirectional":
            criterion=WindowClassCAMKDLoss(mod["temperature"],4,mod["use_entropy_gate"])
            rev,_=criterion(student_maps.detach(),live,compute_diagnostics=False)
        else:
            z=F.adaptive_avg_pool1d(live,4)
            rev=F.cross_entropy(z,y[idx,None].expand(-1,4))
        if not grad_info:
            layer=getattr(t["net"],{"cbramod":"backbone","mirepnet":"transformer","neurogpt":"encoder"}[t["arch"]])
            params=[p for p in layer.parameters() if p.requires_grad]
            grads=torch.autograd.grad(rev,params,retain_graph=True,allow_unused=True)
            norms=[g.detach().norm() for g in grads if g is not None]
            norm=float(torch.stack(norms).norm()) if norms else 0.
            check(math.isfinite(norm) and norm>0.,"Reverse loss has no teacher backbone gradient")
            grad_info.update(backbone_reverse_grad_norm=norm,backbone_tensors_with_grad=len(norms))
            del grads,norms
        loss=loss+lam*rev
    loss.backward()
    # Probe CE has detached features. Reverse gradients on the shared readout are retained.
    F.cross_entropy(pooled,y[idx]).backward()
    torch.nn.utils.clip_grad_norm_(t["net"].parameters(),cfg["clip_grad_norm"],error_if_nonfinite=True)
    torch.nn.utils.clip_grad_norm_(t["probe"].parameters(),float(mod["probe_clip"]),error_if_nonfinite=True)
    t["opt"].step()
    t["po"].step()

def tsched(t,ep):
    old.old.cross.cosine(t["opt"],ep+1,100)
    old.old.cross.cosine(t["po"],ep+1,100)

def teacher_eval(t,device):
    t["net"].eval()
    t["probe"].eval()
    parts={k:[] for k in ("main","aux","fused")}
    with torch.no_grad():
        for chunk in t["v"].split(t["cfg"]["batch_size"]):
            main=t["adapter"].forward(t["net"],chunk)[1]
            aux,_=t["probe"].take(len(chunk))
            t["probe"].live=None
            for k,z in (("main",main),("aux",aux),("fused",.5*main+.5*aux)):
                parts[k].append(z.cpu())
    return {k:torch.cat(v).numpy() for k,v in parts.items()}

def student_start(frozen,teacher,student,seed,start,device):
    adapter,original,original_rng,x,v,init=start
    net,rng=copy.deepcopy(original),copy.deepcopy(original_rng)
    cfg,mod=old.opt_config(old.entry(frozen,teacher,student)["student"]),old.entry(frozen,teacher,student)["module"]
    hs=seed+int(frozen["protocol"]["model_seed_offsets"][student])+int(mod["head_seed_offset"])
    from experiments.bidir.run_wcc_final import receiver
    head=receiver(net,student,"cam",2,hs,input_samples=x.shape[-1],target_steps=int(mod["target_steps"])).to(device)
    opt=old.optimizer(net,cfg)
    lr=cfg["lr"]*float(mod["head_lr_mult"])*max(1.,float(mod["low_shot_lr_ref_trials"])/len(x))
    opt.add_param_group(dict(params=head.parameters(),lr=lr,base_lr=lr))
    clip=[p for g in opt.param_groups for p in g["params"] if p.requires_grad]
    return dict(adapter=adapter,net=net,rng=rng,x=x,v=v,init=init,cfg=cfg,mod=mod,head=head,opt=opt,
                clip=clip,head_init=fixed.state_hash(head),head_lr=lr)

def sfwd(s,idx,y):
    with s["rng"].use(len(idx)):
        main=s["adapter"].forward(s["net"],s["x"][idx])[1]
    aux,maps=take(s["head"],len(idx))
    ce=F.cross_entropy(main,y[idx],label_smoothing=s["cfg"]["label_smoothing"])
    return ce,maps

def sstep(s,out,teacher_maps,lam):
    ce,maps=out
    s["opt"].zero_grad(set_to_none=True)
    if lam:
        c=WindowClassCAMKDLoss(s["mod"]["temperature"],4,s["mod"]["use_entropy_gate"])
        kd,_=c(teacher_maps,maps,compute_diagnostics=False)
        ce=ce+lam*kd
    ce.backward()
    torch.nn.utils.clip_grad_norm_(s["clip"],s["cfg"]["clip_grad_norm"],error_if_nonfinite=True)
    s["opt"].step()

def student_eval(s,student):
    s["net"].eval()
    s["head"].eval()
    folded=fold(s["net"],s["head"],student,"cam",float(s["mod"]["alpha"]))
    parts={k:[] for k in ("main","aux","fused")}
    maxerr=0.
    with torch.no_grad():
        for chunk in s["v"].split(s["cfg"]["batch_size"]):
            main=s["adapter"].forward(s["net"],chunk)[1]
            aux,_=take(s["head"],len(chunk))
            fused=ensemble_scores(main,aux,student,float(s["mod"]["alpha"]))
            fp=s["adapter"].forward(folded,chunk)[1]
            maxerr=max(maxerr,float((fused-fp).abs().max()))
            check(maxerr<1e-4 and torch.equal(fused.argmax(1),fp.argmax(1)),"Student fold mismatch")
            for k,z in (("main",main),("aux",aux),("fused",fused)): parts[k].append(z.cpu())
    s["head"].close()
    return {k:torch.cat(v).numpy() for k,v in parts.items()},maxerr

def setup_teacher(frozen,teacher,subject,seed,inputs,device):
    t=teacher_start(frozen,teacher,subject,seed,inputs,device)
    t["arch"]=teacher
    return t

def audit_teacher_reference(teacher,subject,seed,inputs,order_sha,maps,native,scores):
    p=old.teacher_cache_dir(teacher,subject,seed)
    check(glob.completed(p,("evaluation.json","targets.npz")),"Missing original teacher")
    rec=protocol.read(p/"evaluation.json")
    check(rec["train_uid_sha256"]==inputs["train_uid_sha256"] and rec["val_uid_sha256"]==inputs["val_uid_sha256"]
          and rec["order_sha256"]==order_sha,"Teacher split mismatch")
    with np.load(p/"targets.npz",allow_pickle=False) as z: ref=z["targets"].copy()
    a=maps.cpu().numpy()
    delta=np.abs(a.astype(np.float64)-ref.astype(np.float64))
    check(float(delta.max())<=glob.MAX_WINDOW_ATOL and float(delta.mean())<=glob.MEAN_WINDOW_ATOL,
          f"Original teacher window trajectory mismatch {delta.max()} {delta.mean()}")
    npth=glob.native_folder(teacher,subject,seed)
    check(glob.completed(npth,("evaluation.json","native_logits.npz")),"Missing native teacher")
    with np.load(npth/"native_logits.npz",allow_pickle=False) as z: nr=z["native_logits"].copy()
    ne=float(np.max(np.abs(native.cpu().numpy()-nr)))
    check(ne<1e-4,"Original native teacher trajectory mismatch")
    fp=require_external_output(RESULTS_ROOT/"bidir/mi_discriminative_complementarity_001_3seed_v1")/"features"/old.DATASET/f"s{subject}_seed{seed}"
    check((fp/(teacher+".complete.json")).exists(),"Missing teacher validation reference")
    with np.load(fp/(teacher+".npz"),allow_pickle=False) as z:
        check(z["val_uids"].astype(str).tolist()==inputs["val_uids"] and
              np.array_equal(z["val_y"],inputs["split"]["y_test"]),"Teacher validation UID mismatch")
        ve=float(np.max(np.abs(scores["main"]-z["val_main_logits"])))
        check(ve<1e-4 and np.array_equal(scores["main"].argmax(1),z["val_main_logits"].argmax(1)),
              "Original teacher native validation mismatch")
    return dict(max_window_error=float(delta.max()),mean_window_error=float(delta.mean()),
                max_native_train_error=ne,max_native_val_error=ve,
                original_window_sha256=rec["trace"]["target_sha256"])

def train_teacher_only(frozen,teacher,subject,seed,inputs,orders,device,mode):
    t=setup_teacher(frozen,teacher,subject,seed,inputs,device)
    y=torch.as_tensor(inputs["split"]["y_cal"],dtype=torch.long,device=device)
    maps=torch.empty((100,len(y),2,4),device=device)
    native=torch.empty((100,len(y),2),device=device)
    gi={}
    started=time.monotonic()
    for ep,order in enumerate(orders):
        t["net"].train()
        lam=effective_kd_weight(ep+1,t["mod"]["kd_weight"],t["mod"]["warmup_epochs"],t["mod"]["ramp_epochs"])
        for idx in order.split(t["cfg"]["batch_size"]):
            out=tfwd(t,idx,mode!="oneway" and bool(lam))
            maps[ep,idx]=out[2].detach()
            native[ep,idx]=out[0].detach()
            if mode!="oneway" and not lam:
                t["probe"].live=None
            tstep(t,out,idx,y,lam,mode,None,gi)
        tsched(t,ep)
    torch.cuda.synchronize(device)
    scores=teacher_eval(t,device)
    if mode!="oneway": check(gi.get("backbone_reverse_grad_norm",0)>0,"Missing reverse gradient")
    trace=dict(initial_model_sha256=t["init"]["initial_model_sha256"],stream_end=old.stream_digest(t["rng"]),
               probe_initial_sha=fixed.state_hash(t["probe"]),probe_seed=t["ps"],probe_lr=t["plr"],
               train_seconds=time.monotonic()-started,optimizer=t["cfg"],**gi)
    t["probe"].close()
    return maps,native,scores,trace

def train_pair(frozen,teacher,student,subject,seed,inputs,orders,device,start,mode):
    t=setup_teacher(frozen,teacher,subject,seed,inputs,device)
    s=student_start(frozen,teacher,student,seed,start,device)
    y=torch.as_tensor(inputs["split"]["y_cal"],dtype=torch.long,device=device)
    check(all(t["mod"][k]==s["mod"][k] for k in ("temperature","kd_weight","warmup_epochs","ramp_epochs","use_entropy_gate")),
          "Teacher/student schedule differs")
    bt,bs=t["cfg"]["batch_size"],s["cfg"]["batch_size"]
    check(max(bt,bs)%min(bt,bs)==0,"Native batches not nested")
    maps=torch.empty((100,len(y),2,4),device=device)
    native=torch.empty((100,len(y),2),device=device)
    gi={}
    started=time.monotonic()
    for ep,order in enumerate(orders):
        t["net"].train();s["net"].train()
        lam=effective_kd_weight(ep+1,s["mod"]["kd_weight"],s["mod"]["warmup_epochs"],s["mod"]["ramp_epochs"])
        for block in order.split(max(bt,bs)):
            if bt>=bs:
                tout=tfwd(t,block,mode!="oneway" and bool(lam))
                maps[ep,block]=tout[2].detach();native[ep,block]=tout[0].detach()
                sm=[]
                for idx in block.split(bs):
                    sout=sfwd(s,idx,y)
                    sm.append(sout[1].detach())
                    # Position within this native teacher batch follows the common UID order.
                    off=sum(x.shape[0] for x in sm[:-1])
                    sstep(s,sout,tout[2][off:off+len(idx)].detach(),lam)
                tstep(t,tout,block,y,lam,mode,torch.cat(sm),gi)
            else:
                sout=sfwd(s,block,y)
                tm=[]
                for idx in block.split(bt):
                    tout=tfwd(t,idx,mode!="oneway" and bool(lam))
                    maps[ep,idx]=tout[2].detach();native[ep,idx]=tout[0].detach()
                    off=sum(x.shape[0] for x in tm)
                    sm=sout[1][off:off+len(idx)].detach()
                    tm.append(tout[2].detach())
                    tstep(t,tout,idx,y,lam,mode,sm,gi)
                sstep(s,sout,torch.cat(tm),lam)
        tsched(t,ep)
        old.old.cross.cosine(s["opt"],ep+1,100)
    torch.cuda.synchronize(device)
    if mode!="oneway": check(gi.get("backbone_reverse_grad_norm",0)>0,"Missing teacher backbone gradient")
    te=teacher_eval(t,device)
    se,err=student_eval(s,student)
    trace=dict(teacher_initial_sha256=t["init"]["initial_model_sha256"],teacher_stream_end=old.stream_digest(t["rng"]),
               student_initial_sha256=s["init"]["initial_model_sha256"],student_stream_end=old.stream_digest(s["rng"]),
               head_init=s["head_init"],head_lr=s["head_lr"],teacher_optimizer=t["cfg"],student_optimizer=s["cfg"],
               max_abs_fold_error=err,train_seconds=time.monotonic()-started,**gi)
    t["probe"].close()
    return maps,native,te,se,trace

def run(teacher,subject,seed,gpu):
    device=_setup_device(gpu)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    manifest()
    frozen=glob.load_frozen()
    inputs=old.inner_split(frozen,subject,seed)
    orders,order_sha=old.make_orders(inputs,seed,frozen,device)
    hp=old.group_dir(teacher,subject,seed)
    check(glob.completed(hp,("evaluation.json","predictions.npz")),"Missing historical D")
    hr=protocol.read(hp/"evaluation.json")
    check(hr["train_uids"]==inputs["train_uids"] and hr["val_uids"]==inputs["val_uids"]
          and hr["order_sha256"]==order_sha,"Historical D split mismatch")
    out=folder(teacher,subject,seed);out.mkdir(parents=True,exist_ok=True)
    with (out/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if glob.completed(out,("evaluation.json","predictions.npz")): return
        y=np.asarray(inputs["split"]["y_test"])
        arrays=dict(y=y,uids=np.asarray(inputs["val_uids"],dtype=str))
        with np.load(hp/"predictions.npz",allow_pickle=False) as z:
            check(np.array_equal(y,z["y"]) and z["uids"].astype(str).tolist()==inputs["val_uids"],"D UID mismatch")
            historical={s:{h:z[f"{s}_D_temporal_{h}"].copy() for h in ("main","aux","fused")} for s in old.STUDENTS}
        base,base_native,base_te,base_trace=train_teacher_only(frozen,teacher,subject,seed,inputs,orders,device,"oneway")
        base_audit=audit_teacher_reference(teacher,subject,seed,inputs,order_sha,base,base_native,base_te)
        ce,_,ce_te,ce_trace=train_teacher_only(frozen,teacher,subject,seed,inputs,orders,device,"reverse_label_ce")
        for mode,vals in (("oneway",base_te),("reverse_label_ce",ce_te)):
            for h,v in vals.items(): arrays[f"teacher_{mode}_{h}"]=v
        records={}
        pilot=subject==1 and seed==666
        for student in old.STUDENTS:
            start=old.build_student(frozen,student,subject,seed,inputs["split"],device)
            href=hr["students"][student]["arms"]["D_temporal"]
            if pilot:
                zm,zn,zt,zs,zr=train_pair(frozen,teacher,student,subject,seed,inputs,orders,device,start,"oneway")
                za=audit_teacher_reference(teacher,subject,seed,inputs,order_sha,zm,zn,zt)
                for h in ("main","aux","fused"):
                    e=float(np.max(np.abs(zs[h]-historical[student][h])))
                    check(e<1e-5 and np.array_equal(zs[h].argmax(1),historical[student][h].argmax(1)),
                          f"Zero reverse student mismatch {teacher}/{student}/{h}: {e}")
                check(zr["student_stream_end"]==href["stream_end"] and zr["head_init"]==href["head_init"],
                      "Zero reverse student stream mismatch")
            else: za=None
            for h,v in historical[student].items(): arrays[f"{student}_oneway_student_{h}"]=v
            cs,ct=old.train_receiver(frozen,teacher,student,"D_temporal",subject,seed,inputs,start,orders,ce,
                                     order_sha,device)
            check(ct["stream_end"]==href["stream_end"] and ct["head_init"]==href["head_init"],"CE student stream mismatch")
            for h,v in cs.items(): arrays[f"{student}_reverse_label_ce_student_{h}"]=v
            bm,bn,bt,bs,br=train_pair(frozen,teacher,student,subject,seed,inputs,orders,device,start,"bidirectional")
            check(br["student_stream_end"]==href["stream_end"] and br["head_init"]==href["head_init"],
                  "Bidirectional student stream mismatch")
            for h,v in bs.items(): arrays[f"{student}_bidirectional_student_{h}"]=v
            for h,v in bt.items(): arrays[f"{student}_bidirectional_teacher_{h}"]=v
            records[student]=dict(bidirectional=br,reverse_label_ce_student=ct,zero_pilot=za,
                                  historical_D_trace=href)
            del start,bm,bn
        old.save_npz(out/"predictions.npz",**arrays)
        ev=dict(scope="inner_validation",teacher=teacher,subject=subject,seed=seed,manifest_sha256=fixed.sha(MANIFEST),
                train_uid_sha256=inputs["train_uid_sha256"],val_uid_sha256=inputs["val_uid_sha256"],order_sha256=order_sha,
                historical_evaluation_sha256=fixed.sha(hp/"evaluation.json"),baseline_teacher=base_trace,
                baseline_audit=base_audit,reverse_label_teacher=ce_trace,students=records)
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
