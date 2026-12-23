"""EEGNet replication of selective WCC using verified teacher-only caches."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[key]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse,fcntl,math
from copy import deepcopy
import numpy as np
import torch
from torch.nn import functional as F
from experiments.bidir import wcc_selective_c_20261217 as old
from experiments.bidir import wcc_linear_alignment_inner as a, wcc_linear_aggregate as l
from experiments.bidir import wcc_head_controls as b, wcc_post_tune_inner as p
from collab.all45_nocam_vs_kd import take
from collab.direct_fc_kd import effective_kd_weight
from experiments.storage import RESULTS_ROOT,require_external_output
f=a.f; check=a.check; post_loss=a.post_loss
ROOT=require_external_output(RESULTS_ROOT/"bidir/wcc_selective_c_eegnet_20261217")

def plain_student(arm,entry,start,device,seed,orders,y,weight,targets,teacher_agg):
    cfg,mod=entry["student"],entry["module"]
    original,forward,original_rng,train,val,_=start
    net,rng=deepcopy(original),deepcopy(original_rng)
    k=targets.shape[1]
    head=b.wcc.receiver(net,"eegnet","cam",k,seed,train.shape[-1],4).to(device)
    with torch.random.fork_rng(devices=[]):
        agg=l.Aggregate(k).to(device)
    opt=b.optimizer(net,cfg)
    lr=cfg["lr"]*mod["head_lr_mult"]*max(1.,mod["low_shot_lr_ref_trials"]/len(y))
    params=list(head.parameters())+list(agg.parameters())
    opt.add_param_group(dict(params=params,lr=lr,base_lr=lr))
    clip=list(net.parameters())+params
    trace=dict(initial_aggregate_sha=f.state_hash(agg),head_init=f.state_hash(head),head_lr=lr,updates=0)
    for ep,order in enumerate(orders):
        net.train()
        lam=effective_kd_weight(ep+1,mod["kd_weight"],mod["warmup_epochs"],mod["ramp_epochs"])
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)): native=forward(net,train[idx])
            _,maps=take(head,len(idx))
            maps=F.adaptive_avg_pool1d(maps,4)
            aux=agg(maps)
            loss=F.cross_entropy(native,y[idx],weight=weight,label_smoothing=cfg["label_smoothing"])
            loss=loss+F.cross_entropy(aux,y[idx],weight=weight)
            if arm=="post" and lam:
                loss=loss+lam*post_loss(targets[idx],maps,teacher_agg,agg,mod["temperature"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clip,cfg["clip_grad_norm"],error_if_nonfinite=True)
            opt.step()
            trace["updates"]+=1
        b.cross.cosine(opt,ep+1,100)
    net.eval(); head.eval(); agg.eval()
    parts={s:[] for s in ("main","aux","fusion")}
    with torch.no_grad():
        for chunk in val.split(cfg["batch_size"]):
            native=forward(net,chunk)
            _,maps=take(head,len(chunk))
            aux=agg(F.adaptive_avg_pool1d(maps,4))
            for key,v in dict(main=native,aux=aux,fusion=(native+aux)*.5).items(): parts[key].append(v.cpu())
    head.close()
    trace["final_aggregate_sha"]=f.state_hash(agg)
    return {k:torch.cat(v) for k,v in parts.items()},trace


def masked_student(entry,start,device,seed,orders,y,weight,targets,teacher_agg,mask,use_kd=True):
    cfg,mod=entry["student"],entry["module"]
    original,forward,original_rng,train,val,_=start
    net,rng=deepcopy(original),deepcopy(original_rng)
    k=targets.shape[1]
    head=b.wcc.receiver(net,"eegnet","cam",k,seed,train.shape[-1],4).to(device)
    with torch.random.fork_rng(devices=[]):
        agg=l.Aggregate(k).to(device)
    opt=b.optimizer(net,cfg)
    lr=cfg["lr"]*mod["head_lr_mult"]*max(1.,mod["low_shot_lr_ref_trials"]/len(y))
    params=list(head.parameters())+list(agg.parameters())
    opt.add_param_group(dict(params=params,lr=lr,base_lr=lr))
    clip=list(net.parameters())+params
    initial=f.state_hash(agg); head_init=f.state_hash(head); updates=0
    t=targets.detach()
    p1=t.softmax(1)
    entropy=-(p1*p1.clamp_min(1e-12).log()).sum(1)
    mass=(1-entropy/math.log(k)).clamp(0,1).sum(-1)
    mask=torch.as_tensor(mask,dtype=mass.dtype,device=device)
    denom=(mass*mask).sum()
    scale=float(mass.sum()/denom) if float(denom)>0 else 0.
    for ep,order in enumerate(orders):
        net.train()
        lam=effective_kd_weight(ep+1,mod["kd_weight"],mod["warmup_epochs"],mod["ramp_epochs"])
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)): native=forward(net,train[idx])
            _,maps=take(head,len(idx))
            maps=F.adaptive_avg_pool1d(maps,4)
            aux=agg(maps)
            loss=F.cross_entropy(native,y[idx],weight=weight,label_smoothing=cfg["label_smoothing"])
            loss=loss+F.cross_entropy(aux,y[idx],weight=weight)
            if lam and use_kd:
                temp=mod["temperature"]
                target=(teacher_agg(t[idx])/temp).softmax(1)
                logp=(agg(maps)/temp).log_softmax(1)
                kl=F.kl_div(logp,target,reduction="none").sum(1)*temp**2
                kd=(mass[idx]*mask[idx]*scale*kl).sum()/(mass[idx].sum()+1e-8)
                loss=loss+lam*kd
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clip,cfg["clip_grad_norm"],error_if_nonfinite=True)
            opt.step(); updates+=1
        b.cross.cosine(opt,ep+1,100)
    net.eval(); head.eval(); agg.eval()
    parts={s:[] for s in ("main","aux","fusion")}
    with torch.no_grad():
        for chunk in val.split(cfg["batch_size"]):
            native=forward(net,chunk)
            _,maps=take(head,len(chunk))
            aux=agg(F.adaptive_avg_pool1d(maps,4))
            for key,v in dict(main=native,aux=aux,fusion=(native+aux)*.5).items(): parts[key].append(v.cpu())
    head.close()
    return {k:torch.cat(v) for k,v in parts.items()},dict(initial_aggregate_sha=initial,head_init=head_init,head_lr=lr,
        updates=updates,final_aggregate_sha=f.state_hash(agg),mass_total=float(mass.sum()),
        mass_selected=float(denom),scale=scale,selected=int(mask.sum()))



def folder(job):
    ds,s,z=job
    return ROOT/"runs"/ds/("s%d_seed%d"%(s,z))

def valid(job):
    out=folder(job)
    if not (out/"done.json").exists(): return False
    check(a.read(out/"done.json")=={v:f.sha(out/v) for v in ("evaluation.json","predictions.npz")},"Corrupt completed run")
    check(a.read(out/"evaluation.json")["job"]==list(job),"Wrong completed job")
    return True

def run(job,ctx,device,pilot=False):
    ds,s,z=job; m,x,c,doc=ctx
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    split=a.prior.calibration((ds,s-1,z),m) if ds in b.mi.DATASETS else b.inputs(job,m,x)
    check(a.valid(job,f.digest(doc)),"Missing source teacher record")
    base=a.read(a.folder(job)/"evaluation.json")
    check(all(split[v]==base[v] for v in ("train","val","source")),"Split mismatch")
    check(old.valid(job),"Missing verified OOF teacher")
    prior=old.a.read(old.folder(job)/"evaluation.json")
    check(prior["prior_evaluation_sha"]==f.sha(a.folder(job)/"evaluation.json"),"Teacher source drift")
    check(prior["prior_predictions_sha"]==f.sha(a.folder(job)/"predictions.npz"),"Source predictions drift")
    protocol=m["protocol"] if ds in b.mi.DATASETS else x["parameters"]
    entry=c["parameters"]["tasks"][ds]["eegnet"]["dual"]
    y=torch.tensor(split["y_cal"],dtype=torch.long,device=device)
    k=len(np.unique(split["y_cal"])); weight=old.weights(split["y_cal"],k,ds,device)
    orders=old.orders_for(len(y),z,protocol,device)
    order_sha=f.array_sha(torch.stack(orders).cpu().numpy())
    check(order_sha==base["orders_sha"]==prior["orders_sha"],"Order mismatch")
    directory=p.CACHE/"teacher_targets"/ds/("s%d_seed%d"%(s,z))
    rec=a.read(directory/"manifest.json")
    check(rec["train_uids"]==split["train"] and rec["sha"]==f.sha(directory/"targets.pt"),"Teacher cache mismatch")
    data=torch.load(directory/"targets.pt",map_location=device,weights_only=True)
    targets=data["targets"]; agg=l.Aggregate(k).to(device)
    agg.load_state_dict(data["aggregate"]); agg.requires_grad_(False).eval()
    check(f.array_sha(targets.cpu().numpy())==base["teacher"]["targets_sha"]==prior["teacher_targets_sha"],"Teacher targets changed")
    check(f.state_hash(agg)==base["teacher"]["aggregate_sha"]==prior["teacher_aggregate_sha"],"Teacher Linear changed")
    with np.load(old.folder(job)/"predictions.npz",allow_pickle=False) as d:
        check(d["train_uids"].astype(str).tolist()==split["train"] and np.array_equal(d["train_y"],split["y_cal"]),"OOF UID/label mismatch")
        check(d["uids"].astype(str).tolist()==split["val"] and np.array_equal(d["y"],split["y_test"]),"Validation UID/label mismatch")
        oof_t=d["oof_teacher"].copy(); fullcorrect=d["full_teacher_correct"].copy()
    labels=np.asarray(split["y_cal"])
    with torch.no_grad():
        check(np.array_equal(fullcorrect,agg(targets).argmax(1).cpu().numpy()==labels),"Full teacher correctness drift")
    from sklearn.model_selection import StratifiedKFold
    oof_s=np.full((len(y),k),np.nan); coverage=np.zeros(len(y),int); folds=[]
    for i,(tr,te) in enumerate(StratifiedKFold(3,shuffle=True,random_state=z).split(np.zeros(len(y)),labels)):
        ss=old.subset(split,tr,te)
        record=dict(train=f.digest(ss["train"]),held=f.digest(ss["val"]),n_train=len(tr),n_held=len(te))
        check(record==prior["oof_folds"][i] and not set(ss["train"])&set(ss["val"]),"OOF fold mismatch")
        folds.append(record)
        yy=torch.tensor(ss["y_cal"],dtype=torch.long,device=device)
        ww=old.weights(ss["y_cal"],k,ds,device)
        oo=old.orders_for(len(tr),z,protocol,device)
        st=b.build(job,m,x,ss,"eegnet",k,device)
        seed=z+protocol["model_seed_offsets"]["eegnet"]+entry["module"]["head_seed_offset"]
        dummy=torch.zeros((len(tr),k,4),device=device)
        pp,_=plain_student("ce",entry,st,device,seed,oo,yy,ww,dummy,agg)
        oof_s[te]=pp["main"].numpy(); coverage[te]+=1
    check(np.all(coverage==1) and np.isfinite(oof_t).all() and np.isfinite(oof_s).all(),"OOF coverage")
    d=oof_t.argmax(1)==labels; e=d & (oof_s.argmax(1)!=labels)
    rng=np.random.default_rng(z+100000*s+int(f.digest(ds)[:8],16))
    rand=np.zeros(len(y),bool); rand[rng.choice(len(y),int(e.sum()),replace=False)]=True
    start=b.build(job,m,x,split,"eegnet",k,device)
    seed=z+protocol["model_seed_offsets"]["eegnet"]+entry["module"]["head_seed_offset"]
    net,forward,_,train,_,_=start
    head=b.wcc.receiver(net,"eegnet","cam",k,seed,train.shape[-1],4).to(device)
    net.eval()
    with torch.no_grad():
        forward(net,train[:1]); _,maps=take(head,1)
        temporal_shape=list(maps.shape)
    head.close()
    check(temporal_shape[1]==k and temporal_shape[-1]>=4,"Insufficient temporal positions")
    outputs={}; audit={}; replay={}
    for arm,mode in (("A","ce"),("C","post")):
        pred,tr=plain_student(mode,entry,start,device,seed,orders,y,weight,targets,agg)
        audit[arm]=tr
        outputs.update({arm+"_"+key:v.cpu().numpy() for key,v in pred.items()})
    for arm,mask in (("D",d),("E",e),("F",rand)):
        pred,tr=masked_student(entry,start,device,seed,orders,y,weight,targets,agg,mask)
        audit[arm]=tr
        outputs.update({arm+"_"+key:v.numpy() for key,v in pred.items()})
    for field in ("initial_aggregate_sha","head_init","head_lr","updates"):
        check(len({r[field] for r in audit.values()})==1,"Unmatched student "+field)
    if pilot:
        for arm,mode in (("A","ce"),("C","post")):
            mask=np.zeros(len(y),bool) if arm=="A" else np.ones(len(y),bool)
            pred,tr=masked_student(entry,start,device,seed,orders,y,weight,targets,agg,mask,use_kd=arm!="A")
            for key,v in pred.items():
                delta=float(np.max(np.abs(v.numpy()-outputs[arm+"_"+key])))
                replay[arm+"_"+key]=delta
                check(delta<1e-6,"Student replay mismatch "+arm+" "+key+" "+str(delta))
    for arm,mask in (("D",d),("E",e),("F",rand)):
        audit[arm]["class_counts"]=np.bincount(labels[mask],minlength=k).tolist()
    out=folder(job); out.mkdir(parents=True,exist_ok=True)
    tmp=out/"predictions.tmp.npz"
    np.savez_compressed(tmp,y=split["y_test"],uids=np.asarray(split["val"]),train_y=labels,
        train_uids=np.asarray(split["train"]),oof_teacher=oof_t,oof_student=oof_s,
        mask_D=d,mask_E=e,mask_F=rand,full_teacher_correct=fullcorrect,**outputs)
    tmp.replace(out/"predictions.npz")
    result=dict(job=list(job),source=split["source"],train_uid_sha=f.digest(split["train"]),
        val_uid_sha=f.digest(split["val"]),orders_sha=order_sha,teacher_targets_sha=base["teacher"]["targets_sha"],
        teacher_aggregate_sha=base["teacher"]["aggregate_sha"],student=start[-1],student_recipe=entry,
        temporal_logits_shape=temporal_shape,teacher_oof_source_sha=f.sha(old.folder(job)/"predictions.npz"),
        oof_folds=folds,oof_coverage=int(coverage.sum()),oof_full_teacher_correct_agreement=float((d==fullcorrect).mean()),
        oof_teacher_correct=int(d.sum()),full_teacher_correct=int(fullcorrect.sum()),replay=replay,arms=audit)
    f.write_json(out/"evaluation.json",result)
    f.write_json(out/"done.json",{v:f.sha(out/v) for v in ("evaluation.json","predictions.npz")})
    print("COMPLETE",job,"D/E/F",int(d.sum()),int(e.sum()),int(rand.sum()),flush=True)

def worker(gpu,index):
    job=a.jobs()[index]; device=b.wcc._setup_device(gpu); ctx=a.context()
    out=folder(job); out.mkdir(parents=True,exist_ok=True)
    with (out/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not valid(job): run(job,ctx,device,pilot=job[1:]==(1,666))
        check(valid(job),"Missing completion")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--gpu",type=int,required=True); ap.add_argument("--index",type=int,required=True)
    ap.add_argument("--folder",required=True); args=ap.parse_args()
    check(args.folder==str(ROOT),"Invalid folder")
    worker(args.gpu,args.index)
