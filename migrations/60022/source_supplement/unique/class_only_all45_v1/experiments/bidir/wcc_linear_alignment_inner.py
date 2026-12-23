"""Matched linear readout controls with offline frozen teacher targets."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[key]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"

import argparse
import fcntl
import math
from pathlib import Path
from copy import deepcopy
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from experiments.bidir import wcc_linear_aggregate as l
from experiments.bidir import wcc_head_controls as b
from experiments.bidir import wcc_mi_matched_inner as prior
from experiments.storage import RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output
from collab.direct_fc_kd import effective_kd_weight
from collab.all45_nocam_vs_kd import take

f=b.f
read=b.read
check=b.check
ROOT=require_external_output(RESULTS_ROOT/"bidir/wcc_linear_alignment_inner_v1")
REPORT=require_report_output(REPORTS_ROOT/"wcc_linear_alignment_inner_v1"/"report.md").parent
ARMS=("ce","pre","post")
def jobs(): return l.jobs()
def folder(job):
    ds,s,z=job
    return ROOT/"runs"/ds/("s%d_seed%d"%(s,z))

def context():
    old=read(l.ROOT/"manifest.json")
    m=read(b.mi.ROOT/"frozen.json")
    x=read(b.erp.ROOT/"frozen.json")
    check(old["source_frozen_sha256"]==[f.sha(p.ROOT/"frozen.json") for p in (b.mi,b.erp)],"Frozen sources changed")
    check(old["parameters"]==f.parameter_yaml(b.CONFIG),"Original recipes changed")
    check(m["protocol"]==f.load_protocol(),"Protocol changed")
    files=["experiments/bidir/wcc_linear_alignment_inner.py","experiments/bidir/wcc_linear_aggregate.py",
           "experiments/bidir/queue_wcc_linear_alignment_inner.py","experiments/bidir/report_wcc_linear_alignment_inner.py",
           "experiments/bidir/wcc_head_controls.py","experiments/bidir/wcc_mi_matched_inner.py",
           "experiments/bidir/run_wcc_final.py","collab/window_class_cam_kd.py",
           "collab/temporal_cam.py","collab/unified_pack4_probe.py"]
    doc=dict(scope="calibration_inner_only",jobs=[list(j) for j in jobs()],arms=list(ARMS),
        original_manifest_sha=f.sha(l.ROOT/"manifest.json"),source_frozen_sha=old["source_frozen_sha256"],
        code={p:f.sha(f.ROOT/p) for p in files},epochs=100,
        method="native CE + learned linear auxiliary CE; pre window KL or post linear KL",
        post_weight="sum of original T1 entropy gates over 4 windows, normalized over batch; T squared",
        torch=str(torch.__version__),numpy=str(np.__version__))
    return m,x,old,doc

def initialize():
    *_,doc=context()
    ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/"manifest.json").exists(): check(read(ROOT/"manifest.json")==doc,"Manifest changed")
    else: f.write_json(ROOT/"manifest.json",doc)
    check(len(jobs())==81 and len(set(jobs()))==81,"Unexpected job count")
    q=torch.randn(3,2,4)
    with torch.random.fork_rng(devices=[]):
        agg=l.Aggregate(2)
    check(torch.allclose(agg(q).softmax(1),q.mean(-1).softmax(1),atol=1e-6),"Initial aggregation mismatch")
    print("prepared",len(jobs()),f.digest(doc),flush=True)

def post_loss(teacher_maps,student_maps,teacher_agg,student_agg,temp):
    # Match the sum of the original per-window gate weights for each trial.
    t=teacher_maps.detach()
    p1=t.softmax(1)
    entropy=-(p1*p1.clamp_min(1e-12).log()).sum(1)
    mass=(1-entropy/math.log(t.shape[1])).clamp(0,1).sum(-1)
    target=(teacher_agg(t)/temp).softmax(1)
    logp=(student_agg(student_maps)/temp).log_softmax(1)
    kl=F.kl_div(logp,target,reduction="none").sum(1)*temp**2
    return (mass*kl).sum()/(mass.sum()+1e-8)

def student(arm,entry,start,device,seed,orders,y,weight,targets,teacher_agg):
    cfg,mod=entry["student"],entry["module"]
    original,forward,original_rng,train,val,_=start
    net,rng=deepcopy(original),deepcopy(original_rng)
    k=targets.shape[1]
    head=b.wcc.receiver(net,"ifnet","cam",k,seed,train.shape[-1],4).to(device)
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

def run(job,ctx,device):
    ds,s,z=job
    m,x,old,doc=ctx
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    if ds in b.mi.DATASETS:
        split=prior.calibration((ds,s-1,z),m)
    else:
        split=b.inputs(job,m,x)
    oldid=f.digest(old)
    check(l.valid(job,oldid),"Original learned record missing")
    baseline=read(l.directory(job)/"evaluation.json")
    check(split["train"]==baseline["train"] and split["val"]==baseline["val"]
          and split["source"]==baseline["source"],"Original split mismatch")
    y=torch.tensor(split["y_cal"],dtype=torch.long,device=device)
    k=len(np.unique(split["y_cal"]))
    w=b.erp.class_weights(split["y_cal"],k,ds=="BNCI2014008")
    weight=None if w is None else torch.tensor(w,device=device,dtype=torch.float)
    protocol=m["protocol"] if ds in b.mi.DATASETS else x["parameters"]
    gen=torch.Generator().manual_seed(z+protocol["shuffle_seed_offset"])
    orders=[torch.randperm(len(y),generator=gen).to(device) for _ in range(100)]
    entry=old["parameters"]["tasks"][ds]["ifnet"]["dual"]
    targets,pred,agg,trace=l.teacher(job,m,x,split,device,entry,orders,y,k,weight)
    start=b.build(job,m,x,split,"ifnet",k,device)
    seed=z+protocol["model_seed_offsets"]["ifnet"]+entry["module"]["head_seed_offset"]
    outputs={}
    traces={}
    for arm in ARMS:
        if arm=="pre":
            scores,tr=l.student("learned",entry,start,device,seed,orders,y,weight,targets,agg)
            scores={k:v.cpu() for k,v in scores.items()}
        else:
            scores,tr=student(arm,entry,start,device,seed,orders,y,weight,targets,agg)
        traces[arm]=tr
        outputs.update({arm+"_"+k:v.numpy() for k,v in scores.items()})
    check(len({v["initial_aggregate_sha"] for v in traces.values()})==1,"Aggregate init mismatch")
    parity=dict(target_hash_match=trace["targets_sha"]==baseline["teacher"]["targets_sha"],
                teacher_aggregate_match=trace["aggregate_sha"]==baseline["teacher"]["aggregate_sha"])
    with np.load(l.directory(job)/"predictions.npz",allow_pickle=False) as prev:
        check(prev["uids"].astype(str).tolist()==split["val"] and np.array_equal(prev["y"],split["y_test"]),
              "Original prediction split mismatch")
        for key in ("main","aux","fusion"):
            a=outputs["pre_"+key]; c=prev["ifnet_learned_"+key]
            parity[key]=dict(max_abs=float(np.max(np.abs(a-c))),prediction_differences=int((a.argmax(1)!=c.argmax(1)).sum()))
    arrays=dict(y=split["y_test"],uids=np.asarray(split["val"]),teacher=pred.cpu().numpy(),**outputs)
    check(all(np.isfinite(v).all() for k,v in arrays.items() if k!="uids"),"Nonfinite predictions")
    result=dict(job=list(job),identity=f.digest(doc),source=split["source"],train=split["train"],val=split["val"],
                train_uid_sha=f.digest(split["train"]),val_uid_sha=f.digest(split["val"]),
                orders_sha=f.array_sha(torch.stack(orders).cpu().numpy()),teacher=trace,
                student=start[-1],arms=traces,original_replay=parity)
    out=folder(job); out.mkdir(parents=True,exist_ok=True)
    tmp=out/"predictions.tmp.npz"; np.savez_compressed(tmp,**arrays); tmp.replace(out/"predictions.npz")
    f.write_json(out/"evaluation.json",result)
    f.write_json(out/"completion.json",{k:f.sha(out/k) for k in ("evaluation.json","predictions.npz")})

def valid(job,identity):
    out=folder(job)
    if not (out/"completion.json").exists(): return False
    check(read(out/"completion.json")=={k:f.sha(out/k) for k in ("evaluation.json","predictions.npz")},"Corrupt result")
    r=read(out/"evaluation.json")
    check(r["identity"]==identity and r["job"]==list(job),"Changed result identity")
    return True

def worker(gpu,indices):
    ctx=context()
    check(read(ROOT/"manifest.json")==ctx[-1],"Manifest drift")
    device=b.wcc._setup_device(gpu)
    torch.empty(1,device=device)
    for index in indices:
        job=jobs()[index]
        out=folder(job); out.mkdir(parents=True,exist_ok=True)
        with (out/"run.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not valid(job,f.digest(ctx[-1])): run(job,ctx,device)
            check(valid(job,f.digest(ctx[-1])),"Missing result")
        print("done",job,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--worker",type=int,nargs="+")
    parser.add_argument("--gpu",type=int)
    parser.add_argument("--folder")
    args=parser.parse_args()
    if args.prepare: initialize()
    elif args.worker is not None:
        check(args.folder==str(ROOT),"Invalid folder")
        worker(args.gpu,args.worker)
    else: parser.error("Specify action")

