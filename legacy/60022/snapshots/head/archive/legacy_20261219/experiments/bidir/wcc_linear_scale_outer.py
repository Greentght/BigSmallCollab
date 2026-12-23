"""Calibration-only scale replay for the frozen C grid."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[key]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse,fcntl,hashlib,json,time
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from experiments.bidir import wcc_linear_grid_v4 as grid
from experiments.bidir import wcc_linear_erp_mirepnet_v4 as erp
from experiments.bidir import wcc_linear_grid_worker_fixed
from experiments.bidir import wcc_head_controls as b
from experiments.bidir import wcc_linear_aggregate as linear
from experiments.bidir import wcc_linear_alignment_inner as inner
from experiments.storage import RESULTS_ROOT,REPORTS_ROOT,require_external_output,require_report_output
f=grid.f
check=grid.check
read=grid.read
NAME="wcc_linear_scale_outer_v1"
ROOT=require_external_output(RESULTS_ROOT/"bidir"/NAME)
REPORT=require_report_output(REPORTS_ROOT/NAME/"report.md").parent

def jobs():return grid.jobs()+erp.jobs()
def original(job):return erp if job[0]=="mirepnet" and job[1]!="BNCI2014001" else grid
def folder(job):
    t,d,s,z=job
    return ROOT/"runs"/t/d/f"s{s}_seed{z}"
def scale(main,aux):
    a=np.asarray(main,dtype=np.float64); b_=np.asarray(aux,dtype=np.float64)
    check(a.shape==b_.shape and a.ndim==2 and a.size>0,"invalid calibration shape")
    check(np.isfinite(a).all() and np.isfinite(b_).all(),"nonfinite calibration logits")
    sm=float(np.std(a,dtype=np.float64)); sa=float(np.std(b_,dtype=np.float64))
    check(np.isfinite(sm) and np.isfinite(sa) and sm>1e-12 and sa>1e-12,"degenerate calibration scale")
    value=sm/sa
    check(np.isfinite(value) and value>0,"invalid scale direction")
    return dict(main_std=sm,aux_std=sa,scale=value,ddof=0,axis="all calibration trials and classes",
                n_trials=len(a),n_classes=a.shape[1],main_sha=f.array_sha(a),aux_sha=f.array_sha(b_))

def capture(name,entry,start,device,seed,orders,y,weight,targets,teacher_agg):
    cfg,mod=entry["student"],entry["module"]
    original_net,forward,original_rng,train,val,_=start
    net,rng=deepcopy(original_net),deepcopy(original_rng)
    k=targets.shape[1]
    head=b.wcc.receiver(net,name,"cam",k,seed,train.shape[-1],4).to(device)
    with torch.random.fork_rng(devices=[]):agg=linear.Aggregate(k).to(device)
    opt=b.optimizer(net,cfg)
    lr=cfg["lr"]*mod["head_lr_mult"]*max(1.,mod["low_shot_lr_ref_trials"]/len(y))
    params=list(head.parameters())+list(agg.parameters())
    opt.add_param_group(dict(params=params,lr=lr,base_lr=lr))
    clip=list(net.parameters())+params
    for ep,order in enumerate(orders):
        net.train()
        lam=linear.effective_kd_weight(ep+1,mod["kd_weight"],mod["warmup_epochs"],mod["ramp_epochs"])
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)):native=forward(net,train[idx])
            _,maps=b.take(head,len(idx))
            maps=F.adaptive_avg_pool1d(maps,4)
            aux=agg(maps)
            loss=F.cross_entropy(native,y[idx],weight=weight,label_smoothing=cfg["label_smoothing"])+F.cross_entropy(aux,y[idx],weight=weight)
            if lam:loss=loss+lam*inner.post_loss(targets[idx],maps,teacher_agg,agg,mod["temperature"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clip,cfg["clip_grad_norm"],error_if_nonfinite=True)
            opt.step()
        b.cross.cosine(opt,ep+1,100)
    torch.cuda.synchronize(device)
    net.eval();head.eval();agg.eval()
    def predict(values):
        parts={k:[] for k in ("main","aux")}
        with torch.no_grad():
            for chunk in values.split(cfg["batch_size"]):
                native=forward(net,chunk)
                _,maps=b.take(head,len(chunk))
                aux=agg(F.adaptive_avg_pool1d(maps,4))
                parts["main"].append(native.cpu());parts["aux"].append(aux.cpu())
        return {k:torch.cat(v).numpy() for k,v in parts.items()}
    test=predict(val)
    cal=predict(train)
    head.close()
    return test,cal

def context():
    a=read(grid.ROOT/"manifest.json"); e=read(erp.ROOT/"manifest.json")
    for doc in (a,e):
        for group in ("code","implementation_sha"):
            for path,expected in doc[group].items():check(f.sha(f.ROOT/path)==expected,"source drift: "+path)
        paths=(b.mi.ROOT/"frozen.json",b.erp.ROOT/"frozen.json",grid.old.ROOT/"manifest.json")
        check([f.sha(p) for p in paths]==doc["source_sha"],"source manifests changed")
    doc=dict(name=NAME,jobs=[list(j) for j in jobs()],seeds=list(grid.old.SEEDS),
        source_manifests={str(p):f.sha(p) for p in (grid.ROOT/"manifest.json",erp.ROOT/"manifest.json")},
        code={p:f.sha(f.ROOT/p) for p in ("experiments/bidir/wcc_linear_scale_outer.py","experiments/bidir/queue_wcc_linear_scale_outer.py")},
        scale="float64 global std(main_cal,ddof=0)/std(aux_cal,ddof=0); positive finite; reject <=1e-12",
        inference=["0.5*main+0.5*scale*aux","(1-alpha)*main+alpha*scale*aux"],
        alpha=grid.ALPHA if hasattr(grid,"ALPHA") else {"BNCI2014001":.8,"BNCI2014008":0.,"Nakanishi2015":.7},
        source_logits="original frozen outer predictions; replay outputs checked only",
        parity="max absolute <= 1e-5 and identical argmax; teacher target and aggregate SHA exact",
        torch=str(torch.__version__),numpy=str(np.__version__))
    return doc

def prepare():
    doc=context();ROOT.mkdir(parents=True,exist_ok=True)
    path=ROOT/"manifest.json"
    if path.exists():check(read(path)==doc,"scale manifest drift")
    else:f.write_json(path,doc)
    print("prepared",ROOT,len(jobs()),f.digest(doc),flush=True)

def valid(job,identity):
    p=folder(job)
    if not (p/"completion.json").exists():return False
    check(read(p/"completion.json")=={"evaluation.json":f.sha(p/"evaluation.json")},"completion hash")
    r=read(p/"evaluation.json")
    check(r["job"]==list(job) and r["identity"]==identity,"identity mismatch")
    return True

class Finished(Exception):pass

def run(job,identity,device):
    src=original(job)
    olddir=src.folder(job)
    olddoc=read(src.ROOT/"manifest.json")
    check(src.valid(job,f.digest(olddoc)),"original missing")
    rec=read(olddir/"evaluation.json")
    with np.load(olddir/"predictions.npz",allow_pickle=False) as z:
        saved={k:z[k].copy() for k in z.files}
    m=read(b.mi.ROOT/"frozen.json");x=read(b.erp.ROOT/"frozen.json")
    original_teacher=linear.teacher
    originals=(b.build,b.TEACHER,b.UnifiedPack4TeacherProbe,b.cross.make_probe)
    def hook(oldjob,mi,erp_f,split,dev,entry,orders,y,k,weight):
        targets,pred,agg,trace=original_teacher(oldjob,mi,erp_f,split,dev,entry,orders,y,k,weight)
        check(trace["targets_sha"]==rec["teacher"]["targets_sha"],"teacher target replay mismatch")
        check(trace["aggregate_sha"]==rec["teacher"]["aggregate_sha"],"teacher aggregate replay mismatch")
        check(saved["uids"].astype(str).tolist()==split["val"] and np.array_equal(saved["y"],split["y_test"]),"test split mismatch")
        check(np.array_equal(pred.cpu().numpy().argmax(1),saved["teacher"].argmax(1)),"teacher predictions differ")
        check(split["train"]==rec["train"] and split["val"]==rec["val"] and split["source"]==rec["source"],"split identity mismatch")
        t,d,s,z=job
        protocol=mi["protocol"] if d in b.mi.DATASETS else erp_f["parameters"]
        b.TEACHER="neurogpt"
        result={}
        for name in grid.STUDENTS:
            cfg=deepcopy(entry)
            cfg["student"]=entry["students"][name]
            cfg["module"]=entry["student_modules"][name]
            start=b.build(oldjob,mi,erp_f,split,name,k,dev)
            seed=z+protocol["model_seed_offsets"][name]+cfg["module"]["head_seed_offset"]
            test,cal=capture(name,cfg,start,dev,seed,orders,y,weight,targets,agg)
            parity={}
            for head in ("main","aux"):
                expected=saved[name+"_"+head]; actual=test[head]
                check(expected.shape==actual.shape and np.isfinite(actual).all(),"invalid replay output")
                diff=float(np.max(np.abs(expected.astype(float)-actual.astype(float))))
                same=bool(np.array_equal(expected.argmax(1),actual.argmax(1)))
                check(diff<=1e-5 and same,f"{name} {head} replay mismatch {diff}")
                parity[head]=dict(max_abs=diff,argmax_equal=same)
            result[name]=dict(calibration=scale(cal["main"],cal["aux"]),parity=parity,initial=start[-1])
        out=folder(job);out.mkdir(parents=True,exist_ok=True)
        record=dict(job=list(job),identity=identity,source=str(olddir),source_completion_sha=f.sha(olddir/"completion.json"),
            teacher_targets_sha=trace["targets_sha"],students=result,train_uid_sha=f.digest(split["train"]),
            test_uid_sha=f.digest(split["val"]))
        f.write_json(out/"evaluation.json",record)
        f.write_json(out/"completion.json",{"evaluation.json":f.sha(out/"evaluation.json")})
        raise Finished()
    linear.teacher=hook
    try:
        src.run(job,(m,x,olddoc),device)
        raise RuntimeError("replay hook not reached")
    except Finished:pass
    finally:
        linear.teacher=original_teacher
        b.build,b.TEACHER,b.UnifiedPack4TeacherProbe,b.cross.make_probe=originals

def worker(gpu,indices):
    doc=read(ROOT/"manifest.json");check(doc==context(),"scale manifest drift")
    identity=f.digest(doc);device=b.wcc._setup_device(gpu)
    torch.empty(1,device=device)
    for index in indices:
        job=jobs()[index];out=folder(job);out.mkdir(parents=True,exist_ok=True)
        with (out/"run.lock").open("a") as lk:
            fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not valid(job,identity):
                print("start",job,flush=True);run(job,identity,device)
                check(valid(job,identity),"missing result");print("done",job,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--prepare",action="store_true");p.add_argument("--folder")
    p.add_argument("--gpu",type=int);p.add_argument("--worker",type=int,nargs="+");a=p.parse_args()
    if a.prepare:prepare()
    elif a.worker is not None:
        check(a.folder==str(ROOT),"invalid output");worker(a.gpu,a.worker)
    else:p.error("action required")

