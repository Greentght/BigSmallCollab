"""Calibration-only frozen native-head residual distillation pilot."""
from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
            "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS",
            "BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[key]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import argparse, copy, fcntl, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from experiments.bidir import wcc_five_arm_001 as old
from experiments.bidir import run_mi_discriminative_complementarity_001 as mi
from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import wcc_final_protocol as protocol
from experiments.bidir.run_wcc_final import _setup_device
from experiments.storage import DATA_CACHE_ROOT, require_external_output

ROOT=require_external_output(DATA_CACHE_ROOT/"wcc_residual_001_v1")
TEACHERS=old.TEACHERS
STUDENTS=old.STUDENTS
HP=dict(steps=100,lr=.001,weight_decay=.01,clip=1.,temperature=1.,alpha=1.,
        optimizer="AdamW",batch="full_inner_train",init="zeros",loss="KL(q||p)")
def check(ok,msg):
    if not ok: raise ValueError(msg)
def folder(subject,seed): return ROOT/"native"/f"s{subject}_seed{seed}"
def source(subject,seed,model):
    p=mi.folder(subject,seed)
    check(mi.finished(p,model),"Missing or corrupt MI source "+model)
    with np.load(p/(model+".npz"),allow_pickle=False) as z:
        return {k:z[k].copy() for k in ("train_y","val_y","train_uids","val_uids",
                                         "train_main_logits","val_main_logits")}
def native_path(subject,seed,student): return folder(subject,seed)/(student+".npz")
def valid_native(subject,seed,student):
    p=native_path(subject,seed,student); m=p.with_suffix(".json")
    if not m.exists(): return False
    r=protocol.read(m)
    check(p.is_file() and fixed.sha(p)==r["npz_sha256"],"Corrupt native cache")
    check(r["code_sha256"]==fixed.sha(__file__),"Native cache code changed")
    return True
def extract(adapter,net,student,x,batch):
    net.eval()
    cap=mi.rel.NativeFeatures(net,student)
    hs,zs=[],[]
    try:
        with torch.no_grad():
            for chunk in x.split(batch):
                zs.append(adapter.forward(net,chunk)[1].detach())
                hs.append(cap.take(len(chunk)).detach())
    finally: cap.close()
    return torch.cat(hs),torch.cat(zs)
def native(frozen,subject,seed,student,inputs,orders,order_sha,device):
    if valid_native(subject,seed,student): return
    start=old.build_student(frozen,student,subject,seed,inputs["split"],device)
    adapter,net,rng,x,v,init=start
    cfg=old.opt_config(old.entry(frozen,"neurogpt",student)["student"])
    ident=old.native_identity(frozen,student,subject,seed,inputs,start,order_sha)
    ap=old.native_dir(student,subject,seed)
    check(old.valid_result(ap,ident),"Original A missing")
    ar=protocol.read(ap/"evaluation.json")
    with np.load(ap/"predictions.npz",allow_pickle=False) as d:
        az=d["output"].copy()
        check(np.array_equal(d["uids"].astype(str),np.asarray(inputs["val_uids"],dtype=str)) and
              np.array_equal(d["y"],inputs["split"]["y_test"]),"A UID mismatch")
    check(ar["optimizer"]==cfg and ar["order_sha256"]==order_sha and
          ar["initial_model_sha256"]==init["initial_model_sha256"] and
          ar["input_sha256"]==dict(train=init["train_sha"],val=init["val_sha"]),"A identity mismatch")
    labels=torch.as_tensor(inputs["split"]["y_cal"],dtype=torch.long,device=device)
    opt=old.optimizer(net,cfg); updates=0; starttime=time.monotonic()
    for ep,order in enumerate(orders):
        net.train()
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)): logits=adapter.forward(net,x[idx])[1]
            F.cross_entropy(logits,labels[idx],label_smoothing=cfg["label_smoothing"]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip_grad_norm"],error_if_nonfinite=True)
            opt.step(); updates+=1
        old.old.cross.cosine(opt,ep+1,100)
    torch.cuda.synchronize(device)
    check(updates==ar["trace"]["updates"] and old.stream_digest(rng)==ar["trace"]["stream_end"],
          "Native A RNG/update mismatch")
    h,z=extract(adapter,net,student,x,cfg["batch_size"])
    hv,zv=extract(adapter,net,student,v,cfg["batch_size"])
    maxerr=float(np.max(np.abs(zv.cpu().numpy()-az)))
    check(maxerr<1e-5 and np.array_equal(zv.cpu().numpy().argmax(1),az.argmax(1)),
          f"Native A output mismatch {student} {maxerr}")
    p=native_path(subject,seed,student);p.parent.mkdir(parents=True,exist_ok=True)
    arrays=dict(train_h=h.cpu().numpy(),train_z=z.cpu().numpy(),val_h=hv.cpu().numpy(),
                val_z=zv.cpu().numpy(),train_y=inputs["split"]["y_cal"],val_y=inputs["split"]["y_test"],
                train_uids=np.asarray(inputs["train_uids"],dtype=str),
                val_uids=np.asarray(inputs["val_uids"],dtype=str))
    check(all(np.isfinite(a).all() for a in (arrays["train_h"],arrays["train_z"],
          arrays["val_h"],arrays["val_z"])),"Nonfinite native features")
    old.save_npz(p,**arrays)
    old.write_json(p.with_suffix(".json"),dict(subject=subject,seed=seed,student=student,
        scope="inner_train_and_validation_only",identity=ident,source_A_sha256=fixed.sha(ap/"completion.json"),
        code_sha256=fixed.sha(__file__),npz_sha256=fixed.sha(p),max_A_logit_error=maxerr,
        updates=updates,stream_end=old.stream_digest(rng),optimizer=cfg,order_sha256=order_sha,
        seconds=time.monotonic()-starttime))
    print("native",subject,seed,student,"A_error",maxerr,flush=True)
def probs(z): return z.softmax(dim=1)
def advantage(t,s,y,assessment=None):
    assess=s if assessment is None else assessment
    ix=torch.arange(len(y),device=y.device)
    return (t.argmax(1)==y).to(s.dtype)*(t[ix,y]-assess[ix,y]).clamp_min(0)
def target(method,t,s,y,assessment=None):
    if method=="D": return t,None
    one=F.one_hot(y,2).to(s.dtype)
    if method=="F": return one,None
    a=advantage(t,s,y,assessment)
    other=t if method=="E" else one
    check(method in ("E","H"),"Unknown method")
    return (1-a[:,None])*s+a[:,None]*other,a
def fit(h,z,hv,zv,q):
    w=torch.zeros((2,h.shape[1]),device=h.device,requires_grad=True)
    b=torch.zeros(2,device=h.device,requires_grad=True)
    opt=torch.optim.AdamW([w,b],lr=HP["lr"],weight_decay=HP["weight_decay"])
    for _ in range(HP["steps"]):
        opt.zero_grad(set_to_none=True)
        out=z+F.linear(h,w,b)
        loss=F.kl_div(F.log_softmax(out,dim=1),q,reduction="batchmean")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([w,b],HP["clip"],error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        pred=zv+F.linear(hv,w,b)
        # Check the residual output algebra, without clipping the learned weights.
        ref=F.linear(hv,w,b)
        error=float((pred-zv-ref).abs().max())
        check(torch.isfinite(pred).all().item(),"Nonfinite residual")
    return pred.detach().cpu().numpy(),error
def heads(subject,seed,student,device,mode="full"):
    check(valid_native(subject,seed,student),"Native unavailable")
    with np.load(native_path(subject,seed,student),allow_pickle=False) as p:
        a={k:p[k].copy() for k in p.files}
    key=lambda x:torch.as_tensor(x,device=device)
    h,z,hv,zv=[key(a[k]) for k in ("train_h","train_z","val_h","val_z")]
    y=key(a["train_y"]);s=probs(z)
    preds={"A":a["val_z"]};adv={};err={}
    for teacher in TEACHERS:
        src=source(subject,seed,teacher)
        for k in ("train_y","val_y","train_uids","val_uids"):
            check(np.array_equal(a[k],src[k]),"Teacher/student UID mismatch "+k)
        t=probs(key(src["train_main_logits"]))
        preds[teacher+"_T"]=src["val_main_logits"]
        assessment=None
        if mode=="oof":
            from experiments.bidir import residual_oof_adapter as oa
            t,assessment=oa.probabilities(subject,seed,teacher,student,a["train_uids"],a["train_y"],device)
        for method in ("D","F","E","H"):
            name=method if method=="F" else teacher+"_"+method
            if name in preds: continue
            q,weight=target(method,t,s,y,assessment)
            out,er=fit(h,z,hv,zv,q.detach());preds[name]=out;err[name]=er
            if weight is not None and method=="E":
                adv[teacher]=weight.detach().cpu().numpy()
    p=ROOT/"heads"/mode/f"s{subject}_seed{seed}"/student
    p.mkdir(parents=True,exist_ok=True)
    old.save_npz(p/"predictions.npz",y=a["val_y"],uids=a["val_uids"],**preds)
    old.save_npz(p/"advantages.npz",**adv)
    old.write_json(p/"completion.json",dict(subject=subject,seed=seed,student=student,mode=mode,
        hp=HP,native_sha256=fixed.sha(native_path(subject,seed,student)),
        code_sha256=fixed.sha(__file__),pred_sha256=fixed.sha(p/"predictions.npz"),
        advantage_sha256=fixed.sha(p/"advantages.npz"),residual_algebra_max_error=err))
    print("heads",subject,seed,student,mode,flush=True)
def run(subject,seed,gpu,mode):
    device=_setup_device(gpu)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    frozen=old.get_frozen()
    inputs=old.inner_split(frozen,subject,seed)
    orders,order_sha=old.make_orders(inputs,seed,frozen,device)
    for student in STUDENTS:
        if mode=="full":
            native(frozen,subject,seed,student,inputs,orders,order_sha,device)
        heads(subject,seed,student,device,mode)
        torch.cuda.empty_cache()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--subject",type=int,choices=range(1,10),required=True)
    ap.add_argument("--seed",type=int,choices=old.SEEDS,required=True)
    ap.add_argument("--gpu",type=int,required=True)
    ap.add_argument("--mode",choices=("full","oof"),default="full")
    a=ap.parse_args();run(a.subject,a.seed,a.gpu,a.mode)
if __name__=="__main__": main()

