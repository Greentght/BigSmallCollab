"""Recover independent native CE classifier inputs for the frozen MI 43/101 split."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[key]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse, fcntl, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from experiments.bidir import fixed_fewshot as f, wcc_final_protocol as p, ce_rng_replay as replay
from experiments.bidir import wcc_final_preprocessing as prep, all45_nocam_vs_kd_protocol as refs
from experiments.bidir import wcc_head_controls as controls
from experiments.storage import RESULTS_ROOT, DATA_CACHE_ROOT, require_external_output

NAME="mi001_csp_probe_43_101_v1"
ROOT=require_external_output(RESULTS_ROOT/"bidir"/NAME)
CACHE=require_external_output(DATA_CACHE_ROOT/NAME)
FROZEN=p.ROOT/"frozen.json"
MODELS=("mirepnet","cbramod","neurogpt","ifnet","eegnet","adfcnn")
DS="BNCI2014001"
JOBS=[(s,z) for s in range(1,10) for z in (666,667,668)]
def check(ok,msg):
    if not ok: raise ValueError(msg)
def atomic_npz(path, **arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,**arrays)
    tmp.replace(path)
def frozen():
    data=p.read(FROZEN)
    check(data["protocol"]==f.load_protocol(),"protocol drift")
    return data
def split_for(s,z,m):
    src,sp,cal,test=f.data_for(DS,s-1,z,m["protocol"])
    ref=m["splits"][f"{DS}:{s-1}:{z}"]
    check(cal==ref["calibration_uids"] and f.uid_hash(cal)==ref["train_uid_sha256"] and
          f.uid_hash(test)==ref["test_uid_sha256"] and src.source_manifest_sha256==ref["source_manifest_sha256"],"split drift")
    check(len(cal)==len(sp["y_cal"])==43 and len(test)==len(sp["y_test"])==101 and not set(cal)&set(test),"invalid split")
    sp.update(train=cal,val=test)
    return src,sp
def ref_for(name,s,z,m):
    pair=(name+"_ifnet") if name in ("mirepnet","cbramod","neurogpt") else ("neurogpt_"+name)
    return m["references"][p.ref_key(pair,DS,s-1,z)]["ce"][name]
def classifier(net,name):
    if name in ("mirepnet","cbramod"): return net.clshead if name=="mirepnet" else net.classifier
    if name=="neurogpt": return net.final_layer
    if name=="ifnet": return net.fc
    if name=="eegnet": return net.fc1
    if name=="adfcnn": return net.classifier[0]
    raise ValueError(name)
def run(s,z,name,device,m):
    src,sp=split_for(s,z,m)
    out=ROOT/"features"/f"s{s}_seed{z}"/f"{name}.npz"
    meta=out.with_suffix(".json")
    raw=CACHE/"raw"/f"s{s}_seed{z}.npz"
    raw.parent.mkdir(parents=True,exist_ok=True)
    with raw.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        raw_data=dict(train_x=sp["x_cal_raw"],test_x=sp["x_test_raw"],
            train_uid=np.asarray(sp["train"],dtype=str),test_uid=np.asarray(sp["val"],dtype=str),
            train_y=np.asarray(sp["y_cal"],dtype=np.int64),test_y=np.asarray(sp["y_test"],dtype=np.int64),sfreq=np.asarray(250))
        if not raw.exists(): atomic_npz(raw,**raw_data)
        else:
            with np.load(raw,allow_pickle=False) as a:
                check(all(np.array_equal(a[k],v) for k,v in raw_data.items()),"raw cache mismatch")
    ref=ref_for(name,s,z,m)
    for k,v in (("source_manifest_sha256",src.source_manifest_sha256),("train_uid_sha256",f.uid_hash(sp["train"])),("test_uid_sha256",f.uid_hash(sp["val"]))):
        check(ref["identity"][k]==v,"CE reference "+k)
    refs.verify_record(ref)
    identity=dict(name=name,dataset=DS,subject=s,seed=z,reference=ref,source=src.source_manifest_sha256,
        train_uid_sha256=f.uid_hash(sp["train"]),test_uid_sha256=f.uid_hash(sp["val"]),
        raw_sha256=f.sha(raw),code_sha256=f.sha(__file__),frozen_sha256=f.sha(FROZEN))
    if out.exists() or meta.exists():
        check(out.exists() and meta.exists(),"partial feature output")
        record=p.read(meta)
        check(record["identity"]==identity and record["feature_sha256"]==f.sha(out),"feature identity drift")
        return
    adapter,net,rng,trace=replay.build(name,DS,sp,2,z,device,ref,m["protocol"])
    controls.mi.validate_initial_trace(trace,name,ref)
    train,test,preprocessing=prep.prepare_input(name,DS,sp,adapter)
    train,test=train.to(device),test.to(device)
    cfg=ref["parameters"]
    opt=controls.optimizer(net,dict(optimizer=cfg["optimizer_type"],**{k:cfg[k] for k in ("lr","weight_decay","optimizer_eps","optimizer_betas","clip_grad_norm","batch_size","label_smoothing")}))
    generator=torch.Generator().manual_seed(z+m["protocol"]["shuffle_seed_offset"])
    y=torch.as_tensor(sp["y_cal"],dtype=torch.long,device=device)
    started=time.monotonic()
    for ep in range(100):
        net.train()
        order=torch.randperm(len(y),generator=generator).to(device)
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)): logits=adapter.forward(net,train[idx])[1]
            F.cross_entropy(logits,y[idx],label_smoothing=cfg["label_smoothing"]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip_grad_norm"],error_if_nonfinite=True)
            opt.step()
        factor=.5*(1+np.cos(np.pi*(ep+1)/100))
        for group in opt.param_groups: group["lr"]=cfg["lr"]*factor
    net.eval()
    captured=[]
    hook=classifier(net,name).register_forward_pre_hook(lambda mod,args: captured.append(args[0].detach().flatten(1).cpu()))
    h,logits=[],[]
    try:
        with torch.no_grad():
            for values in (train,test):
                hs,ls=[],[]
                for chunk in values.split(cfg["batch_size"]):
                    captured.clear()
                    ls.append(adapter.forward(net,chunk)[1].detach().cpu())
                    check(len(captured)==1,"classifier called multiple times")
                    hs.append(captured[0])
                h.append(torch.cat(hs).numpy()); logits.append(torch.cat(ls).numpy())
    finally: hook.remove()
    check(all(np.isfinite(a).all() for a in h+logits),"nonfinite features or logits")
    uid,labels,baseline=refs.prediction(ref["path"],name)
    check(uid.tolist()==sp["val"] and np.array_equal(labels,sp["y_test"]),"reference prediction split mismatch")
    target=baseline.argmax(1) if baseline.ndim==2 else baseline
    actual=logits[1].argmax(1)
    mismatch=int(np.sum(target!=actual))
    check(mismatch==0,f"native CE prediction mismatch {name} s{s} seed{z}: {mismatch}")
    diff=None if baseline.ndim!=2 else float(np.max(np.abs(baseline-logits[1])))
    atomic_npz(out,train_h=h[0],test_h=h[1],train_uid=raw_data["train_uid"],test_uid=raw_data["test_uid"],
        train_y=raw_data["train_y"],test_y=raw_data["test_y"],train_logits=logits[0],test_logits=logits[1])
    f.write_json(meta,dict(identity=identity,feature_sha256=f.sha(out),initial=trace,preprocessing=preprocessing,
        native_prediction_mismatches=mismatch,reference_max_abs_logit_diff=diff,
        feature_location=type(classifier(net,name)).__name__+" input, flattened",
        dimensions=[list(a.shape) for a in h],epochs=100,train_seconds=time.monotonic()-started))
    print("COMPLETE",s,z,name,h[0].shape,"reference_max_abs",diff,flush=True)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--subject",type=int,required=True);ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--model",choices=MODELS,required=True);ap.add_argument("--gpu",type=int,required=True)
    ap.add_argument("--folder",required=True)
    a=ap.parse_args()
    check(Path(a.folder)==ROOT and (a.subject,a.seed) in JOBS,"invalid job")
    check(os.getpriority(os.PRIO_PROCESS,0)>=10,"nice>=10 required")
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1: torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.cuda.set_device(a.gpu)
    check(torch.__version__=="2.1.0+cu118","native environment mismatch")
    out=ROOT/"features"/f"s{a.subject}_seed{a.seed}"
    out.mkdir(parents=True,exist_ok=True)
    with (out/f"{a.model}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(a.subject,a.seed,a.model,torch.device(f"cuda:{a.gpu}"),frozen())
if __name__=="__main__": main()

