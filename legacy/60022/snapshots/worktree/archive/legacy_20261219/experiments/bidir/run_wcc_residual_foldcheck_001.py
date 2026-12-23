"""Verify residual folding against actual native classifiers on one pilot."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[k]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import argparse,fcntl,subprocess,sys,time
import numpy as np
import torch
from torch.nn import functional as F
from experiments.bidir import run_wcc_residual_001 as r
from experiments.bidir.queue_wcc_final import RESOURCE_LOCK,eligible_gpus,settings,shared_workers,snapshot
from experiments.storage import require_report_output
def worker(gpu):
    dev=r._setup_device(gpu)
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    frozen=r.old.get_frozen();inputs=r.old.inner_split(frozen,1,666)
    orders,_=r.old.make_orders(inputs,666,frozen,dev)
    result={}
    for student in r.STUDENTS:
        adapter,net,rng,x,v,init=r.old.build_student(frozen,student,1,666,inputs["split"],dev)
        cfg=r.old.opt_config(r.old.entry(frozen,"neurogpt",student)["student"])
        y=torch.as_tensor(inputs["split"]["y_cal"],dtype=torch.long,device=dev)
        opt=r.old.optimizer(net,cfg)
        for ep,order in enumerate(orders):
            net.train()
            for idx in order.split(cfg["batch_size"]):
                opt.zero_grad(set_to_none=True)
                with rng.use(len(idx)): z=adapter.forward(net,x[idx])[1]
                F.cross_entropy(z,y[idx],label_smoothing=cfg["label_smoothing"]).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip_grad_norm"],error_if_nonfinite=True)
                opt.step()
            r.old.old.cross.cosine(opt,ep+1,100)
        torch.cuda.synchronize(dev)
        h,z=r.extract(adapter,net,student,x,cfg["batch_size"])
        hv,zv=r.extract(adapter,net,student,v,cfg["batch_size"])
        with np.load(r.native_path(1,666,student),allow_pickle=False) as cached:
            r.check(np.array_equal(zv.cpu().numpy(),cached["val_z"]) and
                    np.array_equal(hv.cpu().numpy(),cached["val_h"]),"Replay changed")
        layer=getattr(net,r.mi.rel.NativeFeatures.NAMES[student])
        if student=="adfcnn": layer=layer[0]
        r.check(isinstance(layer,(torch.nn.Linear,torch.nn.Conv2d)),"Native classifier is not linear")
        nw=layer.weight.reshape(2,-1)
        normalized=student=="adfcnn"
        with torch.no_grad():
            native_pred=F.linear(hv,nw,layer.bias)
            if normalized: native_pred=F.log_softmax(native_pred,dim=1)
            native_error=float((native_pred-zv).abs().max())
        src=r.source(1,666,"neurogpt")
        t=torch.as_tensor(src["train_main_logits"],device=dev).softmax(1)
        q,_=r.target("E",t,z.softmax(1),y)
        w=torch.zeros((2,h.shape[1]),device=dev,requires_grad=True)
        b=torch.zeros(2,device=dev,requires_grad=True)
        ropt=torch.optim.AdamW([w,b],lr=r.HP["lr"],weight_decay=r.HP["weight_decay"])
        for _ in range(r.HP["steps"]):
            ropt.zero_grad(set_to_none=True)
            F.kl_div(F.log_softmax(z+F.linear(h,w,b),dim=1),q.detach(),reduction="batchmean").backward()
            torch.nn.utils.clip_grad_norm_([w,b],r.HP["clip"],error_if_nonfinite=True);ropt.step()
        with torch.no_grad():
            orig=zv+F.linear(hv,w,b)
            folded=F.linear(hv,nw+w,layer.bias+b)
            if normalized:
                orig=F.log_softmax(orig,dim=1)
                folded=F.log_softmax(folded,dim=1)
            err=float((orig-folded).abs().max())
            same=bool(torch.equal(orig.argmax(1),folded.argmax(1)))
            r.check(torch.allclose(orig,folded,atol=1e-4,rtol=1e-4) and same and
                    native_error<1e-4,"Fold parity failed "+student)
        result[student]=dict(native_linear_max_abs_error=native_error,
                             folded_max_abs_error=err,validation_argmax_equal=same,
                             feature_dimension=h.shape[1],
                             comparison="log probabilities" if normalized else "raw logits")
        print(student,result[student],flush=True)
    p=require_report_output("wcc_residual_001_v1/fold_check.json")
    r.old.write_json(p,dict(subject=1,seed=666,teacher="neurogpt",scope="inner validation pilot",
                             code_sha256=r.fixed.sha(__file__),results=result))
def dispatch():
    r.check(os.getpriority(os.PRIO_PROCESS,0)>=10,"Launch with nice -n 10")
    while True:
        with RESOURCE_LOCK.open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            workers=shared_workers();policy=settings()
            choices=eligible_gpus(snapshot(),workers,policy)
            if len(workers)<policy["shared_workers_limit"] and choices:
                gpu=int(choices[0]["gpu"])
                cmd=["nice","-n","10",sys.executable,"-B","-u","-m",
                     "experiments.bidir.run_wcc_residual_foldcheck_001","--gpu",str(gpu)]
                proc=subprocess.Popen(cmd,cwd=r.fixed.ROOT,env=os.environ.copy())
                time.sleep(2)
                break
        time.sleep(10)
    code=proc.wait()
    r.check(code==0,"Fold check worker failed")
def main():
    p=argparse.ArgumentParser();p.add_argument("--gpu",type=int)
    a=p.parse_args()
    dispatch() if a.gpu is None else worker(a.gpu)
if __name__=="__main__": main()

