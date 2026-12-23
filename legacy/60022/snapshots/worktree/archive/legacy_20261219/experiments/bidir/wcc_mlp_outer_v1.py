"""Frozen v4 NeuroGPT→EEGNet C with paired-GELU aggregation."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[key]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from experiments.bidir import wcc_linear_grid_v4 as grid
from experiments.bidir import wcc_linear_aggregate as linear
from experiments.bidir import wcc_linear_alignment_outer as old
from experiments.bidir import wcc_head_controls as b
from experiments.storage import RESULTS_ROOT, require_external_output

ROOT=require_external_output(RESULTS_ROOT/"bidir"/"wcc_linear_mlp_outer_v1")
check=grid.check
f=grid.f
read=grid.read

class MLPAggregate(nn.Module):
    def __init__(self,k):
        super().__init__()
        # Isolate both default initialization and the unused hidden features.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7319+k)
            self.hidden=nn.Linear(4*k,4*k)
            self.output=nn.Linear(4*k,k)
        with torch.no_grad():
            w=torch.eye(k).repeat(1,4)/4
            self.hidden.weight[:k].copy_(w)
            self.hidden.weight[k:2*k].copy_(-w)
            self.hidden.bias[:2*k].zero_()
            self.output.weight.zero_()
            self.output.weight[:,:k].copy_(torch.eye(k))
            self.output.weight[:,k:2*k].copy_(-torch.eye(k))
            self.output.bias.zero_()

    # The v4 teacher trace records these two fields. They describe the output
    # layer only; aggregate_sha records the complete MLP state.
    @property
    def weight(self): return self.output.weight
    @property
    def bias(self): return self.output.bias

    def forward(self,maps):
        check(maps.ndim==3 and maps.shape[-1]==4,"expected [B,K,4]")
        maps=maps-maps.mean(1,keepdim=True)
        return self.output(torch.nn.functional.gelu(self.hidden(maps.transpose(1,2).reshape(len(maps),-1))))

def jobs():
    return [(d,s,z) for d in old.DATASETS for s in range(1,old.COUNTS[d]+1) for z in old.SEEDS]

def folder(job):
    d,s,z=job
    return ROOT/"runs"/d/f"s{s}_seed{z}"

def context():
    m,x,doc=grid.context()
    check(grid.read(grid.ROOT/"manifest.json")==doc,"v4 manifest drift")
    return m,x,doc

def prepare():
    m,x,doc=context()
    manifest=dict(name="wcc_linear_mlp_outer_v1",baseline=str(grid.ROOT),baseline_identity=f.digest(doc),
        jobs=[list(j) for j in jobs()],teacher="neurogpt",student="eegnet",epochs=100,
        alpha=doc["alpha"],architecture="Linear(4K,4K) GELU Linear(4K,K); class-centered windows",
        initialization="paired +/- original mean weights; remaining hidden features seeded independently; output +/- identity",
        code={str(__file__):f.sha(__file__)},protocol="v4 unchanged except teacher/student aggregate architecture",
        trace_note="aggregate_weight/bias describe output layer; aggregate_sha covers all layers")
    ROOT.mkdir(parents=True,exist_ok=True)
    path=ROOT/"manifest.json"
    if path.exists(): check(grid.read(path)==manifest,"MLP manifest drift")
    else: f.write_json(path,manifest)
    return manifest

def valid(job,identity):
    p=folder(job)
    if not (p/"completion.json").exists(): return False
    check(grid.read(p/"completion.json")=={k:f.sha(p/k) for k in ("evaluation.json","predictions.npz")},"corrupt completion")
    rec=grid.read(p/"evaluation.json")
    check(rec["identity"]==identity and rec["job"]==list(job),"identity drift")
    return True

def run(job,ctx,device,identity):
    d,s,z=job
    m,x,doc=ctx
    b.TEACHER="neurogpt"
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    split=old.outer_split(job,m,x)
    y=torch.tensor(split["y_cal"],dtype=torch.long,device=device)
    k=len(np.unique(split["y_cal"]))
    w=b.erp.class_weights(split["y_cal"],k,d=="BNCI2014008")
    weight=None if w is None else torch.tensor(w,device=device,dtype=torch.float)
    protocol=m["protocol"] if d in b.mi.DATASETS else x["parameters"]
    g=torch.Generator().manual_seed(z+protocol["shuffle_seed_offset"])
    orders=[torch.randperm(len(y),generator=g).to(device) for _ in range(100)]
    entry=deepcopy(doc["entries"][d]["neurogpt"])
    refjob=("neurogpt",d,s,z)
    check(grid.valid(refjob,f.digest(doc)),"missing baseline")
    ref=grid.read(grid.folder(refjob)/"evaluation.json")
    check(ref["train"]==split["train"] and ref["val"]==split["val"],"split mismatch")
    orders_sha=f.array_sha(torch.stack(orders).cpu().numpy())
    check(ref["orders_sha"]==orders_sha,"order mismatch")
    weights=None if w is None else w.tolist()
    check(ref["class_weights"]==weights,"weight mismatch")
    with np.load(grid.folder(refjob)/"predictions.npz",allow_pickle=False) as a:
        check(a["uids"].astype(str).tolist()==split["val"] and np.array_equal(a["y"],split["y_test"]),"label mismatch")
        baseline_main=a["eegnet_main"].copy(); baseline_aux=a["eegnet_aux"].copy()
    original=linear.Aggregate
    try:
        linear.Aggregate=MLPAggregate
        targets,pred,agg,ttrace=linear.teacher(job,m,x,split,device,entry,orders,y,k,weight)
        # The teacher probe is trained with the new aggregator, so its final
        # targets may change. Record both hashes rather than require equality.
        check(ttrace["initial_model_sha256"]==ref["teacher"]["initial_model_sha256"],"teacher initialization drift")
        cfg=deepcopy(entry)
        cfg["student"]=entry["students"]["eegnet"]
        cfg["module"]=entry["student_modules"]["eegnet"]
        start=b.build(job,m,x,split,"eegnet",k,device)
        check(start[-1]==ref["students"]["eegnet"]["initial"],"student initialization drift")
        seed=z+protocol["model_seed_offsets"]["eegnet"]+cfg["module"]["head_seed_offset"]
        scores,strace=grid.post("eegnet",cfg,start,device,seed,orders,y,weight,targets,agg)
    finally:
        linear.Aggregate=original
    main=scores["main"].numpy(); aux=scores["aux"].numpy()
    check(np.isfinite(main).all() and np.isfinite(aux).all(),"nonfinite logits")
    alpha=doc["alpha"][d]
    out=folder(job); out.mkdir(parents=True,exist_ok=True)
    temp=out/"predictions.tmp.npz"
    np.savez_compressed(temp,main=main,aux=aux,primary=(1-alpha)*main+alpha*aux,
        baseline_main=baseline_main,baseline_aux=baseline_aux,y=np.asarray(split["y_test"],dtype=np.int64),
        uids=np.asarray(split["val"],dtype=str))
    temp.replace(out/"predictions.npz")
    rec=dict(job=list(job),identity=identity,baseline=str(grid.folder(refjob)),alpha=alpha,train=split["train"],
        val=split["val"],source=split["source"],orders_sha=orders_sha,class_weights=weights,
        teacher=ttrace,baseline_teacher_targets_sha=ref["teacher"]["targets_sha"],
        student_initial=start[-1],student_trace=strace)
    f.write_json(out/"evaluation.json",rec)
    f.write_json(out/"completion.json",{k:f.sha(out/k) for k in ("evaluation.json","predictions.npz")})

def worker(gpu,indices):
    manifest=prepare(); identity=f.digest(manifest); ctx=context()
    device=b.wcc._setup_device(gpu); torch.empty(1,device=device)
    import fcntl
    for i in indices:
        job=jobs()[i]; p=folder(job); p.mkdir(parents=True,exist_ok=True)
        with (p/"run.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not valid(job,identity):
                print("start",job,flush=True); run(job,ctx,device,identity)
                check(valid(job,identity),"missing completion"); print("done",job,flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--gpu",type=int,required=True)
    ap.add_argument("--worker",type=int,nargs="+",required=True); a=ap.parse_args()
    worker(a.gpu,a.worker)
