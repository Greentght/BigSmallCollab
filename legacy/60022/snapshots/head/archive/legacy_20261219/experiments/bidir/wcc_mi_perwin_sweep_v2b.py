"""Deterministic MI-only PerWin sweep with independently replayed teacher targets."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse,fcntl,math
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class DirectFourWindowLoss(nn.Module):
    """Exact four-to-four WCC loss without identity adaptive pooling."""
    def __init__(self,temperature=4.,target_steps=4,use_entropy_gate=True):
        super().__init__()
        assert target_steps==4
        self.temperature=temperature
        self.use_entropy_gate=use_entropy_gate
    def forward(self,teacher_maps,student_maps,compute_diagnostics=True,sample_weight=None):
        assert teacher_maps.shape==student_maps.shape and student_maps.shape[-1]==4
        t=teacher_maps.detach(); s=student_maps
        temp=self.temperature
        p=F.softmax(t/temp,dim=1)
        p1=F.softmax(t,dim=1)
        entropy=-(p1*p1.clamp_min(1e-12).log()).sum(dim=1)
        gate=(1-entropy/math.log(s.shape[1])).clamp(0,1) if self.use_entropy_gate else torch.ones_like(entropy)
        if sample_weight is not None: gate=gate*sample_weight.detach().to(gate)[:,None]
        bins=F.kl_div(F.log_softmax(s/temp,dim=1),p,reduction="none").sum(dim=1)*(temp**2)
        loss=(gate*bins).sum()/(gate.sum()+1e-8)
        return loss, {}

def self_test():
    from collab.wcc_class_weighted_kd import ClassWeightedWindowClassCAMKDLoss
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(17)
        for temp in (1.,2.,4.):
            for weighted in (False,True):
                t=torch.randn(5,3,4,dtype=torch.float64)
                s=torch.randn(5,3,4,dtype=torch.float64,requires_grad=True)
                weight=torch.rand(5,dtype=torch.float64) if weighted else None
                old=ClassWeightedWindowClassCAMKDLoss(temp,4,True)
                new=DirectFourWindowLoss(temp,4,True)
                a,_=old(t,s,compute_diagnostics=False,sample_weight=weight)
                b,_=new(t,s,compute_diagnostics=False,sample_weight=weight)
                ga=torch.autograd.grad(a,s)[0]; gb=torch.autograd.grad(b,s)[0]
                torch.testing.assert_close(a,b,rtol=1e-12,atol=1e-12)
                torch.testing.assert_close(ga,gb,rtol=1e-12,atol=1e-12)
    print("Four-window KD forward and gradient equivalence passed",flush=True)
from experiments.bidir import wcc_mi_perwin_sweep as v1
from experiments.storage import RESULTS_ROOT,require_external_output
h=v1.h
ROOT=require_external_output(RESULTS_ROOT/"bidir/wcc_mi_perwin_sweep_v2b")
GRID=[("original_objective",lr,kd,4.,0.) for lr in (.25,1.,5.) for kd in (.25,.5)]+v1.GRID
def directory(job):
    d,s,z=job
    return ROOT/"runs"/d/f"s{s}_seed{z}"
def numerical():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1: torch.set_num_interop_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
def context():
    m,x,c,previous,prior=v1.context()
    h.check(h.read(v1.ROOT/"manifest.json")==prior,"V1 identity changed")
    doc=dict(scope="MI-001 deterministic calibration inner only",jobs=[list(j) for j in v1.jobs()],
        grid=[list(r) for r in GRID],alphas=list(v1.ALPHAS),prior_manifest_sha=h.f.sha(v1.ROOT/"manifest.json"),
        prior_identity=h.f.digest(prior),code_sha=h.f.sha(Path(__file__).resolve()),
        numerical=dict(cublas_workspace_config=":4096:8",cudnn_deterministic=True,
                       deterministic_algorithms=True,tf32=False),
        teacher="independent pack4 online, deterministic v2; two independent probe processes required")
    return m,x,c,previous,doc
def prepare():
    ROOT.mkdir(exist_ok=True,parents=True)
    *_,doc=context()
    p=ROOT/"manifest.json"
    if p.exists(): h.check(h.read(p)==doc,"V2 manifest drift")
    else: h.f.write_json(p,doc)
    print("prepared",len(v1.jobs()),len(GRID),h.f.digest(doc),flush=True)
def get_teacher(job,ctx,device):
    m,x,c,_,doc=ctx
    split=h.inputs(job,m,x)
    prev=h.read(v1.old.directory(job)/"evaluation.json")
    h.check(split["train"]==prev["train"] and split["val"]==prev["val"] and
            split["source"]==prev["source"],"Prior split mismatch")
    y=torch.tensor(split["y_cal"],dtype=torch.long,device=device)
    k=len(np.unique(split["y_cal"]))
    gen=torch.Generator().manual_seed(job[2]+m["protocol"]["shuffle_seed_offset"])
    orders=[torch.randperm(len(y),generator=gen).to(device) for _ in range(100)]
    order_sha=h.f.array_sha(torch.stack(orders).cpu().numpy())
    h.check(order_sha==prev["orders_sha"],"Order mismatch")
    entry=deepcopy(c["tasks"][v1.DS]["ifnet"]["dual"])
    entry["module"]["low_shot_lr_ref_trials"]=0
    original_build=h.build
    capture={}
    def tracked(*args,**kwargs):
        result=original_build(*args,**kwargs)
        capture["rng"]=result[2]
        return result
    h.build=tracked
    try:
        targets,scores,tr=h.teacher(job,m,x,split,device,entry,orders,y,k,None)
    finally:
        h.build=original_build
    rng=capture["rng"].save()
    rng_hash=h.f.digest({k:h.f.array_sha(v.cpu().numpy()) if torch.is_tensor(v) else v for k,v in rng.items()})
    with np.load(v1.old.directory(job)/"predictions.npz",allow_pickle=False) as prior:
        old_scores=prior["teacher"]
        delta=float(np.max(np.abs(scores.cpu().numpy()-old_scores)))
        changes=int((scores.cpu().numpy().argmax(1)!=old_scores.argmax(1)).sum())
    audit=dict(trace=tr,final_rng_sha=rng_hash,old_target_sha=prev["teacher"]["target_sha256"],
        target_matches_old=tr["target_sha256"]==prev["teacher"]["target_sha256"],
        old_teacher_max_abs=delta,old_teacher_prediction_differences=changes,
        orders_sha=order_sha,source=split["source"],train_uid_sha=h.f.digest(split["train"]),
        val_uid_sha=h.f.digest(split["val"]))
    return targets,scores,audit,split,orders,y,entry,k
def probe(job,ctx,device,number):
    targets,scores,audit,*_=get_teacher(job,ctx,device)
    record=dict(job=list(job),identity=h.f.digest(ctx[-1]),audit=audit,device=torch.cuda.get_device_name(device))
    h.f.write_json(ROOT/f"probe_{number}.json",record)
    print("probe",number,audit["trace"]["target_sha256"],audit["final_rng_sha"],flush=True)
def run(job,ctx,device):
    m,x,c,_,doc=ctx
    targets,teacher,audit,split,orders,y,entry,k=get_teacher(job,ctx,device)
    start=h.build(job,m,x,split,"ifnet",k,device)
    seed=job[2]+m["protocol"]["model_seed_offsets"]["ifnet"]+entry["module"]["head_seed_offset"]
    arrays=dict(y=split["y_test"],uids=np.asarray(split["val"]),teacher=teacher.cpu().numpy())
    traces={}
    v1.ClassWeightedWindowClassCAMKDLoss=DirectFourWindowLoss
    for row in GRID:
        main,aux,tr=v1.fit(start,entry,device,seed,orders,y,None,targets,row)
        key=v1.tag(row)
        arrays[key+"_main"]=main; arrays[key+"_aux"]=aux; traces[key]=tr
    h.check(len({v["head_init"] for v in traces.values()})==1,"Head initialization drift")
    h.check(len({v["stream_end"] for v in traces.values()})==1,"Student stream drift")
    h.check(all(np.isfinite(v).all() for key,v in arrays.items() if key!="uids"),"Nonfinite logits")
    rec=dict(job=list(job),identity=h.f.digest(doc),source=split["source"],train=split["train"],val=split["val"],
        teacher=audit,student_initial=start[-1],candidates=traces,device=torch.cuda.get_device_name(device))
    out=directory(job); out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"predictions.npz",**arrays)
    h.f.write_json(out/"evaluation.json",rec)
    h.f.write_json(out/"completion.json",{k:h.f.sha(out/k) for k in ("evaluation.json","predictions.npz")})
def valid(job,identity):
    out=directory(job)
    if not (out/"completion.json").exists(): return False
    h.check(h.read(out/"completion.json")=={k:h.f.sha(out/k) for k in ("evaluation.json","predictions.npz")},
            "Completion drift")
    rec=h.read(out/"evaluation.json")
    h.check(rec["job"]==list(job) and rec["identity"]==identity,"V2 identity drift")
    return True
def worker(gpu,index,probe_id):
    numerical()
    v1.old.configure_teacher()
    device=h.wcc._setup_device(gpu)
    torch.empty(1,device=device)
    ctx=context()
    h.check(h.read(ROOT/"manifest.json")==ctx[-1],"V2 context changed")
    if probe_id: probe(v1.jobs()[index],ctx,device,probe_id); return
    job=v1.jobs()[index]
    out=directory(job); out.mkdir(parents=True,exist_ok=True)
    with (out/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not valid(job,h.f.digest(ctx[-1])): run(job,ctx,device)
    print("done",job,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--prepare",action="store_true"); p.add_argument("--folder")
    p.add_argument("--gpu",type=int); p.add_argument("--worker",type=int); p.add_argument("--probe",type=int,default=0)
    args=p.parse_args()
    if args.self_test: self_test()
    elif args.prepare: prepare()
    else:
        h.check(args.folder==str(ROOT) and args.worker is not None,"Invalid reservation")
        worker(args.gpu,args.worker,args.probe)

