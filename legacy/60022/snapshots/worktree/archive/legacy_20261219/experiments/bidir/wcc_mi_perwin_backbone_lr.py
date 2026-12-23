"""MI-001 WCC backbone learning-rate sweep with a fixed independent-head rate."""
from experiments.bidir import wcc_mi_perwin_sweep_v2b as base
import argparse,fcntl
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from experiments.storage import RESULTS_ROOT,require_external_output
h=base.h
ROOT=require_external_output(RESULTS_ROOT/"bidir/wcc_mi_perwin_backbone_lr_v1")
LRS=(.00025,.0005,.0015,.002,.004)
HEAD_LR=.001
def directory(job):
    d,s,z=job
    return ROOT/"runs"/d/f"s{s}_seed{z}"
def tag(lr): return f"backbone{lr:g}".replace(".","p")
def context():
    ctx=base.context()
    h.check(h.read(base.ROOT/"manifest.json")==ctx[-1],"V2b manifest drift")
    doc=dict(scope="MI-001 backbone learning rate only, calibration inner",
        jobs=[list(j) for j in base.v1.jobs()],backbone_lrs=list(LRS),head_lr=HEAD_LR,
        reused_backbone_lr=.001,kd=.25,temperature=4.,aux_ce=0.,
        alphas=list(base.v1.ALPHAS),primary_alpha=.9,secondary_alpha=1.,
        source_manifest_sha=h.f.sha(base.ROOT/"manifest.json"),
        source_identity=h.f.digest(ctx[-1]),code_sha=h.f.sha(Path(__file__).resolve()))
    return ctx,doc
def prepare():
    ROOT.mkdir(parents=True,exist_ok=True)
    _,doc=context()
    p=ROOT/"manifest.json"
    if p.exists(): h.check(h.read(p)==doc,"Manifest drift")
    else: h.f.write_json(p,doc)
    print("prepared",h.f.digest(doc),flush=True)
def valid(job,identity):
    p=directory(job)
    if not (p/"completion.json").exists(): return False
    h.check(h.read(p/"completion.json")=={k:h.f.sha(p/k) for k in ("evaluation.json","predictions.npz")},
            "Completion drift")
    e=h.read(p/"evaluation.json")
    h.check(e["job"]==list(job) and e["identity"]==identity,"Identity drift")
    return True
def run(job,ctx,doc,device):
    base_ctx,base_doc=ctx,doc
    h.check(base.valid(job,h.f.digest(base_ctx[-1])),"Missing V2b source")
    old=h.read(base.directory(job)/"evaluation.json")
    targets,teacher,audit,split,orders,y,entry,k=base.get_teacher(job,base_ctx,device)
    prev=old["teacher"]
    for key in ("target_sha256","initial_model_sha256","probe_initial_sha"):
        h.check(audit["trace"][key]==prev["trace"][key],"V2b teacher "+key+" mismatch")
    for key in ("final_rng_sha","orders_sha","source","train_uid_sha","val_uid_sha"):
        h.check(audit[key]==prev[key],"V2b teacher "+key+" mismatch")
    m,x,c,_,_=base_ctx
    start=h.build(job,m,x,split,"ifnet",k,device)
    h.check(start[-1]==old["student_initial"],"V2b student initialization mismatch")
    seed=job[2]+m["protocol"]["model_seed_offsets"]["ifnet"]+entry["module"]["head_seed_offset"]
    base.v1.ClassWeightedWindowClassCAMKDLoss=base.DirectFourWindowLoss
    arrays=dict(y=split["y_test"],uids=np.asarray(split["val"]))
    traces={}
    for lr in LRS:
        local=deepcopy(entry)
        local["student"]["lr"]=lr
        row=("backbone_lr",HEAD_LR/lr,.25,4.,0.)
        main,aux,tr=base.v1.fit(start,local,device,seed,orders,y,None,targets,row)
        h.check(abs(tr["head_lr"]-HEAD_LR)<1e-15,"Head LR changed")
        h.check(tr["head_init"]==old["candidates"][base.v1.tag(("original_objective",1.,.25,4.,0.))]["head_init"],
                "Head initialization mismatch")
        h.check(tr["stream_end"]==old["candidates"][base.v1.tag(("original_objective",1.,.25,4.,0.))]["stream_end"],
                "Student RNG mismatch")
        key=tag(lr); arrays[key+"_main"]=main; arrays[key+"_aux"]=aux; traces[key]=tr
    h.check(all(np.isfinite(v).all() for k,v in arrays.items() if k!="uids"),"Nonfinite logits")
    rec=dict(job=list(job),identity=h.f.digest(doc),teacher=audit,student_initial=start[-1],
             source=split["source"],train=split["train"],val=split["val"],candidates=traces,
             v2b_completion_sha=h.f.sha(base.directory(job)/"completion.json"),device=torch.cuda.get_device_name(device))
    out=directory(job)
    np.savez_compressed(out/"predictions.npz",**arrays)
    h.f.write_json(out/"evaluation.json",rec)
    h.f.write_json(out/"completion.json",{k:h.f.sha(out/k) for k in ("evaluation.json","predictions.npz")})
def worker(gpu,index):
    base.numerical(); base.v1.old.configure_teacher()
    device=h.wcc._setup_device(gpu); torch.empty(1,device=device)
    ctx,doc=context()
    h.check(h.read(ROOT/"manifest.json")==doc,"Manifest changed")
    job=base.v1.jobs()[index]; out=directory(job); out.mkdir(parents=True,exist_ok=True)
    with (out/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not valid(job,h.f.digest(doc)): run(job,ctx,doc,device)
    print("done",job,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--prepare",action="store_true"); p.add_argument("--folder")
    p.add_argument("--gpu",type=int); p.add_argument("--worker",type=int)
    args=p.parse_args()
    if args.prepare: prepare()
    else:
        h.check(args.folder==str(ROOT) and args.worker is not None,"Invalid reservation")
        worker(args.gpu,args.worker)

