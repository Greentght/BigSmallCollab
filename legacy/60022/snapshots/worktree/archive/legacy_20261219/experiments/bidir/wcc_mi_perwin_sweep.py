"""MI-001 independent four-window W tuning and separately labeled auxiliary CE."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
            "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[key]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
from experiments.bidir import wcc_perwin_tune as old
from experiments.bidir import wcc_head_controls as h
import argparse,fcntl,time
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from collab.wcc_per_window_head import PerWindowStudentHead,fold_per_window_student
from collab.wcc_class_weighted_kd import ClassWeightedWindowClassCAMKDLoss
from collab.all45_nocam_vs_kd import take
from collab.direct_fc_kd import effective_kd_weight
from experiments.storage import RESULTS_ROOT,require_external_output
ROOT=require_external_output(RESULTS_ROOT/"bidir/wcc_mi_perwin_sweep_v1")
DS="BNCI2014001"
# family, LR relative to original, KD, temperature, auxiliary CE
GRID=[("original_objective",1.,k,4.,0.) for k in (.05,.1,.15,.35,1.)]
GRID += [("original_objective",lr,.25,4.,0.) for lr in (.5,2.)]
GRID += [("original_objective",1.,.25,temp,0.) for temp in (1.,2.)]
GRID += [("aux_ce_extension",1.,kd,4.,ce) for ce in (.25,1.,2.) for kd in (.25,.5)]
ALPHAS=(.1,.2,.25,.3,.4,.5,.6,.7,.75,.8,.9,1.)
def tag(row):
    family,lr,kd,temp,ce=row
    return f"{family}_lr{lr:g}_kd{kd:g}_t{temp:g}_ce{ce:g}".replace(".","p")
def jobs():
    return [(DS,s,z) for s in range(1,10) for z in (666,667,668)]
def directory(job):
    d,s,z=job
    return ROOT/"runs"/d/f"s{s}_seed{z}"
def context():
    m,x,c,doc=old.context()
    h.check(h.read(old.ROOT/"manifest.json")==doc,"Prior manifest drift")
    manifest=dict(scope="MI-001 calibration inner only",jobs=[list(j) for j in jobs()],
        grid=[list(r) for r in GRID],alphas=list(ALPHAS),
        prior_manifest_sha=h.f.sha(old.ROOT/"manifest.json"),prior_identity=h.f.digest(doc),
        code_sha=h.f.sha(Path(__file__).resolve()),base_head_mult=1.,
        teacher="independent pack4 online, identical to prior",epochs=100)
    return m,x,c,doc,manifest
def prepare():
    ROOT.mkdir(parents=True,exist_ok=True)
    *_,doc=context()
    p=ROOT/"manifest.json"
    if p.exists(): h.check(h.read(p)==doc,"Manifest changed")
    else: h.f.write_json(p,doc)
    print("prepared",len(jobs()),len(GRID),h.f.digest(doc),flush=True)
def fit(start,entry,device,seed,orders,y,weight,targets,row):
    family,lr_factor,kd_weight,temp,aux_ce=row
    cfg,mod=entry["student"],entry["module"]
    original,forward,original_rng,train,val,_=start
    net,rng=deepcopy(original),deepcopy(original_rng)
    opt=h.optimizer(net,cfg)
    head=PerWindowStudentHead(net,"ifnet",targets.shape[2],seed,train.shape[-1],
                              mode="pack",target_steps=4).to(device)
    lr=cfg["lr"]*lr_factor
    opt.add_param_group(dict(params=head.parameters(),lr=lr,base_lr=lr))
    clip=[v for group in opt.param_groups for v in group["params"]]
    criterion=ClassWeightedWindowClassCAMKDLoss(temp,4,mod["use_entropy_gate"])
    trace=dict(head_lr=lr,head_init=h.f.state_hash(head),updates=0)
    then=time.monotonic()
    for ep,order in enumerate(orders):
        net.train()
        lam=effective_kd_weight(ep+1,kd_weight,mod["warmup_epochs"],mod["ramp_epochs"])
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)): native=forward(net,train[idx])
            aux,maps=take(head,len(idx))
            loss=F.cross_entropy(native,y[idx],weight=weight,label_smoothing=cfg["label_smoothing"])
            if aux_ce:
                loss=loss+aux_ce*F.cross_entropy(aux,y[idx],weight=weight)
            if lam:
                kd,_=criterion(targets[ep,idx],maps,compute_diagnostics=False,
                                sample_weight=None if weight is None else weight[y[idx]])
                loss=loss+lam*kd
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clip,cfg["clip_grad_norm"],error_if_nonfinite=True)
            opt.step()
            trace["updates"]+=1
        h.cross.cosine(opt,ep+1,100)
    torch.cuda.synchronize(device)
    trace["train_seconds"]=time.monotonic()-then
    trace["stream_end"]=h.f.digest({k:h.f.array_sha(v.cpu().numpy()) if torch.is_tensor(v) else v
                                    for k,v in rng.save().items()})
    net.eval(); head.eval()
    merged=fold_per_window_student(net,head,"ifnet",.5)
    main,aux=[],[]
    err=0.
    with torch.no_grad():
        for chunk in val.split(cfg["batch_size"]):
            z=forward(net,chunk); a,_=take(head,len(chunk))
            folded=merged(chunk)
            err=max(err,float((folded-(z+a)*.5).abs().max()))
            h.check(err<1e-4 and torch.equal(folded.argmax(1),((z+a)*.5).argmax(1)),"Fold parity")
            main.append(z.cpu()); aux.append(a.cpu())
    trace["max_abs_fold_error"]=err
    head.close()
    return torch.cat(main).numpy(),torch.cat(aux).numpy(),trace
def run(job,ctx,device):
    m,x,c,old_doc,doc=ctx
    h.check(job[0]==DS,"MI only")
    h.check(old.valid(job,h.f.digest(old_doc)),"Prior result missing")
    prev=h.read(old.directory(job)/"evaluation.json")
    split=h.inputs(job,m,x)
    h.check(split["train"]==prev["train"] and split["val"]==prev["val"]
            and split["source"]==prev["source"],"Prior split mismatch")
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    y=torch.tensor(split["y_cal"],dtype=torch.long,device=device)
    k=len(np.unique(split["y_cal"]))
    protocol=m["protocol"]
    g=torch.Generator().manual_seed(job[2]+protocol["shuffle_seed_offset"])
    orders=[torch.randperm(len(y),generator=g).to(device) for _ in range(100)]
    h.check(h.f.array_sha(torch.stack(orders).cpu().numpy())==prev["orders_sha"],"Order drift")
    entry=deepcopy(c["tasks"][DS]["ifnet"]["dual"])
    entry["module"]["low_shot_lr_ref_trials"]=0
    targets,teacher,tr=h.teacher(job,m,x,split,device,entry,orders,y,k,None)
    h.check(tr["target_sha256"]==prev["teacher"]["target_sha256"],"Teacher target replay mismatch")
    start=h.build(job,m,x,split,"ifnet",k,device)
    h.check(start[-1]==prev["student"]["initial"],"Student initial trace mismatch")
    seed=job[2]+protocol["model_seed_offsets"]["ifnet"]+entry["module"]["head_seed_offset"]
    arrays=dict(y=split["y_test"],uids=np.asarray(split["val"]),teacher=teacher.cpu().numpy())
    traces={}
    for row in GRID:
        main,aux,trace=fit(start,entry,device,seed,orders,y,None,targets,row)
        name=tag(row)
        arrays[name+"_main"]=main; arrays[name+"_aux"]=aux; traces[name]=trace
    h.check(len({v["head_init"] for v in traces.values()})==1,"Head init drift")
    h.check(len({v["stream_end"] for v in traces.values()}|{prev["student"]["native"]["stream_end"]})==1,
            "Random stream mismatch")
    h.check(all(np.isfinite(v).all() for k,v in arrays.items() if k!="uids"),"Nonfinite logits")
    result=dict(job=list(job),identity=h.f.digest(doc),source=split["source"],train=split["train"],val=split["val"],
                orders_sha=prev["orders_sha"],teacher=tr,student_initial=start[-1],
                candidates=traces,prior_completion_sha=h.f.sha(old.directory(job)/"completion.json"),
                device=torch.cuda.get_device_name(device))
    out=directory(job)
    np.savez_compressed(out/"predictions.npz",**arrays)
    h.f.write_json(out/"evaluation.json",result)
    h.f.write_json(out/"completion.json",{k:h.f.sha(out/k) for k in ("evaluation.json","predictions.npz")})
def valid(job,identity):
    out=directory(job)
    if not (out/"completion.json").exists(): return False
    h.check(h.read(out/"completion.json")=={k:h.f.sha(out/k) for k in ("evaluation.json","predictions.npz")},
            "Completion mismatch")
    r=h.read(out/"evaluation.json")
    h.check(r["job"]==list(job) and r["identity"]==identity,"Identity mismatch")
    return True
def worker(gpu,indices):
    old.configure_teacher()
    device=h.wcc._setup_device(gpu)
    torch.empty(1,device=device)
    ctx=context()
    h.check(h.read(ROOT/"manifest.json")==ctx[-1],"Frozen code changed")
    identity=h.f.digest(ctx[-1])
    for i in indices:
        job=jobs()[i]; out=directory(job); out.mkdir(parents=True,exist_ok=True)
        with (out/"run.lock").open("a") as lock:
            try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError: continue
            if not valid(job,identity):
                print("start",job,flush=True); run(job,ctx,device)
                h.check(valid(job,identity),"Missing completion")
                print("done",job,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--folder"); p.add_argument("--gpu",type=int)
    p.add_argument("--worker",type=int,nargs="+")
    a=p.parse_args()
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1: torch.set_num_interop_threads(1)
    if a.prepare: prepare()
    else:
        h.check(a.folder==str(ROOT) and a.worker is not None,"Invalid worker reservation")
        worker(a.gpu,a.worker)

