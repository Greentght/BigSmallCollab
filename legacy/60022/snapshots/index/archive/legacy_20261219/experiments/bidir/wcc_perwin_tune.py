"""Calibration-only tuning of independent four-window WCC."""
from experiments.bidir import wcc_head_controls as h
import argparse
from copy import deepcopy
import fcntl
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from collab.wcc_per_window_head import (
    PerWindowPack4TeacherProbe, PerWindowStudentHead, fold_per_window_student,
)
from collab.wcc_class_weighted_kd import ClassWeightedWindowClassCAMKDLoss
from collab.all45_nocam_vs_kd import take
from collab.direct_fc_kd import effective_kd_weight
from experiments.storage import RESULTS_ROOT, require_external_output

ROOT = require_external_output(RESULTS_ROOT / "bidir/wcc_perwin_tune_inner_v1")
BASE = {"BNCI2014001": 1., "BNCI2014008": 1., "BNCI2014009": 5.}
FACTORS = (0.25, 1., 5.)
KDS = (0.25, 0.5)
GRID = [(a,b) for a in FACTORS for b in KDS]
def key(a,b):
    return f"f{a:g}_kd{b:g}".replace(".", "p")
def jobs():
    return [(d,s,z) for d in BASE for s in range(1,h.COUNTS[d]+1) for z in h.SEEDS]
def directory(job):
    d,s,z = job
    return ROOT / "runs" / d / f"s{s}_seed{z}"

def context():
    m=h.read(h.mi.ROOT/"frozen.json")
    x=h.read(h.erp.ROOT/"frozen.json")
    c=h.f.parameter_yaml(h.CONFIG)
    h.check(m["parameters"]==h.f.parameter_yaml(h.mi.PARAMETERS) and m["protocol"]==h.f.load_protocol(),"MI protocol changed")
    h.mi.validate_parameter_rules(m["parameters"])
    h.check(x["parameters"]==h.erp.settings(),"ERP protocol changed")
    h.check(c==h.recipes(m,x["parameters"]),"Head control recipe changed")
    for name in (h.TEACHER,"cbramod"):
        weights=m["weights"][name]
        h.check(h.mi.content_sha(weights["path"])==weights["sha256"]==x["weights"][name]["sha256"],"Weight drift")
    files=set(m["code_sha256"])|set(x["code"])
    active={k:h.f.sha(h.f.ROOT/k) for k in sorted(files) if (h.f.ROOT/k).is_file()}
    missing=sorted(k for k in files if not (h.f.ROOT/k).is_file())
    old=dict(active_code=active, archived_historical_paths=missing,
        source_frozen_sha256=[h.f.sha(q.ROOT/"frozen.json") for q in (h.mi,h.erp)],
        config_sha256=h.f.sha(h.CONFIG),
        head_controls_sha256=h.f.sha(Path(h.__file__).resolve()),
        perwindow_sha256=h.f.sha(h.f.ROOT/"collab/wcc_per_window_head.py"),
        weighted_kd_sha256=h.f.sha(h.f.ROOT/"collab/wcc_class_weighted_kd.py"),
        torch=str(torch.__version__),numpy=str(np.__version__))
    doc = dict(base=BASE, grid=[list(t) for t in GRID], alpha=[0,.25,.5,.75,1],
        jobs=[list(t) for t in jobs()], source_manifest=old,
        code_sha=h.f.sha(Path(__file__).resolve()), scope="calibration_inner_only",
        teacher_head="independent_pack4", student_head="independent_pack4",
        head_lr="student_lr * task_base * factor", probe_lr=0.0003,
        class_weighted_kd=["BNCI2014008","BNCI2014009"])
    return m,x,c,doc

def initialize():
    ROOT.mkdir(parents=True,exist_ok=True)
    *_,doc = context()
    p = ROOT / "manifest.json"
    if p.exists():
        h.check(h.read(p)==doc, "Manifest changed")
    else:
        h.f.write_json(p,doc)
    print("prepared",len(jobs()),h.f.digest(doc),flush=True)

def configure_teacher():
    h.UnifiedPack4TeacherProbe = PerWindowPack4TeacherProbe
    h.cross.UnifiedPack4TeacherProbe = PerWindowPack4TeacherProbe

def train_student(start, entry, device, seed, orders, y, weight, targets, factor, kd_weight, base):
    cfg, mod = entry["student"], entry["module"]
    original, forward, original_rng, train, val, _ = start
    net, rng = deepcopy(original), deepcopy(original_rng)
    opt = h.optimizer(net,cfg)
    head = PerWindowStudentHead(net,"ifnet",targets.shape[2],seed,train.shape[-1],
        mode="pack",target_steps=4).to(device)
    lr = cfg["lr"] * base * factor
    opt.add_param_group(dict(params=head.parameters(),lr=lr,base_lr=lr))
    trace = dict(head_lr=lr,head_init=h.f.state_hash(head),updates=0)
    criterion = ClassWeightedWindowClassCAMKDLoss(mod["temperature"],4,mod["use_entropy_gate"])
    clip = [v for group in opt.param_groups for v in group["params"]]
    then = time.monotonic()
    for ep, order in enumerate(orders):
        net.train()
        w = effective_kd_weight(ep+1,kd_weight,mod["warmup_epochs"],mod["ramp_epochs"])
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)):
                native = forward(net,train[idx])
            _, maps = take(head,len(idx))
            ce = F.cross_entropy(native,y[idx],weight=weight,label_smoothing=cfg["label_smoothing"])
            if w:
                kd,_ = criterion(targets[ep,idx],maps,compute_diagnostics=False,
                    sample_weight=None if weight is None else weight[y[idx]])
                ce = ce + w*kd
            ce.backward()
            torch.nn.utils.clip_grad_norm_(clip,cfg["clip_grad_norm"],error_if_nonfinite=True)
            opt.step()
            trace["updates"] += 1
        h.cross.cosine(opt,ep+1,100)
    torch.cuda.synchronize(device)
    trace["train_seconds"] = time.monotonic()-then
    trace["stream_end"] = h.f.digest({k:h.f.array_sha(v.cpu().numpy()) if torch.is_tensor(v) else v
                                      for k,v in rng.save().items()})
    net.eval()
    head.eval()
    merged = fold_per_window_student(net,head,"ifnet",.5)
    main,aux = [],[]
    maxerr = 0.
    with torch.no_grad():
        for chunk in val.split(cfg["batch_size"]):
            z = forward(net,chunk)
            a,_ = take(head,len(chunk))
            folded = merged(chunk)
            err = float((folded-(z+a)*.5).abs().max())
            maxerr=max(maxerr,err)
            h.check(err<1e-4 and torch.equal(folded.argmax(1),((z+a)*.5).argmax(1)),"fold parity")
            main.append(z.cpu()); aux.append(a.cpu())
    trace["max_abs_fold_error"] = maxerr
    head.close()
    return torch.cat(main).numpy(),torch.cat(aux).numpy(),trace

def run(job,ctx,device):
    m,x,c,doc=ctx
    d,s,z=job
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    split=h.inputs(job,m,x)
    k=len(np.unique(split["y_cal"]))
    y=torch.tensor(split["y_cal"],dtype=torch.long,device=device)
    w=h.erp.class_weights(split["y_cal"],k,d in ("BNCI2014008","BNCI2014009"))
    weight=None if w is None else torch.tensor(w,device=device,dtype=torch.float)
    protocol=m["protocol"] if d in h.mi.DATASETS else x["parameters"]
    g=torch.Generator().manual_seed(z+protocol["shuffle_seed_offset"])
    orders=[torch.randperm(len(y),generator=g).to(device) for _ in range(100)]
    entry=deepcopy(c["tasks"][d]["ifnet"]["dual"])
    entry["module"]["low_shot_lr_ref_trials"]=0
    targets,teacher,tr=h.teacher(job,m,x,split,device,entry,orders,y,k,weight)
    start=h.build(job,m,x,split,"ifnet",k,device)
    native_entry=deepcopy(entry)
    native_entry.update(ce="native",kd=False,temporal_rate="base")
    native,nt=h.student("ifnet",native_entry,start,device,0,orders,y,weight,targets)
    arrays=dict(y=split["y_test"],uids=np.array(split["val"]),teacher=teacher.cpu().numpy(),
                native=native["output"].cpu().numpy())
    head_seed=z+protocol["model_seed_offsets"]["ifnet"]+entry["module"]["head_seed_offset"]
    traces={}
    for factor,kd in GRID:
        main,aux,trace=train_student(start,entry,device,head_seed,orders,y,weight,targets,factor,kd,BASE[d])
        arrays[key(factor,kd)+"_main"]=main
        arrays[key(factor,kd)+"_aux"]=aux
        traces[key(factor,kd)]=trace
    h.check(len({t["stream_end"] for t in traces.values()}|{nt["stream_end"]})==1,"RNG mismatch")
    h.check(len({t["head_init"] for t in traces.values()})==1,"head init mismatch")
    h.check(all(np.isfinite(v).all() for k,v in arrays.items() if k!="uids"),"nonfinite")
    result=dict(job=list(job),manifest=h.f.digest(doc),source=split["source"],train=split["train"],
        val=split["val"],class_weights=None if w is None else w.tolist(),
        orders_sha=h.f.array_sha(torch.stack(orders).cpu().numpy()),teacher=tr,
        student=dict(initial=start[-1],native=nt,candidates=traces),entry=entry,
        base_head_mult=BASE[d],device=torch.cuda.get_device_name(device),cpu_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),loader_workers=0)
    out=directory(job)
    np.savez_compressed(out/"predictions.npz",**arrays)
    h.f.write_json(out/"evaluation.json",result)
    h.f.write_json(out/"completion.json",{k:h.f.sha(out/k) for k in ("evaluation.json","predictions.npz")})

def valid(job,identity):
    out=directory(job)
    if not (out/"completion.json").exists():
        return False
    h.check(h.read(out/"completion.json")=={k:h.f.sha(out/k) for k in ("evaluation.json","predictions.npz")},"bad completion")
    r=h.read(out/"evaluation.json")
    h.check(r["job"]==list(job) and r["manifest"]==identity,"bad identity")
    return True

def worker(gpu):
    device=h.wcc._setup_device(gpu)
    torch.empty(1,device=device)
    configure_teacher()
    ctx=context()
    h.check(ctx[-1]==h.read(ROOT/"manifest.json"),"Worker files changed")
    identity=h.f.digest(ctx[-1])
    for job in jobs():
        out=directory(job)
        out.mkdir(exist_ok=True,parents=True)
        with (out/"run.lock").open("a") as lock:
            try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError: continue
            if not valid(job,identity):
                print("start",job,flush=True)
                run(job,ctx,device)
                h.check(valid(job,identity),"missing completion")
                print("done",job,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--gpu",type=int)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1: torch.set_num_interop_threads(1)
    if args.prepare: initialize()
    else: worker(args.gpu)

