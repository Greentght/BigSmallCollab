"""Source-only LOSO WCC-P, matched independent CE, and teacher trajectories."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse, hashlib, math, random
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from experiments.bidir import fixed_fewshot as f,wcc_final_protocol as p
from experiments.bidir.run_wcc_final import _setup_device,receiver,fold,apply_cosine_lr
from experiments.bidir.run_wcc_csp_strength_resume_v2 import checked_loss as guarded_weighted_loss,stats as guard_stats
from collab.unified_pack4_probe import UnifiedPack4TeacherProbe
from collab.window_class_cam_kd import WindowClassCAMKDLoss
from collab.all45_nocam_vs_kd import take,ensemble_scores
from collab.direct_fc_kd import effective_kd_weight,student_objective
from experiments.bidir.loso_p001_inputs import load_fold,prepare_model,crossfit_csp
OUT=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_loso_p001_v1")
CACHE=Path("/data1/llx/BigSmallcollab/cache/wcc_loso_p001_v1/targets")
T=("cbramod","mirepnet","neurogpt")
S=("ifnet","eegnet","adfcnn")
HEAD_MULT={"ifnet":.4,"eegnet":20.,"adfcnn":20.}

def params():
    frozen=p.read(p.ROOT/"frozen.json")
    refs=frozen["references"]
    return {**{t:refs[p.ref_key(t+"_ifnet","BNCI2014001",0,666)]["ce"][t]["parameters"] for t in T},
            **{s:refs[p.ref_key("cbramod_"+s,"BNCI2014001",0,666)]["ce"][s]["parameters"] for s in S}}

def rng_hash(stream):
    h=hashlib.sha256()
    for key,v in stream.save().items():
        h.update(key.encode())
        if v is not None:h.update(v.cpu().numpy().tobytes())
    return h.hexdigest()

def orders_for(n,seed):
    gen=torch.Generator().manual_seed(seed+100003)
    orders=[torch.randperm(n,generator=gen) for _ in range(100)]
    h=hashlib.sha256(b"".join(x.numpy().tobytes() for x in orders)).hexdigest()
    return orders,h

def optimizer(model,cfg):
    cls={"adam":torch.optim.Adam,"adamw":torch.optim.AdamW}[cfg["optimizer_type"]]
    opt=cls(model.parameters(),lr=float(cfg["lr"]),weight_decay=float(cfg["weight_decay"]),
            eps=float(cfg["optimizer_eps"]),betas=tuple(cfg["optimizer_betas"]))
    opt.param_groups[0]["base_lr"]=float(cfg["lr"])
    return opt

def init(name,seed,device,protocol):
    return f.build_model(name,"BNCI2014001",22,2,seed,device,protocol)

def metrics(y,z):
    pred=np.asarray(z).argmax(1);y=np.asarray(y)
    return dict(accuracy=float((pred==y).mean()*100),
        balanced_accuracy=float(np.mean([(pred[y==c]==c).mean() for c in (0,1)])*100))

def atomic_npz(path,**kw):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    with tmp.open("wb") as fh:np.savez_compressed(fh,**kw)
    tmp.replace(path)

def run_teacher(name,subject,seed,device,fold,protocol,cfg):
    base=OUT/"teachers"/name/f"s{subject}_seed{seed}"
    target=CACHE/name/f"s{subject}_seed{seed}.npz"
    if base.with_suffix(".json").exists():
        meta=p.read(base.with_suffix(".json"))
        assert target.exists() and f.sha(target)==meta["target_sha256"]
        return
    adapter,model,stream,trace=init(name,seed,device,protocol)
    x,xt,prep=prepare_model(name,fold,adapter)
    labels=torch.as_tensor(fold["y_train"],dtype=torch.long)
    assert len(labels)==1152 and len(xt)==144
    orders,oh=orders_for(len(labels),seed)
    initial_rng=rng_hash(stream)
    opt=optimizer(model,cfg)
    probe=UnifiedPack4TeacherProbe(model,name,2,22,seed+920003+protocol["model_seed_offsets"][name],target_steps=4).to(device)
    po=torch.optim.AdamW(probe.parameters(),lr=.0003,weight_decay=.1)
    po.param_groups[0]["base_lr"]=.0003
    maps=[]
    for ep,order in enumerate(orders):
        model.train();probe.train()
        target_ep=torch.empty(len(labels),2,4,device=device)
        for rows in order.split(int(cfg["batch_size"])):
            opt.zero_grad(set_to_none=True)
            with stream.use():z=adapter.forward(model,x[rows].to(device))[1]
            logits,m=probe.take(len(rows))
            assert m.shape==(len(rows),2,4)
            target_ep[rows]=m.detach()
            y=labels[rows].to(device)
            F.cross_entropy(z,y,label_smoothing=float(cfg["label_smoothing"])).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["clip_grad_norm"]);opt.step()
            po.zero_grad(set_to_none=True)
            F.cross_entropy(logits,y).backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(),1.);po.step()
        apply_cosine_lr(opt,ep+1,100);apply_cosine_lr(po,ep+1,100)
        maps.append(target_ep.cpu().numpy())
        if ep%20==19:print("TEACHER_EPOCH",name,subject,seed,ep+1,flush=True)
    model.eval()
    with torch.no_grad():
        logits=torch.cat([adapter.forward(model,v.to(device))[1].cpu() for v in xt.split(int(cfg["batch_size"]))]).numpy()
    probe.close()
    assert np.isfinite(maps).all()
    atomic_npz(target,maps=np.stack(maps),logits=logits,uids=np.asarray(fold["uid_test"],dtype=str),
        train_uids=np.asarray(fold["uid_train"],dtype=str))
    meta=dict(status="PASS",teacher=name,subject=subject,seed=seed,initial=trace,
        teacher_init_sha256=trace["initial_model_sha256"],teacher_rng_initial_sha256=initial_rng,
        orders_sha256=oh,preprocessing=prep,recipe=cfg,probe_shape=[100,1152,2,4],
        train_uid_sha256=f.uid_hash(fold["uid_train"]),test_uid_sha256=f.uid_hash(fold["uid_test"]),
        target_sha256=f.sha(target),metrics=metrics(fold["y_test"],logits))
    f.write_json(base.with_suffix(".json"),meta)
    atomic_npz(base.with_suffix(".npz"),uids=np.asarray(fold["uid_test"],dtype=str),
        y=np.asarray(fold["y_test"]),logits=logits)
    print("TEACHER_PASS",name,subject,seed,flush=True)
def run_student(kind,student,teacher,subject,seed,device,data,protocol,cfg):
    base=OUT/kind/(student if kind=="ce" else teacher+"_"+student)/f"s{subject}_seed{seed}"
    if base.with_suffix(".json").exists():
        assert base.with_suffix(".npz").exists()
        return
    adapter,model,stream,trace=init(student,seed,device,protocol)
    x,xt,prep=prepare_model(student,data,adapter)
    labels=torch.as_tensor(data["y_train"],dtype=torch.long)
    assert len(labels)==1152 and len(xt)==144
    orders,oh=orders_for(len(labels),seed)
    initial_rng=rng_hash(stream)
    opt=optimizer(model,cfg)
    identity=dict(student_init_sha256=trace["initial_model_sha256"],
        student_rng_initial_sha256=initial_rng,orders_sha256=oh,
        train_uid_sha256=f.uid_hash(data["uid_train"]),test_uid_sha256=f.uid_hash(data["uid_test"]),
        source_manifest_sha256=f.digest(data["metadata"]),preprocessing=prep,recipe=cfg)
    head=None
    if kind=="p":
        guard_stats.clear();guard_stats.update(batches=0,hits=0,max_total_error=0.,max_correct_error=0.,max_incorrect_error=0.,max_float64_mass_error=0.,max_float32_reference_error=0.,first_hits=[])
        target=CACHE/teacher/f"s{subject}_seed{seed}.npz"
        tm=p.read(OUT/"teachers"/teacher/f"s{subject}_seed{seed}.json")
        assert f.sha(target)==tm["target_sha256"]
        assert tm["train_uid_sha256"]==identity["train_uid_sha256"]
        assert tm["test_uid_sha256"]==identity["test_uid_sha256"]
        with np.load(target) as saved:
            assert np.array_equal(saved["train_uids"],np.asarray(data["uid_train"],dtype=str))
            assert np.array_equal(saved["uids"],np.asarray(data["uid_test"],dtype=str))
            maps=torch.from_numpy(saved["maps"].copy())
            teacher_logits=saved["logits"].copy()
        assert tuple(maps.shape)==(100,1152,2,4)
        csp,csp_meta=crossfit_csp(data,seed)
        csp=torch.as_tensor(csp,dtype=torch.float32)
        assert tuple(csp.shape)==(1152,4) and torch.isfinite(csp).all()
        identity.update(teacher_init_sha256=tm["teacher_init_sha256"],
            teacher_rng_initial_sha256=tm["teacher_rng_initial_sha256"],
            teacher_target_sha256=tm["target_sha256"],csp_sha256=f.array_sha(csp.numpy()),csp_identity=csp_meta)
        head=receiver(model,student,"cam",2,seed+910007+protocol["model_seed_offsets"][student],
                      input_samples=1000,target_steps=4).to(device)
        lr=float(cfg["lr"])*HEAD_MULT[student]
        opt.add_param_group(dict(params=list(head.parameters()),lr=lr,base_lr=lr))
        crit=WindowClassCAMKDLoss(temperature=4,target_steps=4,use_entropy_gate=True)
    for ep,order in enumerate(orders):
        model.train()
        if head is not None:head.train()
        effective=effective_kd_weight(ep+1,kd_weight=.5,warmup_epochs=5,ramp_epochs=5)
        for rows in order.split(int(cfg["batch_size"])):
            opt.zero_grad(set_to_none=True)
            with stream.use():z=adapter.forward(model,x[rows].to(device))[1]
            y=labels[rows].to(device)
            loss=F.cross_entropy(z,y,label_smoothing=float(cfg["label_smoothing"]))
            if head is not None:
                _,sm=take(head,len(rows))
                kd,_=guarded_weighted_loss(crit,maps[ep,rows].to(device),sm,y,csp[rows].to(device),"P",None,None)
                loss=student_objective(loss,kd,effective)
            if not torch.isfinite(loss):raise FloatingPointError("nonfinite loss")
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_([v for g in opt.param_groups for v in g["params"]],cfg["clip_grad_norm"])
            if not torch.isfinite(norm):raise FloatingPointError("nonfinite gradient")
            opt.step()
        apply_cosine_lr(opt,ep+1,100)
        if ep%20==19:print("STUDENT_EPOCH",kind,teacher,student,subject,seed,ep+1,flush=True)
    model.eval()
    native=None
    if head is not None:
        head.eval()
        native=fold(model,head,student,"cam",alpha=.5)
        native.eval()
    main=[];aux=[];avg=[];maxerr=0.
    with torch.no_grad():
        for chunk in xt.split(int(cfg["batch_size"])):
            chunk=chunk.to(device)
            z=adapter.forward(model,chunk)[1]
            main.append(z.cpu())
            if head is not None:
                az,_=take(head,len(chunk))
                azz=ensemble_scores(z,az,student,.5)
                fz=native(chunk)
                maxerr=max(maxerr,float((fz-azz).abs().max()))
                assert maxerr<1e-4 and torch.equal(fz.argmax(-1),azz.argmax(-1))
                aux.append(az.cpu());avg.append(azz.cpu())
    logits=torch.cat(main).numpy()
    y=np.asarray(data["y_test"])
    arrays=dict(uids=np.asarray(data["uid_test"],dtype=str),y=y,logits=logits)
    meta=dict(status="PASS",kind=kind,student=student,teacher=teacher,subject=subject,seed=seed,
              identity=identity,metrics=metrics(y,logits))
    if head is not None:
        az=torch.cat(aux).numpy();av=torch.cat(avg).numpy()
        arrays.update(aux_logits=az,folded_logits=av,teacher_logits=teacher_logits)
        meta.update(aux_metrics=metrics(y,az),folded_metrics=metrics(y,av),
                    teacher_metrics=metrics(y,teacher_logits),folded_max_abs_error=maxerr,precision_guard=dict(guard_stats))
        head.close()
    atomic_npz(base.with_suffix(".npz"),**arrays)
    f.write_json(base.with_suffix(".json"),meta)
    print("STUDENT_PASS",kind,teacher,student,subject,seed,flush=True)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--kind",choices=("teacher","ce","p"),required=True)
    parser.add_argument("--teacher",choices=T,default="cbramod")
    parser.add_argument("--student",choices=S,default="ifnet")
    parser.add_argument("--subject",type=int,required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--gpu",type=int,required=True)
    args=parser.parse_args()
    device=_setup_device(args.gpu)
    protocol=f.load_protocol()
    cfg=params()
    data=load_fold(args.subject,args.seed)
    if args.kind=="teacher":
        run_teacher(args.teacher,args.subject,args.seed,device,data,protocol,cfg[args.teacher])
    else:
        run_student(args.kind,args.student,args.teacher if args.kind=="p" else None,args.subject,args.seed,
                    device,data,protocol,cfg[args.student])
if __name__=="__main__":main()
