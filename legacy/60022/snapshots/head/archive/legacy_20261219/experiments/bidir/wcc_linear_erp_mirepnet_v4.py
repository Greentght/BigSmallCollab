"""Frozen cross-teacher/student C outer evaluation."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[key]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse, fcntl, time
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from experiments.bidir import wcc_linear_alignment_outer as old
from experiments.bidir import wcc_linear_alignment_inner as inner
from experiments.bidir import wcc_linear_aggregate as linear
from experiments.bidir import wcc_head_controls as b
from experiments.storage import RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output
NAME="wcc_linear_alignment_grid_erp_mirepnet_v4"
ROOT=require_external_output(RESULTS_ROOT/"bidir"/NAME)
REPORT=require_report_output(REPORTS_ROOT/NAME/"report.md").parent
TEACHERS=("mirepnet",)
STUDENTS=("ifnet","eegnet","adfcnn")
f=b.f
check=b.check
read=b.read

def jobs():
    return [(t,d,s,z) for d in old.DATASETS if d not in b.mi.DATASETS for s in range(1,old.COUNTS[d]+1) for z in old.SEEDS for t in TEACHERS]

def folder(job):
    t,d,s,z=job
    return ROOT/"runs"/t/d/f"s{s}_seed{z}"

def context():
    m=read(b.mi.ROOT/"frozen.json")
    x=read(b.erp.ROOT/"frozen.json")
    prior=read(old.ROOT/"manifest.json")
    check(m["protocol"]==f.load_protocol(),"MI protocol drift")
    w=m["weights"]["mirepnet"]
    check(f.sha(Path(w["path"]))==w["sha256"],"MIRepNet pretrained weight drift")
    check(x["parameters"]==b.erp.settings(),"ERP protocol drift")
    cfg=b.recipes(m,x["parameters"])
    entries={}
    for d in old.DATASETS:
        if d in b.mi.DATASETS: continue
        entries[d]={}
        for t in TEACHERS:

            e=deepcopy(cfg["tasks"][d]["ifnet"]["dual"])
            if t=="mirepnet":
                src=m["parameters"]["BNCI2014001"][t+"_ifnet"][b.mi.ARM]["teacher"]
                e["teacher"]=dict(optimizer=src["optimizer_type"],**{k:src[k] for k in ("lr","weight_decay","batch_size","optimizer_eps","optimizer_betas","clip_grad_norm","label_smoothing")})
            else:
                src=x["parameters"]["methods"]["teacher_ce"]["models"][t]
                e["teacher"]=dict(**src,**{k:x["parameters"][k] for k in ("optimizer_eps","optimizer_betas","clip_grad_norm","label_smoothing")})
            e["students"]={s:deepcopy(cfg["tasks"][d][s]["dual"]["student"]) for s in STUDENTS}
            e["student_modules"]={s:deepcopy(cfg["tasks"][d][s]["dual"]["module"]) for s in STUDENTS}
            entries[d][t]=e
    files=[str(Path(__file__).resolve().relative_to(f.ROOT)),"experiments/bidir/queue_wcc_linear_erp_mirepnet_v4.py","experiments/bidir/wcc_linear_grid_v4.py"]
    doc=dict(name=NAME,scope="outer_test_frozen",teachers=list(TEACHERS),students=list(STUDENTS),
        jobs=[list(j) for j in jobs()],epochs=100,alpha={"BNCI2014001":.8,"BNCI2014008":0.,"Nakanishi2015":.7},
        entries=entries,source_sha=[f.sha(b.mi.ROOT/"frozen.json"),f.sha(b.erp.ROOT/"frozen.json"),f.sha(old.ROOT/"manifest.json")],
        old_identity=f.digest(prior),code={p:f.sha(f.ROOT/p) for p in files},
        implementation_sha={p:f.sha(f.ROOT/p) for p in ("experiments/bidir/wcc_linear_alignment_inner.py","experiments/bidir/wcc_linear_alignment_outer.py","experiments/bidir/wcc_head_controls.py","experiments/bidir/wcc_linear_aggregate.py")},
        torch=str(torch.__version__),numpy=str(np.__version__),p300_teacher="existing UnifiedPack4TeacherProbe / make_probe, four pooled windows; single physical token broadcast identically to four slots for aggregate, no empty windows",
        coverage="First MIRepNet ERP transfer; MI-001 teacher optimizer; resample 256 to 250Hz preserving duration, P300 .5-40Hz, SSVEP broadband; calibration-only EA and scalp interpolation; 11/61 tokens",
        reuse="NeuroGPT IFNet C and native CE from verified outer; native CE shared across teachers per student; frozen student recipes from head controls")
    return m,x,doc

def prepare():
    *_,doc=context()
    ROOT.mkdir(parents=True,exist_ok=True)
    p=ROOT/"manifest.json"
    if p.exists(): check(read(p)==doc,"manifest drift")
    else: f.write_json(p,doc)
    print("prepared",ROOT,f.digest(doc),len(jobs()),flush=True)

def post(name,entry,start,device,seed,orders,y,weight,targets,teacher_agg):
    cfg,mod=entry["student"],entry["module"]
    original,forward,original_rng,train,val,_=start
    net,rng=deepcopy(original),deepcopy(original_rng)
    k=targets.shape[1]
    head=b.wcc.receiver(net,name,"cam",k,seed,train.shape[-1],4).to(device)
    with torch.random.fork_rng(devices=[]):
        agg=linear.Aggregate(k).to(device)
    opt=b.optimizer(net,cfg)
    lr=cfg["lr"]*mod["head_lr_mult"]*max(1.,mod["low_shot_lr_ref_trials"]/len(y))
    params=list(head.parameters())+list(agg.parameters())
    opt.add_param_group(dict(params=params,lr=lr,base_lr=lr))
    clip=list(net.parameters())+params
    trace=dict(initial_aggregate_sha=f.state_hash(agg),head_init=f.state_hash(head),head_lr=lr,updates=0)
    then=time.monotonic()
    for ep,order in enumerate(orders):
        net.train()
        lam=linear.effective_kd_weight(ep+1,mod["kd_weight"],mod["warmup_epochs"],mod["ramp_epochs"])
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)): native=forward(net,train[idx])
            _,maps=b.take(head,len(idx))
            maps=F.adaptive_avg_pool1d(maps,4)
            aux=agg(maps)
            loss=F.cross_entropy(native,y[idx],weight=weight,label_smoothing=cfg["label_smoothing"])+F.cross_entropy(aux,y[idx],weight=weight)
            if lam: loss=loss+lam*inner.post_loss(targets[idx],maps,teacher_agg,agg,mod["temperature"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clip,cfg["clip_grad_norm"],error_if_nonfinite=True)
            opt.step()
            trace["updates"]+=1
        b.cross.cosine(opt,ep+1,100)
    torch.cuda.synchronize(device)
    trace["train_seconds"]=time.monotonic()-then
    net.eval(); head.eval(); agg.eval()
    parts={k:[] for k in ("main","aux")}
    with torch.no_grad():
        for chunk in val.split(cfg["batch_size"]):
            native=forward(net,chunk)
            _,maps=b.take(head,len(chunk))
            aux=agg(F.adaptive_avg_pool1d(maps,4))
            parts["main"].append(native.cpu()); parts["aux"].append(aux.cpu())
    head.close()
    return {k:torch.cat(v) for k,v in parts.items()},trace

def valid(job,identity):
    p=folder(job)
    if not (p/"completion.json").exists(): return False
    check(read(p/"completion.json")=={k:f.sha(p/k) for k in ("evaluation.json","predictions.npz")},"corrupt completion")
    rec=read(p/"evaluation.json")
    check(rec["identity"]==identity and rec["job"]==list(job),"result identity drift")
    return True

def run(job,ctx,device):
    t,d,s,z=job
    m,x,doc=ctx
    b.TEACHER=t
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    split=old.outer_split((d,s,z),m,x)
    y=torch.tensor(split["y_cal"],dtype=torch.long,device=device)
    k=len(np.unique(split["y_cal"]))
    w=b.erp.class_weights(split["y_cal"],k,d=="BNCI2014008")
    weight=None if w is None else torch.tensor(w,device=device,dtype=torch.float)
    protocol=m["protocol"] if d in b.mi.DATASETS else x["parameters"]
    g=torch.Generator().manual_seed(z+protocol["shuffle_seed_offset"])
    orders=[torch.randperm(len(y),generator=g).to(device) for _ in range(100)]
    entry=doc["entries"][d][t]
    identity=f.digest(doc)
    oldjob=(d,s,z)
    reuse=t=="neurogpt"
    oldrec=None
    oldarr={}
    if reuse:
        check(old.valid(oldjob,doc["old_identity"]),"missing original outer")
        oldrec=read(old.folder(oldjob)/"evaluation.json")
        check(oldrec["train"]==split["train"] and oldrec["test"]==split["val"],"old split drift")
        with np.load(old.folder(oldjob)/"predictions.npz",allow_pickle=False) as a:
            check(a["uids"].astype(str).tolist()==split["val"] and np.array_equal(a["y"],split["y_test"]),"old predictions mismatch")
            oldarr={k:a[k].copy() for k in a.files}
    # Targets were not retained. Other teachers train once per group. For NeuroGPT
    # regenerate only when new student arms require targets.
    # Preserve a single physical token for P300. Broadcast its logits only
    # for the four-slot linear readout; no empty windows are introduced.
    base_probe=b.UnifiedPack4TeacherProbe
    class SingleTokenCompatibleProbe(base_probe):
        def take(self,batch):
            pooled,maps=super().take(batch)
            return pooled,maps.expand(-1,-1,4) if maps.shape[-1]==1 else maps
    b.UnifiedPack4TeacherProbe=SingleTokenCompatibleProbe
    original_make_probe=b.cross.make_probe
    def make_probe(*args,**kwargs):
        probe=original_make_probe(*args,**kwargs)
        original_take=probe.take
        def take(batch):
            pooled,maps=original_take(batch)
            return pooled,maps.expand(-1,-1,4) if maps.shape[-1]==1 else maps
        probe.take=take
        return probe
    b.cross.make_probe=make_probe
    original_build=b.build
    def build_retained(job,m,x,split,name,k,device):
        if name!="mirepnet":
            return original_build(job,m,x,split,name,k,device)
        from models.mirepnet.adapter import MIRepNetAdapter
        from scipy.signal import resample_poly,butter,sosfiltfilt
        from data import channels
        from experiments.distill.run_fewshot_structure_kd import _fit_ea,_apply_ea
        with f.initialization_rng(z,device):
            adapter=MIRepNetAdapter(device=device,dataset_name=d)
            net=adapter.build(k)
        rng=b.replay.IsolatedStream(f.ModelRNG(z+x["parameters"]["model_dropout_seed_offset"],device))
        def transform(raw):
            a=resample_poly(np.asarray(raw,dtype=np.float64),250,256,axis=-1)
            a=a[...,:x["parameters"]["datasets"][d]["samples_250"]]
            if d=="BNCI2014008":
                a=sosfiltfilt(butter(4,(.5,40),fs=250,btype="bandpass",output="sos"),a,axis=-1)
            return a.astype(np.float32)
        cal=transform(split["x_cal_raw"]); test=transform(split["x_test_raw"])
        ea=_fit_ea(cal)
        names=[n.upper() for n in getattr(channels,d+"_chn_names")]
        check(len(names)==cal.shape[1],"MIRepNet channel count mismatch")
        def pad(a):
            return adapter._pad(_apply_ea(a,ea),adapter._template,names).astype(np.float32)
        train=torch.from_numpy(pad(cal)).to(device)
        val=torch.from_numpy(pad(test)).to(device)
        check(torch.isfinite(train).all().item() and torch.isfinite(val).all().item(),"nonfinite input")
        trace=dict(initial_model_sha256=f.state_hash(net),train_sha=f.array_sha(train.cpu().numpy()),
                   val_sha=f.array_sha(val.cpu().numpy()),ea_sha=f.array_sha(ea),channels=names,
                   source_protocol="first ERP transfer; 256->250Hz, calibration EA then inverse-distance pad")
        return net,lambda model,batch:adapter.forward(model,batch)[1],rng,train,val,trace
    b.build=build_retained
    original_make_probe=b.cross.make_probe
    def make_probe(*args,**kwargs):
        net,name,spec,cfg=args
        n=cfg["datasets"][d]["samples_250"]
        tokens=(n-99)//15+1
        return base_probe(net,name,k,8,z+cfg["module"]["probe_head_seed_offset"],seq_tokens=tokens)
    b.cross.make_probe=make_probe
    targets,pred,agg,teacher_trace=linear.teacher(oldjob,m,x,split,device,entry,orders,y,k,weight)
    b.build=original_build
    b.UnifiedPack4TeacherProbe=base_probe
    b.cross.make_probe=original_make_probe
    if reuse:
        check(teacher_trace["targets_sha"]==oldrec["teacher"]["targets_sha"],"teacher replay differs")
        check(teacher_trace["aggregate_sha"]==oldrec["teacher"]["aggregate_sha"],"teacher aggregate replay differs")
    arrays=dict(y=np.asarray(split["y_test"],dtype=np.int64),uids=np.asarray(split["val"],dtype=str),teacher=pred.cpu().numpy())
    rec=dict(job=list(job),identity=identity,source=split["source"],train=split["train"],val=split["val"],teacher=teacher_trace,
        orders_sha=f.array_sha(torch.stack(orders).cpu().numpy()),class_weights=None if w is None else w.tolist(),students={})
    for name in STUDENTS:
        cfg=deepcopy(entry)
        cfg["student"]=entry["students"][name]
        cfg["module"]=entry["student_modules"][name]
        if reuse and name=="ifnet":
            for dest,src in (("main","C_main"),("aux","C_aux"),("ce","only_student_ce_main")):
                arrays[name+"_"+dest]=oldarr[src]
            rec["students"][name]=dict(source="reused_old_outer",path=str(old.folder(oldjob)))
            continue
        b.TEACHER="neurogpt"
        start=b.build(oldjob,m,x,split,name,k,device)
        b.TEACHER=t
        shared_root=Path(str(ROOT).replace("grid_erp_mirepnet_v4","grid_outer_v4"))
        shared_identity=f.digest(read(shared_root/"manifest.json"))
        ce_dir=shared_root/"ce"/d/f"s{s}_seed{z}"/name
        ce_dir.mkdir(parents=True,exist_ok=True)
        with (ce_dir/"lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            cp=ce_dir/"ce.npz"; jp=ce_dir/"identity.json"
            ce_id=dict(identity=shared_identity,dataset=d,subject=s,seed=z,student=name,initial=start[-1],
                       orders_sha=rec["orders_sha"],train_sha=f.digest(split["train"]),test_sha=f.digest(split["val"]),
                       config=cfg["student"])
            if cp.exists():
                check(jp.exists() and read(jp)["identity"]==ce_id and read(jp)["sha"]==f.sha(cp),"CE identity mismatch")
                with np.load(cp,allow_pickle=False) as a: ce=a["logits"].copy()
            else:
                if name=="ifnet":
                    check(old.valid(oldjob,doc["old_identity"]),"missing IFNet CE")
                    with np.load(old.folder(oldjob)/"predictions.npz",allow_pickle=False) as a: ce=a["only_student_ce_main"].copy()
                    tr=dict(source=str(old.folder(oldjob)))
                else:
                    score,tr=old.single_head_ce(cfg,start,device,orders,y,weight)
                    ce=score.numpy()
                temp=ce_dir/"ce.tmp.npz"; np.savez_compressed(temp,logits=ce); temp.replace(cp)
                f.write_json(jp,dict(identity=ce_id,sha=f.sha(cp),trace=tr))
        seed_head=z+protocol["model_seed_offsets"][name]+cfg["module"]["head_seed_offset"]
        scores,tr=post(name,cfg,start,device,seed_head,orders,y,weight,targets,agg)
        arrays[name+"_main"]=scores["main"].numpy()
        arrays[name+"_aux"]=scores["aux"].numpy()
        arrays[name+"_ce"]=ce
        rec["students"][name]=dict(source="trained_C",initial=start[-1],trace=tr,ce_identity=str(jp))
    check(all(np.isfinite(v).all() for key,v in arrays.items() if key!="uids"),"nonfinite logits")
    out=folder(job); out.mkdir(parents=True,exist_ok=True)
    tmp=out/"predictions.tmp.npz"; np.savez_compressed(tmp,**arrays); tmp.replace(out/"predictions.npz")
    f.write_json(out/"evaluation.json",rec)
    f.write_json(out/"completion.json",{k:f.sha(out/k) for k in ("evaluation.json","predictions.npz")})

def worker(gpu,indices):
    ctx=context()
    check(read(ROOT/"manifest.json")==ctx[-1],"manifest drift")
    identity=f.digest(ctx[-1])
    device=b.wcc._setup_device(gpu)
    torch.empty(1,device=device)
    for index in indices:
        job=jobs()[index]; out=folder(job); out.mkdir(parents=True,exist_ok=True)
        with (out/"run.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not valid(job,identity):
                print("start",job,flush=True)
                run(job,ctx,device)
                check(valid(job,identity),"missing completion")
                print("done",job,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--gpu",type=int)
    p.add_argument("--worker",type=int,nargs="+")
    p.add_argument("--folder")
    a=p.parse_args()
    if a.prepare: prepare()
    elif a.worker is not None:
        check(a.folder==str(ROOT),"invalid output")
        worker(a.gpu,a.worker)
    else: p.error("action required")


