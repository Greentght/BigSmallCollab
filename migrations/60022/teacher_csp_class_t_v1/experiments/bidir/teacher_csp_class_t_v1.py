"""Selective bidirectional class transfer with a teacher-only CSP reference head."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import fcntl, math, random
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from experiments.bidir import csp_all45_train as p
from experiments.bidir import mi001_csp_single_train as old, mi001_csp_mutual as ml
from experiments.storage import RESULTS_ROOT, require_external_output
ROOT=require_external_output(RESULTS_ROOT/"bidir/teacher_csp_class_t_v1")

def jobs():
    return [dict(ds=d,s=s,z=z,arm="T",big=b,small=n) for d in p.base.DATASETS
            for s in range(p.base.DATASETS[d]) for z in p.SEEDS for b in p.BIG for n in p.SMALL]
def folder(j):
    return ROOT/"runs"/j["ds"]/(j["big"]+"_"+j["small"])/("s%d_z%d"%(j["s"],j["z"]))/"T"
def source_identity():
    import hashlib
    files=[Path(__file__),Path(p.__file__),Path(old.__file__),Path(ml.__file__),
           Path(p.replay.__file__),Path(p.prep.__file__),Path(p.controls.__file__),
           Path(p.f.__file__),p.FROZEN]
    return p.f.digest({str(f):p.f.sha(f) for f in files})

SOURCE_ID=source_identity()
G_ROOT=require_external_output(RESULTS_ROOT/"bidir/class_only_all45_v1")

def valid(j):
    d=folder(j); m=d/"result.json"; n=d/"result.npz"
    if not m.exists() and not n.exists(): return False
    if not m.exists() or not n.exists(): raise ValueError("Partial result")
    r=p.read(m)
    if r["job"]!=j or r["sha256"]!=p.f.sha(n) or r["code"]!=p.f.sha(__file__) or r["source_identity"]!=SOURCE_ID:
        raise ValueError("Result identity drift")
    return True

def build(name,ds,s,z,sp,device,fz):
    ref=p.ref(fz,ds,s,z,name)
    adapter,net,rng,trace=p.replay.build(name,ds,sp,len(np.unique(sp["y_cal"])),z,device,ref,fz["protocol"])
    train,test,pp=p.prep.prepare_input(name,ds,sp,adapter)
    cfg=ref["parameters"]
    opt=p.controls.optimizer(net,dict(optimizer=cfg["optimizer_type"],**{k:cfg[k] for k in ("lr","weight_decay","optimizer_eps","optimizer_betas","clip_grad_norm","batch_size","label_smoothing")}))
    net.train()
    return dict(net=net,adapter=adapter,rng=rng,train=train.to(device),test=test.to(device),
                head=None,captured=[],opt=opt,cfg=cfg,trace=trace,preprocessing=pp,
                generator=torch.Generator().manual_seed(z+fz["protocol"]["shuffle_seed_offset"]))

def select(receiver,donor,y):
    qr=F.cross_entropy(receiver,y,reduction="none")
    qd=F.cross_entropy(donor,y,reduction="none")
    return p.weights(qr,qd,torch.full_like(qr,math.log(receiver.shape[1])))

def collect(models,names,arrays,device,diag):
  for n,o in models.items():
      pref="big_" if n==names[0] else "small_"
      vals=old.evaluate(o,[o["train"],o["test"]],device)
      for split,(l,c) in zip(("train","test"),vals):
        arrays[pref+split+"_logits"]=l.cpu().numpy()
        if n==names[0]: arrays[pref+split+"_csp"]=c.cpu().numpy()
      if o.get("hook") is not None: o["hook"].remove()
      arrays[pref+"direction_diagnostics"]=np.asarray(diag[n])

def run(j,device):
    if j not in jobs(): raise ValueError("Invalid job")
    device=torch.device(device)
    if device.type!="cuda" or os.getpriority(os.PRIO_PROCESS,0)<10: raise ValueError("CUDA/nice required")
    torch.cuda.set_device(device);torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1: torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    ds,s,z=(j[k] for k in ("ds","s","z"))
    random.seed(z);np.random.seed(z);torch.random.default_generator.manual_seed(z);torch.cuda.manual_seed(z)
    d=folder(j);d.mkdir(parents=True,exist_ok=True)
    with (d/"lock").open("a") as lk:
      fcntl.flock(lk,fcntl.LOCK_EX)
      if valid(j): return
      fz=p.frozen()
      src,sp,uid,testuid=p.f.data_for(ds,s,z,fz["protocol"])
      names=[j["big"],j["small"]]
      for name in names:
        ref=p.ref(fz,ds,s,z,name)
        ru,ry,_=p.base.prediction(ref["path"],name)
        if not np.array_equal(ru,np.asarray(testuid).astype(str)) or not np.array_equal(ry,sp["y_test"]) or ref["identity"]["train_uid_sha256"]!=p.f.uid_hash(uid):
            raise ValueError("CE split identity")
      y=torch.as_tensor(sp["y_cal"],dtype=torch.long,device=device)
      p.CACHE=p.require_external_output(p.DATA_CACHE_ROOT/"teacher_csp_class_t_v1")
      target=torch.as_tensor(p.target_cache(ds,s,z,sp,uid),device=device)
      models={names[0]:p.build(names[0],ds,s,z,sp,device,fz,target.shape[1]),
              names[1]:build(names[1],ds,s,z,sp,device,fz)}
      old_path=G_ROOT/"runs"/ds/(names[0]+"_"+names[1])/("s%d_z%d"%(s,z))/"G"/"result.json"
      g=p.read(old_path)
      if g["train_uid_sha256"]!=p.f.uid_hash(uid) or g["test_uid_sha256"]!=p.f.uid_hash(testuid):
        raise ValueError("G split identity")
      for n,o in models.items():
        if o["trace"]!=g["initial"][n]: raise ValueError("G native initialization or RNG parity drift: "+n)
      diag={n:[] for n in names}
      for ep in range(1,101):
        snap={n:old.evaluate(o,[o["train"]],device)[0][0] for n,o in models.items()}
        for o in models.values():
          o["net"].train()
          if o["head"] is not None: o["head"].train()
        for n,o in models.items():
          peer=names[1] if n==names[0] else names[0]
          w=select(snap[n],snap[peer],y)
          diag[n].append([float((w>0).float().mean()),float(w.mean()),float((w>0).sum()),len(y)])
          idxs=torch.randperm(len(y),generator=o["generator"]).to(device).split(o["cfg"]["batch_size"])
          for idx in idxs:
            def objective(l,c):
              val=F.cross_entropy(l,y[idx],label_smoothing=o["cfg"]["label_smoothing"])
              dl=snap[peer][idx].detach()
              kl=F.kl_div(F.log_softmax(l/4,1),F.softmax(dl/4,1),reduction="none").sum(1)*16
              if n==names[0]:
                val=val+.1*F.mse_loss(c,target[idx])
              return val+ml.alpha(ep)*(w[idx]*kl).mean()
            old.step(o,idx,objective)
          for group in o["opt"].param_groups: group["lr"]=o["cfg"]["lr"]*.5*(1+np.cos(np.pi*ep/100))
      arrays=dict(train_uid=np.asarray(uid,dtype=str),test_uid=np.asarray(testuid,dtype=str),train_y=np.asarray(sp["y_cal"]),test_y=np.asarray(sp["y_test"]))
      collect(models,names,arrays,device,diag)
      data=d/"result.npz";p.save_np(data,**arrays)
      p.f.write_json(d/"result.json",dict(job=j,sha256=p.f.sha(data),code=p.f.sha(__file__),
          source_identity=SOURCE_ID,teacher_csp_target_sha256=p.f.array_sha(target.cpu().numpy()),
          initial={n:o["trace"] for n,o in models.items()},epochs=100,exposures=100*len(y),
          train_uid_sha256=p.f.uid_hash(uid),test_uid_sha256=p.f.uid_hash(testuid),
          diagnostics="per epoch recipient active fraction, mean weight, active count, sample count; before alpha"))
    torch.cuda.empty_cache()
