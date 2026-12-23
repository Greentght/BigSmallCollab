"""Cross-dataset fixed CSP transfer ablation. Training targets use calibration only."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import fcntl, hashlib, json, math, random
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from scipy.signal import butter,sosfiltfilt
from scipy.linalg import eigh
from experiments.bidir import fixed_fewshot as f, ce_rng_replay as replay
from experiments.bidir import all45_nocam_vs_kd_protocol as base
from experiments.bidir import mi001_csp_single_train as old, mi001_csp_mutual as ml
from experiments.bidir import wcc_final_preprocessing as prep, wcc_head_controls as controls
from experiments.storage import RESULTS_ROOT, DATA_CACHE_ROOT, require_external_output
ROOT=require_external_output(RESULTS_ROOT/"bidir/csp_all45_v1")
CACHE=require_external_output(DATA_CACHE_ROOT/"csp_all45_v1")
FROZEN=Path("/data1/llx/BigSmallcollab/results/bidir/all45_nocam_vs_kd_v1/frozen.json")
DATA=[d for d in base.DATASETS if d!="BNCI2014001"]
BIG=base.TEACHERS
SMALL=base.STUDENTS
SEEDS=base.SEEDS
def jobs():
    out=[]
    for ds in DATA:
      for s in range(base.DATASETS[ds]):
       for z in SEEDS:
        out.extend(dict(ds=ds,s=s,z=z,arm="B",model=m) for m in BIG+SMALL)
        out.extend(dict(ds=ds,s=s,z=z,arm=a,big=b,small=n) for b in BIG for n in SMALL for a in ("X","Y","C","F"))
    return out
def key(j): return json.dumps(j,sort_keys=True,separators=(",",":"))
def folder(j):
    return ROOT/"runs"/j["ds"]/(j.get("model") or j["big"]+"_"+j["small"])/("s%d_z%d"%(j["s"],j["z"]))/j["arm"]
def read(p): return json.loads(Path(p).read_text())
def frozen(): return read(FROZEN)
def ref(fz,ds,s,z,name):
    # Each model's retained CE recipe is shared across all pairings.
    b=name if name in BIG else BIG[0]
    n=SMALL[0] if name in BIG else name
    return fz["references"][base.ref_key(b+"_"+n,ds,s,z)]["ce"][name]
def save_np(path,**data):
    tmp=path.with_name(path.name+".tmp.npz")
    np.savez_compressed(tmp,**data);tmp.replace(path)
def targets(x,y):
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y)
    c=x.shape[1]; classes=np.unique(y)
    if len(classes) not in (2,4) or c<3: raise ValueError("Invalid CSP dimensions")
    outputs=[]
    for band in ((8,13),(13,30)):
      a=sosfiltfilt(butter(4,band,fs=250,btype="bandpass",output="sos"),x,axis=-1)
      ac=a-a.mean(-1,keepdims=True)
      cov=ac@ac.transpose(0,2,1)
      tr=np.trace(cov,axis1=1,axis2=2)
      if np.any(tr<=0): raise ValueError("Zero variance")
      cov=cov/tr[:,None,None]
      n=min(2,c//2)
      for cls in ([classes[0]] if len(classes)==2 else classes):
        masks=(y==cls,y!=cls)
        matrices=[cov[m].mean(0) for m in masks]
        matrices=[.9*v+.1*np.trace(v)/c*np.eye(c) for v in matrices]
        _,v=eigh(matrices[0],matrices[0]+matrices[1])
        w=v[:,list(range(n))+list(range(c-n,c))].T
        signs=np.sign(w[np.arange(len(w)),np.argmax(abs(w),axis=1)])
        w=w*signs[:,None]
        outputs.append(np.log(np.var(w@a,axis=-1)))
    z=np.concatenate(outputs,axis=1)
    sd=z.std(0)
    if np.any(sd<1e-12) or not np.isfinite(z).all(): raise ValueError("Invalid CSP")
    return ((z-z.mean(0))/sd).astype(np.float32)
def target_cache(ds,s,z,sp,uid):
    path=CACHE/ds/("s%d_z%d.npz"%(s,z));path.parent.mkdir(parents=True,exist_ok=True)
    identity=f.digest(dict(uid=uid,labels=np.asarray(sp["y_cal"]).tolist(),raw=f.array_sha(sp["x_cal_raw"]),code=f.sha(__file__)))
    with path.with_suffix(".lock").open("a") as lk:
      fcntl.flock(lk,fcntl.LOCK_EX)
      if path.exists():
        with np.load(path,allow_pickle=False) as v:
          if str(v["identity"])!=identity: raise ValueError("CSP cache identity")
          return v["target"].copy()
      t=targets(sp["x_cal_raw"],sp["y_cal"])
      save_np(path,target=t,identity=np.asarray(identity))
      return t
def quality(logits,csp,target,y):
    cls=F.cross_entropy(logits.detach(),y,reduction="none")
    bands=(csp.detach()-target).square().reshape(len(y),2,-1).mean(-1)
    baseline=torch.cat((torch.full_like(cls,math.log(logits.shape[1]))[:,None],target.square().reshape(len(y),2,-1).mean(-1)),1)
    return torch.cat((cls[:,None],bands),1),baseline
def weights(receiver,donor,baseline):
    return ((receiver-donor)/(receiver+donor+1e-8)).clamp(0,1)*(torch.minimum(receiver,donor)<baseline)
def transfer(logits,csp,snap,w):
    dl,dc=(v.detach() for v in snap)
    kl=F.kl_div(F.log_softmax(logits/4,1),F.softmax(dl/4,1),reduction="none").sum(1)*16
    mse=(csp-dc).square().reshape(len(csp),2,-1).mean(-1)
    return (w[:,0]*kl).mean()+.1*(w[:,1:]*mse).mean()
def build(name,ds,s,z,sp,device,fz,dim):
    reference=ref(fz,ds,s,z,name)
    adapter,net,rng,trace=replay.build(name,ds,sp,int(len(np.unique(sp["y_cal"]))),z,device,reference,fz["protocol"])
    train,test,pp=prep.prepare_input(name,ds,sp,adapter)
    cfg=reference["parameters"]
    # Resolve native classifier input dimension without mutating the native trajectory.
    captured=[]
    hook=old.old.classifier(net,name).register_forward_pre_hook(lambda m,args:captured.append(args[0].flatten(1)))
    net.eval()
    try:
      with torch.no_grad(),torch.random.fork_rng(devices=[device.index]):
        saved=[(m,m.weight.detach().clone()) for m in net.modules() if type(m).__name__ in ("LinearWithConstraint","Conv2dWithConstraint")]
        adapter.forward(net,train[:1].to(device))
        for m,w in saved: m.weight.copy_(w)
      if len(captured)!=1: raise ValueError("Classifier capture")
      width=captured[0].shape[1]
    finally: hook.remove()
    net.train()
    head=torch.nn.Linear(width,dim)
    # Isolate initialization from native streams.
    with torch.random.fork_rng(devices=[]):
      torch.random.default_generator.manual_seed(z+930011+(BIG+SMALL).index(name)*1000)
      head.reset_parameters()
    head=head.to(device)
    opt=controls.optimizer(net,dict(optimizer=cfg["optimizer_type"],**{k:cfg[k] for k in ("lr","weight_decay","optimizer_eps","optimizer_betas","clip_grad_norm","batch_size","label_smoothing")}))
    opt.add_param_group(dict(params=head.parameters(),base_lr=cfg["lr"]))
    captured=[]
    hook=old.old.classifier(net,name).register_forward_pre_hook(lambda m,args:captured.append(args[0].flatten(1)))
    return dict(net=net,adapter=adapter,rng=rng,train=train.to(device),test=test.to(device),head=head,opt=opt,cfg=cfg,captured=captured,hook=hook,trace=trace,preprocessing=pp,generator=torch.Generator().manual_seed(z+fz["protocol"]["shuffle_seed_offset"]))
def valid(j):
    p=folder(j);m=p/"result.json";n=p/"result.npz"
    if not m.exists() and not n.exists(): return False
    if not m.exists() or not n.exists(): raise ValueError("Partial result "+str(p))
    r=read(m)
    if r["job"]!=j or r["sha256"]!=f.sha(n) or r["code"]!=f.sha(__file__): raise ValueError("Result identity drift")
    return True
def run(j,device):
    if j not in jobs(): raise ValueError("Invalid job")
    device=torch.device(device)
    if device.type!="cuda" or os.getpriority(os.PRIO_PROCESS,0)<10: raise ValueError("CUDA/nice")
    torch.cuda.set_device(device);torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1: torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    ds,s,z,a=(j[k] for k in ("ds","s","z","arm"))
    random.seed(z);np.random.seed(z);torch.random.default_generator.manual_seed(z);torch.cuda.manual_seed(z)
    p=folder(j);p.mkdir(parents=True,exist_ok=True)
    with (p/"lock").open("a") as lk:
      fcntl.flock(lk,fcntl.LOCK_EX)
      if valid(j): return
      fz=frozen()
      src,sp,uid,testuid=f.data_for(ds,s,z,fz["protocol"])
      names=[j["model"]] if a=="B" else ([j["big"],j["small"]] if a=="F" else [j["small"]])
      for name in ([j["model"]] if a=="B" else [j["big"],j["small"]]):
        r=ref(fz,ds,s,z,name)
        ru,ry,_=base.prediction(r["path"],name)
        if not np.array_equal(ru,np.asarray(testuid).astype(str)) or not np.array_equal(ry,sp["y_test"]): raise ValueError("CE test identity")
        if r["identity"]["train_uid_sha256"]!=f.uid_hash(uid): raise ValueError("CE train identity")
      target=torch.as_tensor(target_cache(ds,s,z,sp,uid),device=device)
      y=torch.as_tensor(sp["y_cal"],dtype=torch.long,device=device)
      models={n:build(n,ds,s,z,sp,device,fz,target.shape[1]) for n in names}
      donor=None; final={}
      if a in ("X","Y","C"):
        bj=dict(ds=ds,s=s,z=z,arm="B",model=j["big"])
        if not valid(bj): raise ValueError("Missing B donor")
        with np.load(folder(bj)/"result.npz",allow_pickle=False) as v:
          if not np.array_equal(v["train_uid"],np.asarray(uid).astype(str)): raise ValueError("Donor UID")
          donor=(torch.as_tensor(v["snapshot_logits"],device=device),torch.as_tensor(v["snapshot_csp"],device=device))
          final={ "big_"+k:v[k].copy() for k in ("train_logits","test_logits","train_csp","test_csp") }
      arrays=dict(train_uid=np.asarray(uid,dtype=str),test_uid=np.asarray(testuid,dtype=str),train_y=np.asarray(sp["y_cal"]),test_y=np.asarray(sp["y_test"]))
      sl=[];sc=[]
      for ep in range(1,101):
        current={n:old.evaluate(o,[o["train"]],device)[0] for n,o in models.items()}
        for o in models.values(): o["net"].train();o["head"].train()
        if a=="B":
          snap=current[j["model"]];sl.append(snap[0].cpu().numpy());sc.append(snap[1].cpu().numpy())
        if a in ("X","Y","C"): current[j["big"]]=tuple(v[ep-1] for v in donor)
        for n,o in models.items():
          idxs=torch.randperm(len(y),generator=o["generator"]).to(device).split(o["cfg"]["batch_size"])
          for idx in idxs:
            def objective(l,c):
              val=F.cross_entropy(l,y[idx],label_smoothing=o["cfg"]["label_smoothing"])+.1*F.mse_loss(c,target[idx])
              if a=="B": return val
              b,t=j["big"],j["small"]
              peer=b if n==t else t
              snap=tuple(v[idx] for v in current[peer])
              w=torch.ones((len(idx),3),device=device)
              if a=="F":
                qr,baseq=quality(*[v[idx] for v in current[n]],target[idx],y[idx])
                qd,_=quality(*snap,target[idx],y[idx]);w=weights(qr,qd,baseq)
              if a=="X": w[:,0]=0
              if a=="Y": w[:,1:]=0
              return val+ml.alpha(ep)*transfer(l,c,snap,w)
            old.step(o,idx,objective)
          for group in o["opt"].param_groups: group["lr"]=o["cfg"]["lr"]*.5*(1+np.cos(np.pi*ep/100))
      for n,o in models.items():
        vals=old.evaluate(o,[o["train"],o["test"]],device)
        prefix="" if a=="B" else ("big_" if n==j["big"] else "small_")
        for split,(l,c) in zip(("train","test"),vals):
          arrays[prefix+split+"_logits"]=l.cpu().numpy();arrays[prefix+split+"_csp"]=c.cpu().numpy()
        o["hook"].remove()
      arrays.update(final)
      if a=="B": arrays.update(snapshot_logits=np.stack(sl),snapshot_csp=np.stack(sc))
      data=p/"result.npz";save_np(data,**arrays)
      f.write_json(p/"result.json",dict(job=j,sha256=f.sha(data),code=f.sha(__file__),initial={n:o["trace"] for n,o in models.items()},target_dim=target.shape[1],train_uid_sha256=f.uid_hash(uid),test_uid_sha256=f.uid_hash(testuid),epochs=100,exposures=100*len(y)))
    torch.cuda.empty_cache()

def parity_jobs(): return []

