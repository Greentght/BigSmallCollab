"""Fixed IFNet-to-NeuroGPT frequency-response distillation on inner 001."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse,copy,fcntl,time,math
import numpy as np
import torch
from torch.nn import functional as F
from data.channels import BNCI2014001_chn_names
from experiments.bidir import wcc_five_arm_001 as old
from experiments.bidir import run_wcc_global_controls_001 as glob
from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import ce_rng_replay as replay
from experiments.bidir import wcc_final_protocol as protocol
from experiments.bidir.run_wcc_final import _setup_device
from collab.direct_fc_kd import DirectFCKDLoss,effective_kd_weight
from experiments.storage import RESULTS_ROOT,require_external_output

ROOT=require_external_output(RESULTS_ROOT/"bidir/frequency_response_ifnet_neurogpt_001_v1")
MANIFEST=ROOT/"manifest.json"
ARMS=("native_ce","aug_ce","ordinary_kd","matched","within_class","swapped_band")
FILES=("experiments/bidir/run_frequency_response_001.py","experiments/bidir/queue_frequency_response_001.py",
       "docs/frequency_response_001.md")
BANDS=(("C3",8.,13.),("C4",8.,13.),("C3",13.,30.),("C4",13.,30.))
EPS=.10
EVAL_EPS=.20
SCALE_FLOOR=.1
WEIGHT=.1

def check(ok,msg):
    if not ok: raise ValueError(msg)

def manifest(persist=False):
    glob.load_frozen()
    d=dict(name=ROOT.name,scope="inner_validation",dataset=old.DATASET,subjects=list(range(1,10)),
           seeds=list(old.SEEDS),teacher="ifnet",student="neurogpt",arms=list(ARMS),
           source_manifest_sha256=fixed.sha(old.MANIFEST_PATH),
           code_sha256={p:fixed.sha(fixed.ROOT/p) for p in FILES},
           recipe=dict(epochs=100,train_epsilon=EPS,validation_epsilon=EVAL_EPS,fs=250.,samples=1000,
             bands=[list(b) for b in BANDS],mask="FFT real gain, cosine edge taper 1 Hz mu and 2 Hz beta",
             response="(left-minus-right margin at plus minus at minus)/(2 epsilon)",
             normalization="separate fixed unperturbed training margin SD; student at initialization, teacher after CE; floor 0.1",
             response_weight=WEIGHT,ordinary_kd_weight=.5,temperature=4.,warmup_epochs=5,ramp_epochs=5,
             sampling="one band per native batch, cyclic across all arms",
             perturbation_branch="model eval for dropout/BN, gradients only for receiver",
             mismatches="fixed same-class training UID derangement; swap bands within electrode"))
    if MANIFEST.exists(): check(protocol.read(MANIFEST)==d,"Manifest changed")
    elif persist: old.write_json(MANIFEST,d)
    else: raise ValueError("Missing manifest")
    return d

def folder(subject,seed):
    return ROOT/"runs"/old.DATASET/f"s{subject}_seed{seed}"

def perturb(raw,band,epsilon,sign):
    x=np.asarray(raw,dtype=np.float32)
    check(x.ndim==3 and x.shape[1:]==(22,1000),"Unexpected raw EEG shape")
    channel,lo,hi=BANDS[band]
    names=[str(v).strip().upper() for v in BNCI2014001_chn_names]
    check(len(names)==22 and names.count(channel)==1,"Invalid channel map")
    f=np.fft.rfftfreq(x.shape[-1],d=1/250.)
    edge=1. if hi==13. else 2.
    u=np.minimum(np.clip((f-lo)/edge,0,1),np.clip((hi-f)/edge,0,1))
    mask=.5-.5*np.cos(np.pi*u)
    gain=1.+sign*epsilon*mask
    check(gain.min()>0,"Nonpositive frequency gain")
    out=x.copy()
    ci=names.index(channel)
    out[:,ci,:]=np.fft.irfft(np.fft.rfft(x[:,ci,:],axis=-1)*gain,n=x.shape[-1],axis=-1).astype(np.float32)
    return out

def prep(adapter,raw):
    x=adapter.preprocess(raw)
    return torch.as_tensor(x,dtype=torch.float32)

def variants(adapter,raw,epsilon,device):
    return torch.stack([torch.stack([prep(adapter,perturb(raw,b,epsilon,sgn)).to(device)
                                     for sgn in (1,-1)]) for b in range(4)])

def effective_sizes(base,pert):
    check(torch.isfinite(base).all().item() and torch.isfinite(pert).all().item(),"Nonfinite input")
    den=base.flatten(1).norm(dim=1).clamp_min(1e-8)
    ans=[]
    for b in range(4):
        d=(pert[b,0]-pert[b,1]).flatten(1).norm(dim=1)/den
        v=float(d.mean())
        check(math.isfinite(v) and v>1e-6,"Perturbation removed by preprocessing")
        ans.append(v)
    return ans

def evaluate(adapter,net,x,batch):
    net.eval()
    with torch.no_grad():
        return torch.cat([adapter.forward(net,a)[1] for a in x.split(batch)])

def margin(z):
    return z[...,0]-z[...,1]

def response(adapter,net,pert,epsilon,batch):
    net.eval()
    values=[]
    with torch.no_grad():
        for b in range(4):
            plus=evaluate(adapter,net,pert[b,0],batch)
            minus=evaluate(adapter,net,pert[b,1],batch)
            values.append((margin(plus)-margin(minus))/(2*epsilon))
    out=torch.stack(values,dim=1)
    check(torch.isfinite(out).all().item(),"Nonfinite response")
    return out.detach()

def train_teacher(frozen,subject,seed,inputs,orders,device):
    start=old.build_student(frozen,"ifnet",subject,seed,inputs["split"],device)
    adapter,net,rng,x,v,init=start
    cfg=old.opt_config(old.entry(frozen,"neurogpt","ifnet")["student"])
    y=torch.as_tensor(inputs["split"]["y_cal"],dtype=torch.long,device=device)
    opt=old.optimizer(net,cfg)
    started=time.monotonic()
    for ep,order in enumerate(orders):
        net.train()
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)): z=adapter.forward(net,x[idx])[1]
            F.cross_entropy(z,y[idx],label_smoothing=cfg["label_smoothing"]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip_grad_norm"],error_if_nonfinite=True)
            opt.step()
        old.old.cross.cosine(opt,ep+1,100)
    net.eval()
    train_logits=evaluate(adapter,net,x,cfg["batch_size"])
    val_logits=evaluate(adapter,net,v,cfg["batch_size"])
    scale=max(float(margin(train_logits).std(unbiased=False)),SCALE_FLOOR)
    net.requires_grad_(False)
    return adapter,net,x,v,train_logits.detach(),val_logits.detach(),scale,dict(
        initial_model_sha256=init["initial_model_sha256"],stream_end=old.stream_digest(rng),
        optimizer=cfg,train_seconds=time.monotonic()-started,scale=scale)

def student_start(frozen,subject,seed,inputs,device):
    ref=old.teacher_ref(frozen,"neurogpt",subject,seed)
    adapter,net,rng,init=replay.build("neurogpt",old.DATASET,inputs["split"],2,seed,device,ref,frozen["protocol"])
    x,v,prep=fixed.prepare_input("neurogpt",old.DATASET,inputs["split"],adapter)
    return adapter,net,rng,x.to(device),v.to(device),init

def initial_scale(adapter,net,x,batch):
    tmp=copy.deepcopy(net)
    z=evaluate(adapter,tmp,x,batch)
    value=max(float(margin(z).std(unbiased=False)),SCALE_FLOOR)
    del tmp
    return value

def derangement(y,seed):
    rng=np.random.default_rng(seed+301027)
    p=np.arange(len(y))
    for c in np.unique(y):
        ids=np.flatnonzero(y==c)
        check(len(ids)>1,"Class too small for within-class control")
        shuffled=rng.permutation(ids)
        p[shuffled]=np.roll(shuffled,1)
    check(np.all(p!=np.arange(len(y))) and np.array_equal(y,y[p]),"Invalid derangement")
    return p

def fit(arm,base,cfg,orders,y,teacher_logits,teacher_response,teacher_scale,student_scale,
        pert,perm,device):
    adapter,original,orig_rng,x,v,init=base
    net,rng=copy.deepcopy(original),copy.deepcopy(orig_rng)
    opt=old.optimizer(net,cfg)
    kd=DirectFCKDLoss(temperature=4.,use_entropy_gate=False)
    tp=teacher_response/teacher_scale
    p=torch.as_tensor(perm,dtype=torch.long,device=device)
    band_step=0
    grad_norm=None
    started=time.monotonic()
    for ep,order in enumerate(orders):
        net.train()
        lam=effective_kd_weight(ep+1,1.,5,5)
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)): main=adapter.forward(net,x[idx])[1]
            loss=F.cross_entropy(main,y[idx],label_smoothing=cfg["label_smoothing"])
            extra=None
            b=band_step%4
            band_step+=1
            if lam and arm=="ordinary_kd":
                extra=.5*kd(main,teacher_logits[idx])[0]
            elif lam and arm in ("aug_ce","matched","within_class","swapped_band"):
                net.eval()
                plus=adapter.forward(net,pert[b,0,idx])[1]
                minus=adapter.forward(net,pert[b,1,idx])[1]
                net.train()
                if arm=="aug_ce":
                    extra=WEIGHT*.5*(F.cross_entropy(plus,y[idx],label_smoothing=cfg["label_smoothing"])+
                                    F.cross_entropy(minus,y[idx],label_smoothing=cfg["label_smoothing"]))
                else:
                    r=(margin(plus)-margin(minus))/(2*EPS*student_scale)
                    if arm=="matched": target=tp[idx,b]
                    elif arm=="within_class": target=tp[p[idx],b]
                    else: target=tp[idx,(b+2)%4]
                    extra=WEIGHT*F.mse_loss(r,target)
                if grad_norm is None:
                    ps=[q for q in net.parameters() if q.requires_grad]
                    gs=torch.autograd.grad(extra,ps,retain_graph=True,allow_unused=True)
                    norms=[g.detach().norm() for g in gs if g is not None]
                    grad_norm=float(torch.stack(norms).norm()) if norms else 0.
                    check(math.isfinite(grad_norm) and grad_norm>0,"No auxiliary gradient")
                    del gs,norms
            if extra is not None: loss=loss+lam*extra
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip_grad_norm"],error_if_nonfinite=True)
            opt.step()
        old.old.cross.cosine(opt,ep+1,100)
    torch.cuda.synchronize(device)
    trace=dict(initial_model_sha256=init["initial_model_sha256"],stream_end=old.stream_digest(rng),
               optimizer=cfg,aux_gradient_norm=grad_norm,train_seconds=time.monotonic()-started)
    return net,trace

def run(subject,seed,gpu):
    device=_setup_device(gpu)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    manifest()
    frozen=glob.load_frozen()
    inputs=old.inner_split(frozen,subject,seed)
    orders,order_sha=old.make_orders(inputs,seed,frozen,device)
    pth=folder(subject,seed);pth.mkdir(parents=True,exist_ok=True)
    with (pth/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if glob.completed(pth,("evaluation.json","predictions.npz")): return
        ta,tn,tx,tv,tlog,tvlog,tscale,ttrace=train_teacher(frozen,subject,seed,inputs,orders,device)
        base=student_start(frozen,subject,seed,inputs,device)
        sa,sn,srng,sx,sv,sinit=base
        cfg=old.opt_config(old.entry(frozen,"neurogpt","ifnet")["teacher"])
        sscale=initial_scale(sa,sn,sx,cfg["batch_size"])
        raw=inputs["split"]
        ttr=variants(ta,raw["x_cal_raw"],EPS,device)
        str_=variants(sa,raw["x_cal_raw"],EPS,device)
        tva=variants(ta,raw["x_test_raw"],EVAL_EPS,device)
        sva=variants(sa,raw["x_test_raw"],EVAL_EPS,device)
        eff=dict(teacher_train=effective_sizes(tx,ttr),student_train=effective_sizes(sx,str_),
                 teacher_val=effective_sizes(tv,tva),student_val=effective_sizes(sv,sva))
        tr= response(ta,tn,ttr,EPS,ttrace["optimizer"]["batch_size"])
        vr= response(ta,tn,tva,EVAL_EPS,ttrace["optimizer"]["batch_size"])
        y=torch.as_tensor(raw["y_cal"],dtype=torch.long,device=device)
        perm=derangement(raw["y_cal"],seed)
        arr=dict(y=np.asarray(raw["y_test"]),uids=np.asarray(inputs["val_uids"],dtype=str),
                 teacher_logits=tvlog.cpu().numpy(),teacher_response=(vr/tscale).cpu().numpy())
        records={}
        for arm in ARMS:
            net,trace=fit(arm,base,cfg,orders,y,tlog, tr,tscale,sscale,str_,perm,device)
            logits=evaluate(sa,net,sv,cfg["batch_size"])
            resp=response(sa,net,sva,EVAL_EPS,cfg["batch_size"])/sscale
            arr[arm+"_logits"]=logits.cpu().numpy()
            arr[arm+"_response"]=resp.cpu().numpy()
            records[arm]=trace
            del net
            torch.cuda.empty_cache()
        check(len({r["stream_end"] for r in records.values()})==1,"Native RNG stream changed across arms")
        check(records["native_ce"]["initial_model_sha256"]==sinit["initial_model_sha256"],"Initialization mismatch")
        ref=old.group_dir("neurogpt",subject,seed)
        check(glob.completed(ref,("evaluation.json","predictions.npz")),"Missing historical IFNet CE")
        with np.load(ref/"predictions.npz",allow_pickle=False) as z:
            check(z["uids"].astype(str).tolist()==inputs["val_uids"],"IFNet UID mismatch")
            te=float(np.max(np.abs(arr["teacher_logits"]-z["ifnet_A_native_native"])))
            check(te<1e-5,"IFNet native CE mismatch")
        fp=require_external_output(RESULTS_ROOT/"bidir/mi_discriminative_complementarity_001_3seed_v1")/"features"/old.DATASET/f"s{subject}_seed{seed}"
        with np.load(fp/"neurogpt.npz",allow_pickle=False) as z:
            check(z["val_uids"].astype(str).tolist()==inputs["val_uids"],"NeuroGPT UID mismatch")
            se=float(np.max(np.abs(arr["native_ce_logits"]-z["val_main_logits"])))
            check(se<1e-5,f"NeuroGPT native CE mismatch: {se}")
        old.save_npz(pth/"predictions.npz",**arr)
        old.write_json(pth/"evaluation.json",dict(scope="inner_validation",subject=subject,seed=seed,
          manifest_sha256=fixed.sha(MANIFEST),train_uid_sha256=inputs["train_uid_sha256"],
          val_uid_sha256=inputs["val_uid_sha256"],order_sha256=order_sha,teacher=ttrace,student_scale=sscale,
          effective_perturbation=eff,teacher_ce_max_error=te,student_ce_max_error=se,
          permutation_sha256=fixed.array_sha(perm),arms=records))
        glob.complete(pth,("evaluation.json","predictions.npz"))
    print("completed",subject,seed,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--subject",type=int,choices=range(1,10),required=True)
    p.add_argument("--seed",type=int,choices=old.SEEDS,required=True)
    p.add_argument("--gpu",type=int,required=True)
    a=p.parse_args()
    run(a.subject,a.seed,a.gpu)
if __name__=="__main__": main()

