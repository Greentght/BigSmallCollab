"""Native student CE with trainable shared-backbone signal heads."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse,copy,csv,fcntl,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from experiments.bidir import wcc_five_arm_001 as old,run_wcc_global_controls_001 as glob
from experiments.bidir import fixed_fewshot as fixed,mi_structure_probes_20261216 as phys
from experiments.bidir import run_mi_within_class_relations_001 as rel
from experiments.bidir.run_wcc_final import _setup_device
ROOT=phys.BASE/"mi_two_head_backbone_20261217"
GROUPS=("A","T","T_CE","Y")
SEEDS=(666,667,668)
def check(ok,msg):
    if not ok:raise ValueError(msg)
def target(sub,seed,inp,device):
    path=phys.BASE/"mi_pretrained_structure_20261216"/f"s{sub}_seed{seed}"/"mirepnet.npz"
    meta=json.loads(path.with_suffix(".json").read_text())
    check(phys.sha(path)==meta["feature_sha256"],"Teacher feature hash")
    with np.load(path,allow_pickle=False) as z:
        for split in ("train","val"):
            check(z[split+"_uids"].astype(str).tolist()==inp[split+"_uids"],"Teacher UID mismatch")
            np.testing.assert_array_equal(z[split+"_y"],inp["split"]["y_cal" if split=="train" else "y_test"])
        x=z["A_train"].astype(float);v=z["A_val"].astype(float)
    check(phys.sha(phys.WHITE)=="ec5c5135b93b40fe9cac427a20b498be1d890767300e0de018b6872f65d4e4b7","Whitelist hash")
    with phys.WHITE.open() as f:white={r["uid"]:r for r in csv.DictReader(f)}
    mm=np.load(phys.SOURCE,mmap_mode="r",allow_pickle=False)
    def get(uid,raw):
        row=white[uid];a=np.array(mm[int(row["array_row"]),:,:1001],copy=True)
        check(phys.arrsha(a)==row["waveform_sha256"],"Waveform hash")
        np.testing.assert_array_equal(a[:,:1000],raw)
        return phys.measure(a[[7,9,11],:1000])["J"]
    jt=np.stack([get(u,r) for u,r in zip(inp["train_uids"],inp["split"]["x_cal_raw"])])
    jv=np.stack([get(u,r) for u,r in zip(inp["val_uids"],inp["split"]["x_test_raw"])])
    mu=jt.mean(0);sd=jt.std(0);check(np.all(sd>1e-12),"Constant J")
    jt=(jt-mu)/sd;jv=(jv-mu)/sd
    t=phys.loo(x,jt);tv=phys.predict(x,v,jt)
    info=dict(source=str(path),sha256=phys.sha(path),target_sha256=fixed.array_sha(t),
              target_rule="frozen MIRepNet ridge lambda=1, each training prediction excludes its row; J scaled on 29 training rows",
              train_uid_sha256=inp["train_uid_sha256"],val_uid_sha256=inp["val_uid_sha256"])
    return torch.tensor(t,dtype=torch.float32,device=device),tv,jv,info
def head_init(dim,seed,device):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        signal=nn.Linear(dim,12)
        nn.init.normal_(signal.weight,std=.01/np.sqrt(dim));nn.init.zeros_(signal.bias)
        label=nn.Linear(12,2)
    return signal.to(device),label.to(device)
def norm(grads):
    return float(torch.sqrt(sum((g.detach().double().square().sum() for g in grads if g is not None),torch.tensor(0.,device=next(g.device for g in grads if g is not None),dtype=torch.float64)))) if any(g is not None for g in grads) else 0.
def grad_audit(ce,aux,net,signal,arch):
    layer=getattr(net,rel.NativeFeatures.NAMES[arch])
    cp=list(layer.parameters());ids={id(p) for p in cp}
    bp=[p for p in net.parameters() if p.requires_grad and id(p) not in ids]
    sp=list(signal.parameters())
    gm=torch.autograd.grad(ce,bp,retain_graph=True,allow_unused=True)
    ga=torch.autograd.grad(aux,bp,retain_graph=True,allow_unused=True)
    gc=torch.autograd.grad(aux,cp,retain_graph=True,allow_unused=True)
    gs=torch.autograd.grad(ce,sp,retain_graph=True,allow_unused=True)
    a,b=norm(gm),norm(ga)
    check(a>0 and b>0 and all(g is None for g in gc) and all(g is None for g in gs),"Gradient routing failed")
    return dict(main_backbone_norm=a,aux_backbone_norm=b,weighted_aux_to_main_ratio=b/a,
                aux_to_native_head=False,main_to_signal_head=False)
def train(arch,group,seed,start,orders,cfg,y,t,device,dim,do_audit):
    adapter,original,original_rng,x,v,init=start
    net,rng=copy.deepcopy(original),copy.deepcopy(original_rng)
    opt=old.optimizer(net,cfg)
    sig,lab=head_init(dim,seed+20261217,device)
    sopt=torch.optim.AdamW(list(sig.parameters())+list(lab.parameters()),lr=1e-3,weight_decay=.01)
    cap=rel.NativeFeatures(net,arch)
    warmhash=None;gradient=None;updates=0;started=time.monotonic();losses=[]
    try:
      for ep,order in enumerate(orders):
        net.train();s=0.;a=0.
        lam=0. if group=="A" else .1*min(1.,max(0.,(ep+1-5)/5))
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True);sopt.zero_grad(set_to_none=True)
            with rng.use(len(idx)): logits=adapter.forward(net,x[idx])[1]
            feat=cap.take(len(idx))
            ce=F.cross_entropy(logits,y[idx],label_smoothing=cfg["label_smoothing"])
            loss=ce;aux=None
            if lam:
                pred=sig(feat)
                mse=F.mse_loss(pred,t[idx])
                lce=F.cross_entropy(lab(pred),y[idx])
                aux=mse if group=="T" else mse+.1*lce if group=="T_CE" else .1*lce
                if do_audit and gradient is None:gradient=grad_audit(ce,lam*aux,net,sig,arch)
                loss=ce+lam*aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip_grad_norm"],error_if_nonfinite=True)
            if lam:torch.nn.utils.clip_grad_norm_(list(sig.parameters())+list(lab.parameters()),cfg["clip_grad_norm"],error_if_nonfinite=True)
            opt.step()
            if lam:sopt.step()
            updates+=1;s+=float(ce.detach())*len(idx)
            if aux is not None:a+=float(aux.detach())*len(idx)
        old.old.cross.cosine(opt,ep+1,100)
        if ep==4:warmhash=fixed.state_hash(net)
        losses.append((s/len(x),a/len(x)))
      torch.cuda.synchronize(device);net.eval();sig.eval();lab.eval()
      logits=[];signals=[]
      with torch.no_grad():
        for chunk in v.split(cfg["batch_size"]):
            out=adapter.forward(net,chunk)[1];feat=cap.take(len(chunk))
            logits.append(out.cpu());signals.append(sig(feat).cpu())
      logits=torch.cat(logits).numpy();signals=torch.cat(signals).numpy()
      check(np.isfinite(logits).all() and np.isfinite(signals).all(),"Nonfinite output")
      # Removing the signal hook cannot change the original classification output.
      cap.close()
      with torch.no_grad():
        plain=torch.cat([adapter.forward(net,c)[1].cpu() for c in v.split(cfg["batch_size"])]).numpy()
        np.testing.assert_allclose(plain,logits,rtol=0,atol=1e-6)
      trace=dict(initial_model_sha256=init["initial_model_sha256"],train_sha=init["train_sha"],val_sha=init["val_sha"],
                 stream_end=old.stream_digest(rng),warm_state_sha256=warmhash,updates=updates,
                 train_seconds=time.monotonic()-started,gradient=gradient,losses=losses)
      return logits,signals,trace
    finally:cap.close()
def run(sub,seed,gpu,pilot=False):
    device=_setup_device(gpu);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    frozen=glob.load_frozen();inp=old.inner_split(frozen,sub,seed)
    orders,order_sha=old.make_orders(inp,seed,frozen,device)
    t,tv,jv,source=target(sub,seed,inp,device)
    labels=torch.as_tensor(inp["split"]["y_cal"],dtype=torch.long,device=device)
    v=inp["split"]["y_test"];out=ROOT/f"s{sub}_seed{seed}";out.mkdir(parents=True,exist_ok=True)
    with (out/"run.lock").open("a") as lock:
      fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
      if (out/"complete.json").exists():
        rec=json.loads((out/"complete.json").read_text())
        check(all(phys.sha(out/n)==h for n,h in rec.items()),"Completion hash mismatch");return
      arrays=dict(y=np.asarray(v),uids=np.asarray(inp["val_uids"],dtype=str));records={}
      for arch in old.STUDENTS:
        start=old.build_student(frozen,arch,sub,seed,inp["split"],device)
        cfg=old.opt_config(old.entry(frozen,"neurogpt",arch)["student"])
        native=old.native_dir(arch,sub,seed)
        check(old.valid_result(native,old.native_identity(frozen,arch,sub,seed,inp,start,order_sha)),"Native reference identity")
        ref=json.loads((native/"evaluation.json").read_text())
        with np.load(native/"predictions.npz",allow_pickle=False) as z:
            np.testing.assert_array_equal(z["y"],v);np.testing.assert_array_equal(z["uids"].astype(str),inp["val_uids"])
            expected=z["output"].copy()
        with np.load(phys.FEATURES/f"s{sub}_seed{seed}"/f"{arch}.npz",allow_pickle=False) as z:
            np.testing.assert_array_equal(z["train_uids"].astype(str),inp["train_uids"])
            dim=z["train_features"].shape[1]
        warm=None;stream=None;records[arch]={}
        for group in GROUPS:
            logits,signal,tr=train(arch,group,seed,start,orders,cfg,labels,t,device,dim,pilot)
            if group=="A":
                np.testing.assert_allclose(logits,expected,atol=1e-5,rtol=0)
                check(np.array_equal(logits.argmax(1),expected.argmax(1)),"A class mismatch")
                check(tr["stream_end"]==ref["trace"]["stream_end"],"A RNG mismatch")
                warm=tr["warm_state_sha256"];stream=tr["stream_end"]
            else:
                check(tr["warm_state_sha256"]==warm and tr["stream_end"]==stream,"Warmup or RNG mismatch")
            arrays[arch+"_"+group+"_logits"]=logits;arrays[arch+"_"+group+"_signal"]=signal
            scores=phys.scores(v,tv,signal.astype(np.float64));truth=phys.scores(v,jv,signal.astype(np.float64))
            records[arch][group]=dict(BA=old.metric(v,logits)["balanced_accuracy_percent"],trace=tr,
                teacher_Q=scores["Q"],teacher_R2=1-float(np.sum((signal-tv)**2))/float(np.sum((tv-t.cpu().numpy().mean(0))**2)),
                true_Q=truth["Q"],true_R2=truth["R2"],teacher_MSE=float(np.mean((signal-tv)**2)))
            print("TRAINED",sub,seed,arch,group,records[arch][group]["BA"],tr["train_seconds"],flush=True)
        del start
      np.savez(out/"predictions.npz",**arrays)
      record=dict(subject=sub,seed=seed,scope="calibration inner 29/14",source=source,order_sha256=order_sha,
                  optimizer="native backbone optimizer and cosine, independent AdamW signal lr .001 wd .01, constant",
                  groups=records,loss="A native CE; T CE+.1*ramp*MSE; T_CE CE+.1*ramp*(MSE+.1*signal CE); Y CE+.1*ramp*.1*signal CE",
                  schedule="epochs 1-5 zero, 6-10 linear, then one",probe_init="linear preclassifier to 12, N(0, .01/sqrt(width)); 12 to 2 linear",
                  evaluation="native classification logits only; signal head discarded")
      (out/"audit.json").write_text(json.dumps(record,indent=2)+"\n")
      (out/"complete.json").write_text(json.dumps({n:phys.sha(out/n) for n in ("predictions.npz","audit.json")},indent=2)+"\n")
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--subject",type=int,required=True);ap.add_argument("--seed",type=int,required=True);ap.add_argument("--gpu",type=int,required=True);ap.add_argument("--pilot",action="store_true")
    a=ap.parse_args();run(a.subject,a.seed,a.gpu,a.pilot)

