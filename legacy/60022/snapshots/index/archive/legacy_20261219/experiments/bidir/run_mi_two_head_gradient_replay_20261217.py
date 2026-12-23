"""Exact training-path replay for gradient snapshots, after formal queue completes."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse,copy,csv,fcntl,json,time
import numpy as np
import torch
from torch.nn import functional as F
from experiments.bidir.run_mi_two_head_backbone_20261217 import ROOT,old,glob,fixed,phys,rel,target,head_init,grad_audit,_setup_device
def main(gpu):
    device=_setup_device(gpu);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    sub,seed=1,666;frozen=glob.load_frozen();inp=old.inner_split(frozen,sub,seed)
    orders,_=old.make_orders(inp,seed,frozen,device);t,_,_,_=target(sub,seed,inp,device)
    labels=torch.as_tensor(inp["split"]["y_cal"],dtype=torch.long,device=device);rows=[]
    with np.load(ROOT/f"s{sub}_seed{seed}"/"predictions.npz",allow_pickle=False) as z:ref={k:z[k].copy() for k in z.files}
    for arch in old.STUDENTS:
      start=old.build_student(frozen,arch,sub,seed,inp["split"],device)
      with np.load(phys.FEATURES/f"s{sub}_seed{seed}"/f"{arch}.npz",allow_pickle=False) as z:dim=z["train_features"].shape[1]
      cfg=old.opt_config(old.entry(frozen,"neurogpt",arch)["student"])
      for group in ("T","T_CE"):
        adapter,original,original_rng,x,v,init=start
        net,rng=copy.deepcopy(original),copy.deepcopy(original_rng);opt=old.optimizer(net,cfg)
        sig,lab=head_init(dim,seed+20261217,device)
        sopt=torch.optim.AdamW(list(sig.parameters())+list(lab.parameters()),lr=.001,weight_decay=.01)
        cap=rel.NativeFeatures(net,arch)
        try:
          for ep,order in enumerate(orders):
            net.train();lam=.1*min(1.,max(0.,(ep+1-5)/5))
            for bi,idx in enumerate(order.split(cfg["batch_size"])):
              opt.zero_grad(set_to_none=True);sopt.zero_grad(set_to_none=True)
              with rng.use(len(idx)):logits=adapter.forward(net,x[idx])[1]
              feat=cap.take(len(idx));ce=F.cross_entropy(logits,labels[idx],label_smoothing=cfg["label_smoothing"])
              loss=ce
              if lam:
                pred=sig(feat);mse=F.mse_loss(pred,t[idx]);lce=F.cross_entropy(lab(pred),labels[idx])
                aux=mse if group=="T" else mse+.1*lce
                if ep+1 in (10,50,100) and bi==0:
                    rows.append(dict(student=arch,group=group,epoch=ep+1,batch=bi,**grad_audit(ce,lam*aux,net,sig,arch)))
                loss=ce+lam*aux
              loss.backward()
              torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip_grad_norm"],error_if_nonfinite=True)
              if lam:torch.nn.utils.clip_grad_norm_(list(sig.parameters())+list(lab.parameters()),cfg["clip_grad_norm"],error_if_nonfinite=True)
              opt.step()
              if lam:sopt.step()
            old.old.cross.cosine(opt,ep+1,100)
          torch.cuda.synchronize(device);net.eval();sig.eval()
          ls=[];ss=[]
          with torch.no_grad():
            for chunk in v.split(cfg["batch_size"]):
                ls.append(adapter.forward(net,chunk)[1].cpu());ss.append(sig(cap.take(len(chunk))).cpu())
          for kind,arr in (("logits",torch.cat(ls).numpy()),("signal",torch.cat(ss).numpy())):
            np.testing.assert_allclose(arr,ref[arch+"_"+group+"_"+kind],rtol=0,atol=1e-5)
          print("REPLAY_MATCH",arch,group,flush=True)
        finally:cap.close()
    out=ROOT/"gradient_replay";out.mkdir(exist_ok=True)
    with (out/"snapshots.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/"audit.json").write_text(json.dumps(dict(scope="s1_seed666 T/T_CE, first minibatch at epochs 10,50,100",verified="all native logits and signal outputs match formal runs within 1e-5",snapshots=len(rows)),indent=2)+"\n")
    print("REPLAY_COMPLETE",len(rows),flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--gpu",type=int,required=True);a=ap.parse_args();main(a.gpu)

