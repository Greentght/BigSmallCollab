"""First-step signal-gradient and frozen-evaluation audit."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS"):os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse,copy,json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from experiments.bidir import run_mi_pretrained_structure_20261216 as m
from experiments.bidir.run_wcc_final import _setup_device
def main(gpu):
    dev=_setup_device(gpu);frozen=m.glob.load_frozen();inp=m.inputs(1,666)
    orders,_=m.old.make_orders(inp,666,frozen,dev)
    rows=[m.phys.measure(r[[7,9,11],:1000]) for r in inp["split"]["x_cal_raw"]]
    arrays=[]
    for k in ("P","R","J"):
        a=np.stack([r[k] for r in rows]);arrays.append((a-a.mean(0))/a.std(0))
    target=torch.as_tensor(np.concatenate(arrays,axis=1),dtype=torch.float32,device=dev)
    results=[]
    for model in m.MODELS:
        ref=m.old.teacher_ref(frozen,model,1,666)
        adapter,net,rng,init=m.replay.build(model,m.old.DATASET,inp["split"],2,666,dev,ref,frozen["protocol"])
        source=m.audit(net,model)
        x,v,_=m.old.prepare_teacher_input(model,m.old.DATASET,inp["split"],adapter);x=x.to(dev);v=v.to(dev)
        cfg=m.old.opt_config(m.old.entry(frozen,model,"ifnet")["teacher"])
        net.eval();before=m.fixed.state_hash(net)
        m.extract(net,model,x,int(cfg["batch_size"]));m.extract(net,model,v,int(cfg["batch_size"]))
        after=m.fixed.state_hash(net);assert before==after
        with torch.random.fork_rng(devices=[gpu]):
            torch.manual_seed(666+20261216)
            head=nn.Linear(dict(cbramod=17600,neurogpt=2160,mirepnet=256)[model],21).to(dev)
        opt=m.old.optimizer(net,cfg);opt.add_param_group(dict(params=head.parameters(),lr=.001,base_lr=.001))
        encoder=net.backbone if model=="cbramod" else net.encoder if model=="neurogpt" else nn.ModuleList([net.embedding,net.transformer])
        orig=[p.detach().clone() for p in encoder.parameters()]
        net.train();torch.manual_seed(666+20261217)
        idx=orders[0][:int(cfg["batch_size"])];opt.zero_grad(set_to_none=True)
        pred=head(m.endpoint(net,model,x[idx]))
        loss=sum(F.mse_loss(pred[:,lo:hi],target[idx,lo:hi]) for lo,hi in ((0,6),(6,9),(9,21)))/3
        loss.backward()
        gn=sum(float(p.grad.detach().square().sum()) for p in encoder.parameters() if p.grad is not None)**.5
        assert np.isfinite(gn) and gn>0
        torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip_grad_norm"],error_if_nonfinite=True)
        torch.nn.utils.clip_grad_norm_(head.parameters(),cfg["clip_grad_norm"],error_if_nonfinite=True)
        opt.step()
        delta=sum(float((p.detach()-q).square().sum()) for p,q in zip(encoder.parameters(),orig))**.5
        assert np.isfinite(delta) and delta>0
        results.append(dict(model=model,eval_state_unchanged=before==after,encoder_gradient_l2=gn,encoder_update_l2=delta,
                            loss=float(loss.detach()),checkpoint=source["checkpoint"],sha256=source["sha256"]))
        del net,head,opt,orig,encoder;torch.cuda.empty_cache()
    m.write(m.ROOT/"gradient_audit_s1_seed666.json",results)
    print("GRADIENT_AUDIT_PASS",results,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--gpu",type=int,required=True);main(p.parse_args().gpu)

