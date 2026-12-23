"""Raw/pretrained and signal-only adaptation controls for BNCI2014001."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"): os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse,csv,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from experiments.bidir import run_mi_discriminative_complementarity_001 as prior
from experiments.bidir import mi_structure_probes_20261216 as phys
from experiments.bidir import ce_rng_replay as replay, fixed_fewshot as fixed
from experiments.bidir import wcc_five_arm_001 as old, run_wcc_global_controls_001 as glob
from experiments.bidir.run_wcc_final import _setup_device
ROOT=Path("/data1/llx/BigSmallcollab/results/bidir/mi_pretrained_structure_20261216")
MODELS=("cbramod","neurogpt","mirepnet")
def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+".tmp");tmp.write_text(json.dumps(obj,indent=2,default=str));os.replace(tmp,p)
def sha(p):return phys.sha(p)
def inputs(sub,seed):
    with np.load(phys.FEATURES/f"s{sub}_seed{seed}"/"cbramod.npz",allow_pickle=False) as z:
        tu=z["train_uids"].astype(str).tolist();vu=z["val_uids"].astype(str).tolist()
        y=z["train_y"].astype(int);v=z["val_y"].astype(int)
    assert len(tu)==29 and len(vu)==14 and not set(tu)&set(vu)
    assert sha(phys.WHITE)=="ec5c5135b93b40fe9cac427a20b498be1d890767300e0de018b6872f65d4e4b7"
    with phys.WHITE.open() as f: white={r["uid"]:r for r in csv.DictReader(f)}
    mmap=np.load(phys.SOURCE,mmap_mode="r",allow_pickle=False)
    def get(u):
        r=white[u]; a=np.array(mmap[int(r["array_row"]),:,:1001],copy=True)
        assert phys.arrsha(a)==r["waveform_sha256"]
        return a[:,:1000]
    train=np.stack([get(u) for u in tu]);val=np.stack([get(u) for u in vu])
    split=dict(x_cal_raw=train,x_test_raw=val,y_cal=y,y_test=v)
    return dict(split=split,train_uids=tu,val_uids=vu,train_uid_sha256=fixed.uid_hash(tu),val_uid_sha256=fixed.uid_hash(vu))
def endpoint(net,model,x):
    if model=="cbramod": return net.backbone(x).flatten(1)
    if model=="mirepnet": return net.transformer(net.embedding(x)).mean(dim=1)
    if model=="neurogpt":
        if net.fixed_channel_matrix is not None: x=torch.einsum("oc,bct->bot",net.fixed_channel_matrix,x)
        else: x=net.channel_projection(x)
        b=x.shape[0];chunks=x.reshape(b,22,net.chunks,net.chunk_samples).permute(0,2,1,3)
        return net.encoder(chunks.reshape(b*net.chunks,22,net.chunk_samples)).reshape(b,-1)
    raise ValueError(model)
def audit(net,model):
    import config
    path=Path(config.weight_path(model))
    ck=torch.load(path,map_location="cpu")
    if model=="neurogpt":
        ck,_=__import__("models.neurogpt.neurogpt",fromlist=["_checkpoint_state"])._checkpoint_state(ck)
        target=net.encoder.state_dict()
    elif model=="cbramod": target=net.backbone.state_dict()
    else: target={k:v for k,v in net.state_dict().items() if k.startswith(("embedding.","transformer."))}
    missing=[k for k,v in target.items() if k not in ck or ck[k].shape!=v.shape or not torch.equal(ck[k].cpu(),v.cpu())]
    assert not missing,(model,missing[:20])
    out=dict(checkpoint=str(path),sha256=sha(path),encoder_tensors_verified=len(target),unmatched=missing,
             excluded="task heads and removed pretraining output projections",endpoint=model)
    if model=="neurogpt":
        matrix=Path("/data1/llx/pre_weight/neurogpt/tMatrix_value.npy");out.update(channel_matrix=str(matrix),channel_matrix_sha256=sha(matrix))
    return out
def extract(net,model,x,batch):
    net.eval()
    with torch.no_grad(): return torch.cat([endpoint(net,model,c).cpu() for c in x.split(batch)]).numpy()
def direct_metrics(y,truth,pred):
    return phys.scores(y,truth,pred)
def run(sub,seed,gpu):
    device=_setup_device(gpu);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    t0=time.monotonic();frozen=glob.load_frozen(); inp=inputs(sub,seed)
    orders,order_sha=old.make_orders(inp,seed,frozen,device)
    out=ROOT/f"s{sub}_seed{seed}";out.mkdir(parents=True,exist_ok=True)
    for model in MODELS:
        marker=out/(model+".json")
        if marker.exists():
            rec=json.loads(marker.read_text());assert sha(out/(model+".npz"))==rec["feature_sha256"];continue
        t=time.monotonic()
        ref=old.teacher_ref(frozen,model,sub,seed)
        adapter,net,rng,init=replay.build(model,old.DATASET,inp["split"],2,seed,device,ref,frozen["protocol"])
        # Verify encoder values against the official checkpoint before training.
        provenance=audit(net,model)
        x,v,prep=old.prepare_teacher_input(model,old.DATASET,inp["split"],adapter);x=x.to(device);v=v.to(device);net.to(device)
        cfg=old.opt_config(old.entry(frozen,model,"ifnet")["teacher"])
        batch=int(cfg["batch_size"])
        a=extract(net,model,x,batch);b=extract(net,model,v,batch)
        assert a.shape[1]==dict(cbramod=17600,neurogpt=2160,mirepnet=256)[model]
        # Physical targets are standardized using only this fold's 29 training trials.
        def signal(raw):
            rows=[phys.measure(r[[7,9,11],:1000]) for r in raw]
            return {k:np.stack([r[k] for r in rows]) for k in ("P","R","J")}
        tr=signal(inp["split"]["x_cal_raw"]);va=signal(inp["split"]["x_test_raw"])
        mu={k:tr[k].mean(axis=0) for k in tr};sd={k:tr[k].std(axis=0) for k in tr}
        assert all(np.all(sd[k]>1e-12) for k in tr)
        tr={k:(tr[k]-mu[k])/sd[k] for k in tr};va={k:(va[k]-mu[k])/sd[k] for k in va}
        target=torch.as_tensor(np.concatenate([tr[k] for k in ("P","R","J")],axis=1),dtype=torch.float32,device=device)
        with torch.random.fork_rng(devices=[gpu]):
            torch.manual_seed(seed+20261216)
            head=nn.Linear(a.shape[1],21).to(device)
        opt=old.optimizer(net,cfg);opt.add_param_group(dict(params=head.parameters(),lr=1e-3,base_lr=1e-3))
        torch.manual_seed(seed+20261217)
        losses=[]
        for ep,order in enumerate(orders):
            net.train();head.train();total=0.
            for idx in order.split(batch):
                opt.zero_grad(set_to_none=True)
                pred=head(endpoint(net,model,x[idx]))
                loss=sum(F.mse_loss(pred[:,lo:hi],target[idx,lo:hi]) for lo,hi in ((0,6),(6,9),(9,21)))/3
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip_grad_norm"],error_if_nonfinite=True)
                torch.nn.utils.clip_grad_norm_(head.parameters(),cfg["clip_grad_norm"],error_if_nonfinite=True)
                opt.step();total+=float(loss.detach())*len(idx)
            losses.append(total/len(x));old.old.cross.cosine(opt,ep+1,100)
        d=extract(net,model,x,batch);e=extract(net,model,v,batch)
        net.eval();head.eval()
        with torch.no_grad(): direct=torch.cat([head(endpoint(net,model,c)) for c in v.split(batch)]).cpu().numpy()
        dm={}
        for k,lo,hi in (("P",0,6),("R",6,9),("J",9,21)):
            dm[k]=direct_metrics(inp["split"]["y_test"],va[k],direct[:,lo:hi])
        arrays=dict(A_train=a,A_val=b,D_train=d,D_val=e,train_y=inp["split"]["y_cal"],val_y=inp["split"]["y_test"],
                    train_uids=np.asarray(inp["train_uids"]),val_uids=np.asarray(inp["val_uids"]))
        # B equals C for CBraMod/MIRepNet; NeuroGPT needs exact CE replay.
        if model=="neurogpt":
            del opt,head,net
            original=prior.extract
            def capture(adapter,network,arch,xx,yy,uids,batch,device,head=None,alpha=None):
                got=[]
                h=network.encoder.register_forward_hook(lambda mod,args,out:got.append(out.detach().reshape(-1,2160).cpu()))
                try: result=original(adapter,network,arch,xx,yy,uids,batch,device,head,alpha)
                finally: h.remove()
                result["encoder_features"]=torch.cat(got).numpy()
                return result
            prior.extract=capture
            try: packed,record=prior.teacher(frozen,model,sub,seed,inp,orders,order_sha,device)
            finally: prior.extract=original
            with np.load(phys.FEATURES/f"s{sub}_seed{seed}"/(model+".npz"),allow_pickle=False) as z:
                for split in ("train","val"):
                    for field in ("features","main_logits"):
                        key=split+"_"+field
                        np.testing.assert_allclose(packed[key],z[key],rtol=0,atol=1e-5)
                    arrays["B_"+split]=packed[split+"_encoder_features"]
            provenance["B_replay_max_window_error"]=record["max_window_abs_error"]
        else:
            with np.load(phys.FEATURES/f"s{sub}_seed{seed}"/(model+".npz"),allow_pickle=False) as z:
                arrays.update(B_train=z["train_features"],B_val=z["val_features"])
        path=out/(model+".npz");np.savez(path,**arrays)
        rec=dict(subject=sub,seed=seed,model=model,source=provenance,initialization=init,preprocessing=prep,
                 optimizer=cfg,head_lr=1e-3,epochs=100,loss="equal mean P/R/J MSE only",loss_train=losses,
                 direct_head=dm,train_uid_sha256=inp["train_uid_sha256"],val_uid_sha256=inp["val_uid_sha256"],
                 order_sha256=order_sha,feature_sha256=sha(path),seconds=time.monotonic()-t,
                 B="native CE adapted, encoder endpoint",D="signal-only adapted, encoder endpoint")
        write(marker,rec);print("DONE",sub,seed,model,rec["seconds"],flush=True)
        if model!="neurogpt": del opt,head,net
        torch.cuda.empty_cache()
    print("FOLD_DONE",sub,seed,time.monotonic()-t0,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--subject",type=int,required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--gpu",type=int,required=True)
    a=p.parse_args();run(a.subject,a.seed,a.gpu)

