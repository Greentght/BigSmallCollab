"""Frozen pretrained teacher extraction, calibration-only."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS"):os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
import argparse,csv,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from experiments.bidir import mi_structure_probes_20261216 as p
ROOT=p.BASE/"mi_frozen_pair_generalization_20261217"
def statehash(model):
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):
        a=v.detach().cpu().contiguous().numpy();h.update(k.encode());h.update(a.tobytes())
    return h.hexdigest()
def build(model,device):
    import config
    from models import get_adapter
    cfg=config.load_model_config(model,"BNCI2014001","fewshot")
    cfg.update(in_channels=22,samples=1000)
    adapter=get_adapter(model,device=device,dataset_name="BNCI2014001",**cfg)
    torch.manual_seed(20261217)
    net=adapter.build(2).to(device).eval().requires_grad_(False)
    if model=="labram":
        path=Path(config.weight_path(model));ck=torch.load(path,map_location="cpu")
        sd=ck.get("model",ck);sd={k[8:]:v for k,v in sd.items() if k.startswith("student.")}
        target={k:v for k,v in net.state_dict().items() if not k.startswith("head.")}
        missing=[k for k,v in target.items() if k not in sd or sd[k].shape!=v.shape or not torch.equal(sd[k].to(v.dtype),v.cpu())]
        # The checkpoint has bias-free qkv projections. Native fine-tuning
        # introduces q/v biases initialized to zero, equivalent at initialization.
        zero_bias=[k for k in missing if k.endswith((".attn.q_bias",".attn.v_bias"))]
        assert all(k not in sd and torch.count_nonzero(target[k]).item()==0 for k in zero_bias)
        missing=[k for k in missing if k not in zero_bias]
        norm_override=False
        if missing and all(k in ("fc_norm.weight","fc_norm.bias") for k in missing) and all(k in sd for k in ("norm.weight","norm.bias")):
            for k in ("weight","bias"):getattr(net.fc_norm,k).copy_(sd["norm."+k].to(device))
            norm_override=True
            missing=[]
        if missing:raise ValueError("Unloaded LaBraM encoder tensors "+repr(missing))
        info=dict(checkpoint=str(path),sha256=p.sha(path),encoder_tensors_verified=len(target),missing=missing,
                  norm_from_pretrain=norm_override,endpoint="forward_features all tokens, flattened including CLS; pretrained final norm",
                  random_head_excluded=True)
    else:
        from safetensors.torch import load_file
        directory=Path(config.weight_path(model));path=directory/"model.safetensors"
        sd=load_file(str(path));target=net.encoder.state_dict()
        missing=[]
        for k,v in target.items():
            candidates=[k,k.removeprefix("model."),"encoder."+k,"model.encoder."+k,"model."+k]
            matches=[q for q in candidates if q in sd and sd[q].shape==v.shape and torch.equal(sd[q].to(v.dtype),v.cpu())]
            if not matches:missing.append(k)
        if missing:raise ValueError("Unloaded Universal Brain encoder tensors "+repr(missing[:30]))
        info=dict(checkpoint=str(path),sha256=p.sha(path),config_sha256=p.sha(directory/"config.json"),
                  encoder_tensors_verified=len(target),missing=missing,endpoint="official encoder tokens, unweighted mean; attentive pool and head excluded",
                  random_head_excluded=True,backend=str(net.encoder_backend))
    return adapter,net,info
def main(model,gpu):
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    torch.cuda.set_device(gpu);device=torch.device("cuda",gpu)
    adapter,net,info=build(model,device)
    before=statehash(net)
    assert p.sha(p.WHITE)=="ec5c5135b93b40fe9cac427a20b498be1d890767300e0de018b6872f65d4e4b7"
    with p.WHITE.open() as f:white={r["uid"]:r for r in csv.DictReader(f)}
    mmap=np.load(p.SOURCE,mmap_mode="r",allow_pickle=False)
    out=ROOT/model;out.mkdir(parents=True,exist_ok=True)
    for sub in range(1,10):
        splits={}
        for seed in (666,667,668):
            with np.load(p.FEATURES/f"s{sub}_seed{seed}"/"cbramod.npz",allow_pickle=False) as z:
                splits[seed]={k:z[k].copy() for k in ("train_uids","val_uids","train_y","val_y")}
        ids=list(dict.fromkeys(u for z in splits.values() for k in ("train_uids","val_uids") for u in z[k].astype(str)))
        assert all(len(set(z["train_uids"].astype(str))|set(z["val_uids"].astype(str)))==43 for z in splits.values())
        raw=[]
        for uid in ids:
            r=white[uid];a=np.array(mmap[int(r["array_row"]),:,:1001],copy=True)
            assert p.arrsha(a)==r["waveform_sha256"]
            raw.append(a[:,:1000])
        raw=np.stack(raw);index={u:i for i,u in enumerate(ids)}
        # Filtering is independent per trial. Only scaler fitting uses train indices.
        if model=="universal_brain": filtered=adapter.preprocessor.filter_resample(raw)
        else: filtered=adapter.preprocess(raw).numpy()
        for seed,z in splits.items():
            path=out/f"s{sub}_seed{seed}.npz";meta=path.with_suffix(".json")
            if meta.exists():
                assert json.loads(meta.read_text())["feature_sha256"]==p.sha(path);continue
            ti=[index[u] for u in z["train_uids"].astype(str)];vi=[index[u] for u in z["val_uids"].astype(str)]
            assert len(ti)==29 and len(vi)==14 and not set(ti)&set(vi)
            if model=="universal_brain":
                from sklearn.preprocessing import RobustScaler
                pre=adapter.preprocessor
                pre.scaler=RobustScaler().fit(pre._time_channels(filtered[ti]))
                train=pre._scale(filtered[ti]);val=pre._scale(filtered[vi])
                prep=pre.provenance()
            else:
                train=filtered[ti];val=filtered[vi]
                prep=dict(policy="native resample 250 to 200 Hz, scale 100, 22 channels x 4 patches",input_chans=list(map(int,adapter.input_chans)))
            def extract(x):
                results=[]
                with torch.no_grad():
                    for i in range(0,len(x),4):
                        a=torch.as_tensor(x[i:i+4],dtype=torch.float32,device=device)
                        if model=="labram":
                            feat=net.forward_features(a,input_chans=adapter.input_chans,return_all_tokens=True).flatten(1)
                        else:
                            pos=net.channel_positions.unsqueeze(0).expand(len(a),-1,-1)
                            tokens=net.encoder(x=a,channel_positions=pos)
                            assert tokens.ndim==3
                            feat=tokens.mean(dim=1)
                        results.append(feat.float().cpu().numpy())
                return np.concatenate(results)
            a,b=extract(train),extract(val)
            assert np.isfinite(a).all() and np.isfinite(b).all()
            np.savez(path,train_features=a,val_features=b,**z)
            rec=dict(model=model,subject=sub,seed=seed,source=info,preprocessing=prep,dimension=a.shape[1],
                     feature_sha256=p.sha(path),frozen=True,eval=True,no_grad=True)
            meta.write_text(json.dumps(rec,indent=2,default=str))
            print("EXTRACTED",model,sub,seed,a.shape,flush=True)
    after=statehash(net);assert before==after
    (out/"state_audit.json").write_text(json.dumps(dict(before=before,after=after,unchanged=True,source=info),indent=2))
    print("EXTRACTION_COMPLETE",model,flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--model",choices=("labram","universal_brain"),required=True);ap.add_argument("--gpu",type=int,required=True)
    a=ap.parse_args();main(a.model,a.gpu)

