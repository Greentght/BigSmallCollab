"""CSP supervision and detached mutual losses for the fixed MI-001 experiment."""
import os
for _key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[_key]="1"
import json, math
import yaml
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from experiments.bidir.mi001_csp_probe import filtered, csp_targets, digest

GROUPS=("A","B","C","D","E","F")
CONFIG_PATH=Path(__file__).resolve().parents[2]/"configs/methods/mi001_csp_mutual.yaml"
CONFIG=yaml.safe_load(CONFIG_PATH.read_text())
TEMPERATURE=float(CONFIG["temperature"])
CSP_WEIGHT=float(CONFIG["csp_weight"])
EPS=float(CONFIG["gate_epsilon"])
ALPHA_MAX=float(CONFIG["alpha_max"])
WARMUP=int(CONFIG["warmup_epochs"])
RAMP=int(CONFIG["ramp_epochs"])
PREVIOUS=Path("/data1/llx/BigSmallcollab/results/bidir/mi001_csp_probe_43_101_v1/probe")

def fit_csp(train_x, train_y, sfreq=250):
    y=np.asarray(train_y).reshape(-1)
    if set(y.tolist())!={0,1}: raise ValueError("CSP requires two training classes")
    bands=filtered(train_x,sfreq)
    z,_,filters=csp_targets(bands,bands,y)
    mean=z.mean(0); sd=z.std(0)
    if np.any(sd<1e-12): raise ValueError("Constant CSP target")
    return dict(filters=filters,mean=mean,sd=sd,sfreq=float(sfreq))

def transform_csp(state,x):
    bands=filtered(x,state["sfreq"])
    z=np.concatenate([np.log(np.var(w@a,axis=-1)) for w,a in zip(state["filters"],bands)],axis=1)
    if not np.isfinite(z).all(): raise ValueError("Nonfinite CSP")
    return (z-state["mean"])/state["sd"]

def load_train_targets(subject,seed,train_uid,train_y,raw_path):
    """Reuse the audited previous training targets after checking raw and split identity."""
    raw_path=Path(raw_path)
    provenance=json.loads((PREVIOUS/"provenance.json").read_text())
    records=provenance["inputs"] if isinstance(provenance,dict) else provenance
    matches=[r for r in records if Path(r["path"])==raw_path]
    if not matches or any(r["sha256"]!=digest(raw_path) for r in matches):
        raise ValueError("Raw source differs from previous CSP experiment")
    path=PREVIOUS/f"s{subject}_seed{seed}_target.npz"
    with np.load(path,allow_pickle=False) as d:
        np.testing.assert_array_equal(d["train_uid"].astype(str),np.asarray(train_uid).astype(str).reshape(-1))
        np.testing.assert_array_equal(d["train_y"],np.asarray(train_y).reshape(-1))
        z=d["train"].copy()
    if z.shape!=(len(train_y),8) or not np.isfinite(z).all(): raise ValueError("Invalid training CSP")
    return z.astype(np.float32)

def make_csp_head(feature_dim,seed,device):
    # CPU initialization is isolated from the native model's random streams.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        head=nn.Linear(int(feature_dim),8)
    return head.to(device)

def alpha(epoch):
    if epoch<1: raise ValueError("Epochs are one-based")
    return ALPHA_MAX*min(1.,max(0.,(epoch-WARMUP)/RAMP))

def _quality(logits,csp,target,labels):
    logits=logits.detach(); csp=csp.detach()
    cls=F.cross_entropy(logits,labels,reduction="none")
    bands=(csp-target.detach()).square().reshape(-1,2,4).mean(-1)
    baseline=torch.stack((torch.full_like(cls,math.log(2.)),*target.detach().square().reshape(-1,2,4).mean(-1).unbind(1)),dim=1)
    return torch.cat((cls[:,None],bands),dim=1),baseline

def _direction_weights(receiver,donor,baseline):
    # Both endpoints at or above the reference imply no useful transfer.
    active=torch.minimum(receiver,donor)<baseline
    return ((receiver-donor)/(receiver+donor+EPS)).clamp(min=0,max=1)*active

def _transfer(logits,csp,donor_snapshot,weights):
    dlog,dcsp=(v.detach() for v in donor_snapshot)
    kl=F.kl_div(F.log_softmax(logits/TEMPERATURE,dim=1),
                F.softmax(dlog/TEMPERATURE,dim=1),reduction="none").sum(1)*TEMPERATURE**2
    mse=(csp-dcsp).square().reshape(-1,2,4).mean(-1)
    return (weights[:,0]*kl).mean()+CSP_WEIGHT*(weights[:,1:]*mse).mean()

def mutual_losses(group, *, big_logits,small_logits,big_csp,small_csp,target,labels,
                  big_snapshot=None,small_snapshot=None,epoch=1,ce_big=None,ce_small=None):
    if group not in GROUPS: raise ValueError("Unknown group")
    if ce_big is None: ce_big=F.cross_entropy(big_logits,labels)
    if ce_small is None: ce_small=F.cross_entropy(small_logits,labels)
    if group=="A": return ce_big,ce_small,{}
    if target.shape!=(len(labels),8): raise ValueError("Expected N x 8 CSP target")
    target=target.detach()
    lb=ce_big+CSP_WEIGHT*F.mse_loss(big_csp,target)
    ls=ce_small+CSP_WEIGHT*F.mse_loss(small_csp,target)
    if group=="B": return lb,ls,{}
    if big_snapshot is None or small_snapshot is None: raise ValueError("Snapshots required")
    qb,base=_quality(*big_snapshot,target,labels)
    qs,_=_quality(*small_snapshot,target,labels)
    zeros=torch.zeros_like(qb); ones=torch.ones_like(qb)
    wb=ones if group in ("D","E") else zeros
    ws=ones if group in ("C","E") else zeros
    if group=="F":
        wb=_direction_weights(qb,qs,base)
        ws=_direction_weights(qs,qb,base)
    a=alpha(epoch)
    if group in ("D","E","F"): lb=lb+a*_transfer(big_logits,big_csp,small_snapshot,wb)
    if group in ("C","E","F"): ls=ls+a*_transfer(small_logits,small_csp,big_snapshot,ws)
    diag=dict(alpha=a,big_weights=wb.detach(),small_weights=ws.detach(),
              big_quality=qb.detach(),small_quality=qs.detach(),baseline=base.detach())
    return lb,ls,diag
