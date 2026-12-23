"""Read and verify shared-fold, training-only OOF logits."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np
import torch
from experiments.bidir import run_wcc_residual_001 as r
from experiments.storage import RESULTS_ROOT,require_external_output
ROOT=require_external_output(RESULTS_ROOT/"bidir/wcc_oof_001_v1")
def read(subject,seed,model,uids,y,device):
    p=ROOT/f"s{subject}_seed{seed}"/(model+".npz")
    meta=r.protocol.read(p.with_suffix(".json"))
    r.check(r.fixed.sha(p)==meta["npz_sha256"],"OOF file hash mismatch "+str(p))
    with np.load(p,allow_pickle=False) as z:
        uid=z["uid"].astype(str);label=z["y"].copy()
        logits=z["logits"].copy();fold=z["fold"].copy()
    r.check(np.array_equal(uid,np.asarray(uids,dtype=str)) and np.array_equal(label,y)
            and logits.shape==(len(y),2) and np.isfinite(logits).all()
            and fold.shape==(len(y),) and set(fold.tolist())=={0,1,2},"OOF identity mismatch "+str(p))
    return torch.as_tensor(logits,device=device).softmax(1),fold
def probabilities(subject,seed,teacher,student,uids,y,device):
    t,tf=read(subject,seed,teacher,uids,y,device)
    s,sf=read(subject,seed,student,uids,y,device)
    r.check(np.array_equal(tf,sf),"Teacher/student OOF fold mismatch")
    files={}
    for model in (teacher,student):
        p=ROOT/f"s{subject}_seed{seed}"/(model+".npz")
        files[model]={"npz_sha256":r.fixed.sha(p),"json_sha256":r.fixed.sha(p.with_suffix(".json"))}
    out=r.ROOT/"oof_provenance"/f"s{subject}_seed{seed}"/(teacher+"_"+student+".json")
    record=dict(subject=subject,seed=seed,teacher=teacher,student=student,
                sources=files,adapter_sha256=r.fixed.sha(__file__))
    if out.exists(): r.check(r.protocol.read(out)==record,"OOF provenance changed")
    else: r.old.write_json(out,record)
    return t,s

