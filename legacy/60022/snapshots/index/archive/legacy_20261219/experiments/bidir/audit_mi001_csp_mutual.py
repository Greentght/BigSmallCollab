"""Verify MI CSP mutual outputs and fixed donor trajectories."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import json,hashlib
from pathlib import Path
import numpy as np
from experiments.bidir import mi001_csp_mutual_train as p
def check(ok,msg):
    if not ok: raise ValueError(msg)
def read(j):
    path=p.folder(j)/(j["arm"]+".npz")
    with np.load(path,allow_pickle=False) as d: return {k:d[k].copy() for k in d.files}
def main():
    check(os.getpriority(os.PRIO_PROCESS,0)>=10,"nice>=10")
    count=0; active=0; weights=0
    for j in p.jobs():
        check(p.valid(j),"invalid "+str(j))
        a=j["arm"];s=j["subject"];z=j["seed"];d=read(j)
        with np.load(p.oldfile(p.names(j)[0],s,z),allow_pickle=False) as ref:
            for k in ("train_uid","test_uid","train_y","test_y"):
                check(np.array_equal(d[k],ref[k]),"split "+str(j)+k)
        for k,v in d.items():
            if np.issubdtype(v.dtype,np.number): check(np.isfinite(v).all(),"nonfinite "+str(j)+k)
        if a=="B":
            check(d["snapshot_logits"].shape==(100,43,2) and d["snapshot_csp"].shape==(100,43,8),"B snapshots")
        else:
            for side in ("big","small"):
                for split,n in (("train",43),("test",101)):
                    check(d[side+"_"+split+"_logits"].shape==(n,2) and d[side+"_"+split+"_csp"].shape==(n,8),"pair shape")
            if a in "CD":
                side="big" if a=="C" else "small"
                model=j[side]
                b=read(dict(arm="B",model=model,subject=s,seed=z))
                for k in ("train_logits","test_logits","train_csp","test_csp"):
                    check(np.array_equal(d[side+"_"+k],b[k]),"fixed donor "+str(j)+k)
            if a=="F":
                b=d["diagnostic_big_quality"];q=d["diagnostic_small_quality"];base=d["diagnostic_baseline"]
                check(b.shape==q.shape==base.shape==(100,43,3),"quality shape")
                for receiver,donor,key in ((b,q,"big"),(q,b,"small")):
                    expected=np.clip((receiver-donor)/(receiver+donor+p.loss.EPS),0,1)*(np.minimum(receiver,donor)<base)
                    np.testing.assert_allclose(d["diagnostic_"+key+"_weights"],expected,rtol=1e-6,atol=1e-7)
                    weights+=int(np.count_nonzero(expected[10:]))
                active+=1
        count+=1
    for j in p.parity_jobs(): check(p.valid(j),"A parity")
    out=dict(valid_jobs=count,parity_folds=6,f_dynamic_pairs=active,positive_gate_entries=weights,
             fixed_donor_checks=True,uid_label_checks=True,finite=True)
    path=p.ROOT/"acceptance.json"
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(out,indent=2)+"\n");tmp.replace(path)
    print(json.dumps(out),flush=True)
if __name__=="__main__": main()

