"""Verify all saved CSP outputs, native identities and both classification sides."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[k]="1"
import json
from collections import Counter
from pathlib import Path
import numpy as np
from experiments.bidir import csp_all45_train as p, all45_nocam_vs_kd_protocol as hist
from experiments.storage import REPORTS_ROOT,require_report_output

def main():
    fz=p.frozen()
    count=Counter()
    cache={}
    for j in p.jobs():
      assert p.valid(j), j
      path=p.folder(j)
      meta=p.read(path/"result.json")
      ds,s,z,a=(j[k] for k in ("ds","s","z","arm"))
      dim=32 if ds=="BNCI2014001-4" else (4 if ds=="BNCI2014004" else 8)
      k=4 if ds=="BNCI2014001-4" else 2
      assert meta["epochs"]==100 and meta["target_dim"]==dim, j
      with np.load(path/"result.npz",allow_pickle=False) as v:
        tu,eu,ty,ey=(v[x] for x in ("train_uid","test_uid","train_y","test_y"))
        assert meta["exposures"]==100*len(ty),j
        assert len(set(tu))==len(tu) and len(set(eu))==len(eu) and not set(tu)&set(eu),j
        assert p.f.uid_hash(tu)==meta["train_uid_sha256"] and p.f.uid_hash(eu)==meta["test_uid_sha256"],j
        assert set(ty)==set(range(k)) and set(ey)==set(range(k)),j
        if a=="B":
          names=[j["model"]]
        elif a=="F":
          names=[j["big"],j["small"]]
        else:
          names=[j["small"]]
        for n in names:
          prefix="" if a=="B" else ("big_" if n==j["big"] else "small_")
          for split,y in (("train",ty),("test",ey)):
            l=v[prefix+split+"_logits"]; c=v[prefix+split+"_csp"]
            assert l.shape==(len(y),k) and c.shape==(len(y),dim), (j,n,split,l.shape,c.shape)
            assert np.isfinite(l).all() and np.isfinite(c).all(),(j,n,split)
            count["side_split_checks"]+=1
          ref=p.ref(fz,ds,s,z,n)
          assert ref["identity"]["train_uid_sha256"]==meta["train_uid_sha256"]
          assert ref["identity"]["test_uid_sha256"]==meta["test_uid_sha256"]
          bkey=(ds,s,z,n)
          if a=="B":
            cache[bkey]=(meta["initial"][n],v["test_logits"].copy(),v["train_logits"].copy())
          else:
            assert meta["initial"][n]==cache[bkey][0],(j,n,"initial")
        if a=="B":
          assert v["snapshot_logits"].shape==(100,len(ty),k)
          assert v["snapshot_csp"].shape==(100,len(ty),dim)
          assert np.isfinite(v["snapshot_logits"]).all() and np.isfinite(v["snapshot_csp"]).all()
        if a in ("X","Y","C"):
          _,test,train=cache[ds,s,z,j["big"]]
          assert np.array_equal(test,v["big_test_logits"]) and np.array_equal(train,v["big_train_logits"]),(j,"donor")
      count[a]+=1
    assert count["B"]==684 and all(count[a]==1026 for a in ("X","Y","C")) and count["F"]==1026,count
    out=require_report_output(REPORTS_ROOT/"csp_all45_v1"/"audit.json")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(dict(status="PASS",counts=dict(count),checks=["sha256 and source code identity","ordered UID hashes and disjoint splits","labels and output dimensions","both sides finite","native initialization parity","B donor logits parity for X/Y/C","100 epoch metadata and snapshot shapes"]),indent=2)+"\n")
    print("AUDIT PASS",dict(count),out,flush=True)
if __name__=="__main__": main()

