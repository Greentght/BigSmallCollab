"""Verify completed experiment artifacts and report coverage."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
import csv,json
import numpy as np
from experiments.bidir.run_mi_pretrained_structure_20261216 import ROOT,MODELS,sha
from pathlib import Path
def main():
    r=Path("results/mi_pretrained_structure_20261216")
    expected={"readout_folds.csv":972,"classification_folds.csv":972,"direct_head_folds.csv":243}
    for f,n in expected.items():
        with (r/f).open() as h:rows=list(csv.DictReader(h))
        assert len(rows)==n,(f,len(rows))
    hashes={}
    for sub in range(1,10):
      for seed in (666,667,668):
        for model in MODELS:
            p=ROOT/f"s{sub}_seed{seed}"/model
            j=json.loads(p.with_suffix(".json").read_text());a=j["source"]
            assert not a["unmatched"] and j["feature_sha256"]==sha(p.with_suffix(".npz"))
            assert len(j["loss_train"])==100 and all(np.isfinite(j["loss_train"]))
            key=a["checkpoint"];hashes.setdefault(key,set()).add(a["sha256"])
            with np.load(p.with_suffix(".npz"),allow_pickle=False) as z:
                d=dict(cbramod=17600,neurogpt=2160,mirepnet=256)[model]
                for cond in ("A","B","D"):
                    for split,n in (("train",29),("val",14)):
                        v=z[cond+"_"+split];assert v.shape==(n,d) and np.isfinite(v).all()
                if model!="neurogpt":
                    with np.load(__import__("experiments.bidir.mi_structure_probes_20261216",fromlist=["FEATURES"]).FEATURES/f"s{sub}_seed{seed}"/(model+".npz"),allow_pickle=False) as old:
                        for split in ("train","val"):np.testing.assert_array_equal(z["B_"+split],old[split+"_features"])
    assert all(len(v)==1 for v in hashes.values())
    print("ARTIFACT_AUDIT_PASS",len(MODELS)*27, {k:list(v) for k,v in hashes.items()},flush=True)
if __name__=="__main__":main()

