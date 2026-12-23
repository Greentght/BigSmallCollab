"""Recompute only MIRepNet s2/666 with independently corrected native preprocessing."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS",
          "VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[k]="1"
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from experiments.bidir import run_mi_evidence_interventions_001_worker as w
from experiments.storage import require_external_output

ORIGINAL=w.ROOT
PATCH=require_external_output(ORIGINAL/"patches/mirepnet_s2_seed666")
IN=PATCH/"inputs"
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu",type=int,required=True)
    args=ap.parse_args()
    fm=w.read_json(IN/"fold_manifest.json")
    w.check(fm["models"]==["mirepnet"] and fm["subject"]==2 and fm["seed"]==666 and fm["status"]=="PASS","Patch input identity")
    original_file=ORIGINAL/"runs/BNCI2014001/s2_seed666/mirepnet.npz"
    original_sha=w.sha(original_file)
    w.ROOT=PATCH;w.MODELS=("mirepnet",)
    w.input_fold=lambda subject,seed: IN
    w.run_fold(2,666,args.gpu)
    out=PATCH/"runs/BNCI2014001/s2_seed666"
    prior=w.PREV/"features/BNCI2014001/s2_seed666/mirepnet.npz"
    with np.load(out/"mirepnet.npz",allow_pickle=False) as z, np.load(prior,allow_pickle=False) as h:
        clean=z["clean_main_logits"];hist=h["val_main_logits"];variant=z["val_main_logits"][:,0]
        errors=dict(clean_vs_history=float(np.max(np.abs(clean-hist))),
                    variant_vs_history=float(np.max(np.abs(variant-hist))),
                    variant_vs_clean=float(np.max(np.abs(variant-clean))))
        w.check(max(errors.values())<=1e-5 and np.array_equal(clean.argmax(1),hist.argmax(1))
                and np.array_equal(variant.argmax(1),hist.argmax(1)),"Patched clean historical parity")
        w.check(np.array_equal(z["zero_main_logits"],clean),"Patched zero parity")
    w.check(w.sha(original_file)==original_sha,"Original output changed")
    names=("mirepnet.npz","mirepnet.json","mirepnet.complete.json","predictions_long.csv",
           "matched_predictions_long.csv","train_logits.csv","pair_metadata.csv","fold_audit.json","fold.complete.json")
    manifest=dict(status="PASS",subject=2,seed=666,model="mirepnet",scope="inner_train29_validation14_only",
      original_model_sha256=original_sha,original_completion_sha256=w.sha(ORIGINAL/"completion.json"),
      input_manifest_sha256=w.sha(IN/"fold_manifest.json"),errors=errors,zero_exact=True,no_outer_test=True,
      outputs={n:w.sha(out/n) for n in names},
      metadata={n:w.sha(IN/n) for n in ("dose_meta.csv","matched_dose_meta.csv","zero_path_audit.csv")})
    manifest["files"]={str((out/n).relative_to(PATCH)):w.sha(out/n) for n in names}
    manifest["files"].update({"inputs/"+n:w.sha(IN/n) for n in ("fold_manifest.json","mirepnet.npz","dose_meta.csv","matched_dose_meta.csv","zero_path_audit.csv")})
    w.atomic_json(PATCH/"patch_manifest.json",manifest)
    print("PATCH_PASS",json.dumps(manifest),flush=True)
if __name__=="__main__":main()
