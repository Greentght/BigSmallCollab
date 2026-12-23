"""One-fold LOSO input/CSP preflight. No model training or target fitting."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import json
import numpy as np
import torch
from experiments.bidir.loso_p001_inputs import load_fold,crossfit_csp,prepare_model,array_sha
from experiments.bidir.ce_rng_replay import adapter
from experiments.storage import RESULTS_ROOT,require_external_output

def main():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1: torch.set_num_interop_threads(1)
    fold=load_fold(0,666)
    p,meta=crossfit_csp(fold,666)
    assert p.shape==(1152,4) and np.isfinite(p).all() and np.all((p>=0)&(p<=1))
    assert meta["fit_scope"]=="source_train_only_three_fold"
    assert all(v["train_n"]==768 and v["held_n"]==384 for v in meta["folds"])
    details=[]
    for name in ("cbramod","mirepnet","neurogpt","ifnet","eegnet","adfcnn"):
        a=adapter(name,"BNCI2014001",22,torch.device("cpu"))
        train,test,info=prepare_model(name,fold,a)
        assert len(train)==1152 and len(test)==144 and torch.isfinite(train).all() and torch.isfinite(test).all()
        if name=="mirepnet":
            assert info["fit_trials"]=="source_train_only"
            assert tuple(train.shape)==(1152,45,1000)
        details.append(dict(model=name,train_shape=list(train.shape),test_shape=list(test.shape),
                            preprocessing=info))
        print("PASS",name,flush=True)
        del train,test,a
    out=require_external_output(RESULTS_ROOT/"bidir/wcc_loso_p001_v1/input_preflight.json")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(dict(status="PASS",fold=fold["metadata"],csp=meta,
        csp_p_sha256=array_sha(p),models=details),indent=2,sort_keys=True)+"\n")
    print("PREFLIGHT_PASS",out,flush=True)

if __name__=="__main__": main()
