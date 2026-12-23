"""Validate OOF provenance and summarize native predictions on the 29-trial splits."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
            "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[key]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import hashlib
import json
from pathlib import Path
import numpy as np
from experiments.bidir import run_wcc_oof_001 as run
from experiments.bidir import fixed_fewshot as f

def main():
    torch=run.torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1: torch.set_num_interop_threads(1)
    source_code=Path(run.__file__).read_bytes()
    old=b'get_adapter("mirepnet",device="cpu",dataset_name=DATASET,**cfg)'
    new=b'get_adapter("mirepnet",device="cpu",**cfg)'
    allowed={hashlib.sha256(source_code).hexdigest(),
             hashlib.sha256(source_code.replace(new,old)).hexdigest()}
    frozen_hash=f.sha(run.dependencies()[4].ROOT/"frozen.json")
    rows=[]
    for subject in range(1,10):
        for seed in run.SEEDS:
            uid,_,y,source=run.training_set(subject,seed)
            pairs,fold=run.folds(y,seed)
            assert len(pairs)==3
            for model in run.MODELS:
                if not run.valid(subject,seed,model): raise ValueError("Incomplete OOF")
                folder=run.job_folder(subject,seed)
                meta=json.loads((folder/(model+".json")).read_text())
                if meta["source"]!=source or meta["frozen_sha256"]!=frozen_hash:
                    raise ValueError("Source or frozen identity mismatch")
                if meta["code_sha256"] not in allowed or meta["scope"]!="training_29_only" or meta["epochs"]!=100:
                    raise ValueError("Unexpected code or scope")
                with np.load(folder/(model+".npz"),allow_pickle=False) as d:
                    u,yy,z,ff=[d[k] for k in ("uid","y","logits","fold")]
                if not (np.array_equal(uid,u) and np.array_equal(y,yy) and np.array_equal(fold,ff)):
                    raise ValueError("Alignment mismatch")
                if len(meta["folds"])!=3: raise ValueError("Missing fold trace")
                for k,(a,b) in enumerate(pairs):
                    tr=meta["folds"][k]
                    if (tr["fold"]!=k or tr["train_n"]!=len(a) or tr["hold_n"]!=len(b)
                         or tr["train_uid_sha256"]!=f.uid_hash(uid[a].tolist())
                         or tr["hold_uid_sha256"]!=f.uid_hash(uid[b].tolist())
                         or set(uid[a])&set(uid[b]) or len(a)+len(b)!=29):
                        raise ValueError("Fold provenance mismatch")
                    prep=tr["preprocessing"]
                    if model=="mirepnet" and prep.get("fit_trials")!="fold_train_only":
                        raise ValueError("MIRepNet EA fit scope mismatch")
                    if model=="cbramod" and prep.get("config",{}).get("apply_EA",False):
                        raise ValueError("Unexpected CBraMod EA")
                p=np.exp(z-z.max(axis=1,keepdims=True))
                p=p/p.sum(axis=1,keepdims=True)
                rows.append(dict(subject=subject,seed=seed,model=model,
                    accuracy=float(np.mean(z.argmax(1)==y)),
                    mean_true_class_probability=float(np.mean(p[np.arange(len(y)),y]))))
    summary={}
    for model in run.MODELS:
        subset=[r for r in rows if r["model"]==model]
        subject_means={str(s):{k:float(np.mean([r[k] for r in subset if r["subject"]==s]))
                             for k in ("accuracy","mean_true_class_probability")} for s in range(1,10)}
        summary[model]={k:float(np.mean([v[k] for v in subject_means.values()]))
                         for k in ("accuracy","mean_true_class_probability")}
        summary[model]["subject_means"]=subject_means
    result=dict(scope="training_29_only",verified_records=len(rows),verified_folds=len(rows)*3,
        aggregation="Equal mean over 3 seeds within subject, then equal mean over 9 subjects",
        metrics_unit="fraction",models=summary,subject_seed_rows=rows,
        code_sha256=f.sha(run.__file__),verifier_sha256=f.sha(__file__),
        frozen_sha256=frozen_hash,allowed_source_code_sha256=sorted(allowed))
    f.write_json(run.root()/"verification_summary.json",result)
    print("VERIFIED",len(rows),"records",len(rows)*3,"folds",json.dumps(
        {m:{k:v for k,v in s.items() if k!="subject_means"} for m,s in summary.items()}),flush=True)

if __name__=="__main__":
    main()
