"""Independent calibration-only audit for the fixed-split stability study."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[k]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
import torch
if torch.get_num_threads()!=1:torch.set_num_threads(1)
from experiments.bidir import run_mi_evidence_interventions_001_worker as direct
from experiments.bidir import wcc_five_arm_001 as old
from experiments.bidir import run_wcc_consistency_001 as previous
from experiments.bidir import ce_rng_replay as replay
from experiments.bidir import fixed_fewshot as fixed
from experiments.storage import require_report_output

NAME="mi_fixed_split_stability_001_10seed_v1"
REPORT=require_report_output(Path("results")/NAME/"audit"/"preflight.json")
SEEDS=tuple(range(666,676))
MODELS=tuple(old.TEACHERS+old.STUDENTS)
def check(v,msg):
    if not v:raise ValueError(msg)
def read(p):return json.loads(Path(p).read_text())
def preflight():
    frozen=old.get_frozen()
    records=[];errors=[]
    for s in range(1,10):
        inputs,_,_=direct.build_direct_fold(s,666)
        split=inputs["split"]
        check(len(split["y_cal"])==29 and len(split["y_test"])==14,"split sizes")
        check(not set(inputs["train_uids"]) & set(inputs["val_uids"]),"split overlap")
        order_hashes={}
        for seed in SEEDS:
            gen=torch.Generator(device="cpu").manual_seed(seed+int(frozen["protocol"]["shuffle_seed_offset"]))
            orders=torch.stack([torch.randperm(29,generator=gen) for _ in range(100)])
            order_hashes[seed]=fixed.array_sha(orders.numpy())
        check(len(set(order_hashes.values()))==10,"training order seeds collide")
        for model in MODELS:
            try:
                if model in old.TEACHERS:
                    path=old.teacher_cache_dir(model,s,666)/"evaluation.json"
                    ref=read(path);trace=ref["trace"]
                    adapter=replay.adapter(model,old.DATASET,22,torch.device("cpu"))
                    tr,va,_=old.prepare_teacher_input(model,old.DATASET,split,adapter)
                else:
                    path=previous.folder(s,666,"none")/"evaluation.json"
                    ref=read(path);trace=ref["students"][model]["I_temporal_ce"]["trace"]
                    adapter=replay.adapter(model,old.DATASET,22,torch.device("cpu"))
                    tr,va,_=fixed.prepare_input(model,old.DATASET,split,adapter)
                th=fixed.array_sha(tr.cpu().numpy());vh=fixed.array_sha(va.cpu().numpy())
                check(ref["train_uid_sha256"]==inputs["train_uid_sha256"] and
                      ref["val_uid_sha256"]==inputs["val_uid_sha256"],"historical UID order")
                check(ref["order_sha256"]==order_hashes[666],"historical training order")
                check(th==trace["train_sha"] and vh==trace["val_sha"],"native preprocessing SHA")
                records.append(dict(subject=s,model=model,train_uid_sha256=inputs["train_uid_sha256"],
                    val_uid_sha256=inputs["val_uid_sha256"],train_input_sha256=th,val_input_sha256=vh,
                    historical_order_sha256=order_hashes[666],all_10_order_hashes_distinct=True,
                    historical_reference_sha256=fixed.sha(path),status="PASS"))
                del adapter,tr,va
            except Exception as exc:
                errors.append(dict(subject=s,model=model,error=str(exc)))
                print("FAIL",s,model,repr(exc),flush=True)
        print("SUBJECT_CHECKED",s,flush=True)
    result=dict(status="PASS" if not errors else "FAIL",scope="calibration only",
                subject_count=9,models=list(MODELS),training_seeds=list(SEEDS),split_seed=666,
                records=records,errors=errors,no_training=True,no_outer_test=True,
                cpu_threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads())
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    REPORT.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print("PREFLIGHT",result["status"],len(records),len(errors),flush=True)
    if errors:raise SystemExit(1)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--preflight",action="store_true");args=ap.parse_args()
    if args.preflight:preflight()
