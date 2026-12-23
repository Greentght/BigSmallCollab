"""Audit native replay, matched heads, and OOF source provenance."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import argparse
import numpy as np
from experiments.bidir import run_wcc_residual_001 as r
from experiments.bidir.queue_wcc_residual_001 import done
from experiments.storage import require_report_output
def audit(mode):
    r.check(all(done(s,z,mode) for s in range(1,10) for z in r.old.SEEDS),"Incomplete heads")
    worst=0.;n=0;pair=0
    for s in range(1,10):
      for seed in r.old.SEEDS:
       for student in r.STUDENTS:
        p=r.native_path(s,seed,student)
        r.check(r.valid_native(s,seed,student),"Missing native")
        meta=r.protocol.read(p.with_suffix(".json"))
        original=r.old.native_dir(student,s,seed)
        r.check(meta["source_A_sha256"]==r.fixed.sha(original/"completion.json"),"Original A changed")
        r.check(r.old.valid_result(original,meta["identity"]),"Original A invalid")
        with np.load(p,allow_pickle=False) as z, np.load(original/"predictions.npz",allow_pickle=False) as a:
            r.check(np.array_equal(z["val_uids"],a["uids"]) and np.array_equal(z["val_y"],a["y"]),
                    "A UID mismatch")
            err=float(np.max(np.abs(z["val_z"]-a["output"])))
            r.check(err<1e-5 and err==meta["max_A_logit_error"],"A output mismatch")
            worst=max(worst,err);n+=1
            with np.load(r.ROOT/"heads"/mode/f"s{s}_seed{seed}"/student/"predictions.npz",allow_pickle=False) as h:
                r.check(np.array_equal(h["A"],a["output"]) and np.array_equal(h["uids"],a["uids"])
                        and np.array_equal(h["y"],a["y"]),"Head A mismatch")
                r.check(all(np.isfinite(h[k]).all() for k in h.files if k!="uids"),"Nonfinite heads")
        for teacher in r.TEACHERS:
            src=r.source(s,seed,teacher)
            with np.load(p,allow_pickle=False) as z:
                r.check(all(np.array_equal(z[k],src[k]) for k in ("train_uids","val_uids","train_y","val_y")),
                        "Teacher pairing mismatch")
            if mode=="oof":
                from experiments.bidir import residual_oof_adapter as oa
                prov=r.protocol.read(r.ROOT/"oof_provenance"/f"s{s}_seed{seed}"/(teacher+"_"+student+".json"))
                r.check(prov["adapter_sha256"]==r.fixed.sha(oa.__file__),"Adapter changed")
                for model in (teacher,student):
                    f=oa.ROOT/f"s{s}_seed{seed}"/(model+".npz")
                    r.check(prov["sources"][model]==dict(npz_sha256=r.fixed.sha(f),
                            json_sha256=r.fixed.sha(f.with_suffix(".json"))),"OOF source changed")
            pair+=1
    out=require_report_output("wcc_residual_001_v1/"+mode+"/audit.json")
    out.parent.mkdir(parents=True,exist_ok=True)
    r.old.write_json(out,dict(scope="inner only",native_students=n,teacher_student_pairs=pair,
                              max_A_logit_error=worst,all_verified=True,
                              code_sha256=r.fixed.sha(__file__)))
    print("verified",mode,n,pair,worst,flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("full","oof"),required=True)
    audit(p.parse_args().mode)
if __name__=="__main__": main()

