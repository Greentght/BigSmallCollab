"""Audit saved CE replay, sensitivity and teacher reuse identities."""
import hashlib,json
from pathlib import Path
import numpy as np
OUT=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_ce_temporal_sensitivity_v2")
T=("cbramod","mirepnet","neurogpt")
S=("ifnet","eegnet","adfcnn")
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1048576),b""):h.update(block)
    return h.hexdigest()
def main():
    errs=[];margins=[];checks=0;historical=[]
    for s in S:
        for i in range(9):
            for z in (666,667,668):
                stem=f"s{i}_seed{z}"
                base=OUT/"students"/s/stem
                meta=read(base.with_suffix(".json"))
                if meta["status"]!="PASS":errs.append([str(base),"status"])
                historical.append(dict(student=s,subject=i,seed=z,differing_predictions=meta["history_prediction_differences"],n=meta["history_test_count"]))
                margins.append(meta["native_max_margin_error"])
                if sha(base.with_suffix(".npz"))!=meta["output_sha256"]:errs.append([str(base),"hash"])
                with np.load(base.with_suffix(".npz"),allow_pickle=False) as bz:
                    for t in T:
                        p=OUT/"folds"/f"{t}_{s}"/stem
                        fm=read(p.with_suffix(".json"))
                        old=Path(fm["teacher_source"])
                        if sha(p.with_suffix(".npz"))!=fm["output_sha256"] or sha(old)!=fm["teacher_source_sha256"]:
                            errs.append([str(p),"hash"])
                        with np.load(p.with_suffix(".npz"),allow_pickle=False) as a, np.load(old,allow_pickle=False) as b:
                            if not all(np.array_equal(a[k],bz[k]) for k in ("student_native","student_shared","uids","y","variant_names")):
                                errs.append([str(p),"student_mismatch"])
                            if not np.array_equal(a["teacher"],b["teacher"]):errs.append([str(p),"teacher_mismatch"])
                            if not all(a[k].shape==(9,43,4) and np.isfinite(a[k]).all() for k in ("teacher","student_native","student_shared")):
                                errs.append([str(p),"shape_or_nonfinite"])
                        checks+=1
    result=dict(status="PASS" if not errs else "FAIL",students=len(margins),pairs=checks,
        native_max_margin_error=max(margins),native_median_max_margin_error=float(np.median(margins)),
        historical_ce_comparison=dict(exact_students=sum(x["differing_predictions"]==0 for x in historical),
            differing_students=sum(x["differing_predictions"]>0 for x in historical),
            total_differing_predictions=sum(x["differing_predictions"] for x in historical),
            per_student_fold=historical),probe_convergence_warnings="treated as errors during fitting",errors=errs)
    (OUT/"audit_full.json").write_text(json.dumps(result,indent=2))
    print(result["status"],len(margins),checks,result["native_max_margin_error"],len(errs),flush=True)
    if errs:raise RuntimeError(str(errs[:5]))
if __name__=="__main__":main()
