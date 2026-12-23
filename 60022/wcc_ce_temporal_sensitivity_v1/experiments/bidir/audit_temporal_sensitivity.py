"""Audit replay identity and saved sensitivity arrays without using test labels."""
import json, sys, hashlib
from pathlib import Path
import numpy as np
OUT=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_temporal_sensitivity_v1")
OLD=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_csp_strength_v1/runs")
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda:f.read(1048576),b""):h.update(c)
    return h.hexdigest()
def main():
    files=sorted((OUT/"folds").glob("*/*.npz"))
    if "--full" in sys.argv: assert len(files)==243
    errors=[]
    for path in files:
        pair=path.parent.name; fold=path.stem
        meta=read(path.with_suffix(".json"))
        new=meta["identity"];old=read(OLD/pair/"BNCI2014001"/fold/"P"/"resolved_identity.json")
        for k in ("initial","parameters","preprocessing","protocol","module","train_uid_sha256","test_uid_sha256","source_manifest_sha256","teacher_target_sha256","numeric_backend","csp_identity"):
            if new.get(k)!=old.get(k):errors.append([str(path),k])
        if sha(path)!=meta["output_sha256"]:errors.append([str(path),"output_sha256"])
        with np.load(path,allow_pickle=False) as z:
            if not all(z[k].shape==(9,43,4) and np.isfinite(z[k]).all() for k in ("teacher","student")):
                errors.append([str(path),"shape_or_finite"])
            if z["uids"].shape!=(43,) or z["y"].shape!=(43,):errors.append([str(path),"uid_shape"])
    result=dict(status="PASS" if not errors else "FAIL",folds=len(files),errors=errors)
    dest=OUT/("audit_full.json" if "--full" in sys.argv else "audit_partial.json")
    dest.write_text(json.dumps(result,indent=2))
    print(result["status"],len(files),len(errors),flush=True)
    if errors:raise RuntimeError(str(errors[:3]))
if __name__=="__main__":main()
