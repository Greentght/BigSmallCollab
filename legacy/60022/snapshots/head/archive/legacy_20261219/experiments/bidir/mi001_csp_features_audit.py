"""Audit completed native MI feature artifacts without fitting any model."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse,hashlib,json
from pathlib import Path
import numpy as np

ROOT=Path("/data1/llx/BigSmallcollab/results/bidir/mi001_csp_probe_43_101_v1")
CACHE=Path("/data1/llx/BigSmallcollab/cache/mi001_csp_probe_43_101_v1")
MODELS=("mirepnet","cbramod","neurogpt","ifnet","eegnet","adfcnn")
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1048576),b""): h.update(chunk)
    return h.hexdigest()
def check(ok,msg):
    if not ok: raise ValueError(msg)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    check(os.getpriority(os.PRIO_PROCESS,0)>=10,"nice>=10 required")
    dimensions={n:set() for n in MODELS}
    count=0; rows=[]
    source_sha=sha(Path(__file__).with_name("mi001_csp_features.py"))
    for s in range(1,10):
        for z in (666,667,668):
            key=f"s{s}_seed{z}"
            raw=CACHE/"raw"/(key+".npz")
            raw_sha=sha(raw)
            with np.load(raw,allow_pickle=False) as r:
                check(r["train_x"].shape==(43,22,1000) and r["test_x"].shape==(101,22,1000) and int(r["sfreq"])==250,key+" raw geometry")
                check(np.isfinite(r["train_x"]).all() and np.isfinite(r["test_x"]).all(),key+" raw finite")
                ids={k:r[k].copy() for k in ("train_uid","test_uid","train_y","test_y")}
            check(len(set(ids["train_uid"]))==43 and len(set(ids["test_uid"]))==101 and not set(ids["train_uid"])&set(ids["test_uid"]),key+" UID overlap")
            for n in MODELS:
                out=ROOT/"features"/key/(n+".npz")
                m=json.loads(out.with_suffix(".json").read_text())
                ident=m["identity"]; ref=ident["reference"]
                check((ident["subject"],ident["seed"],ident["name"])==(s,z,n),key+n+" identity")
                check(ident["raw_sha256"]==raw_sha and ident["code_sha256"]==source_sha and m["feature_sha256"]==sha(out),key+n+" hash")
                check(m["native_prediction_mismatches"]==0 and m["epochs"]==100,key+n+" parity")
                refpath=Path(ref["path"])
                check(sha(refpath)==ref["evaluation_sha256"] and sha(refpath.with_name("predictions.npz"))==ref["predictions_sha256"],key+n+" reference hash")
                with np.load(out,allow_pickle=False) as h:
                    for k,v in ids.items(): check(np.array_equal(h[k],v),key+n+" "+k)
                    for split,num in (("train",43),("test",101)):
                        feat=h[split+"_h"]; logits=h[split+"_logits"]
                        check(feat.ndim==2 and feat.shape[0]==num and logits.shape==(num,2) and np.isfinite(feat).all() and np.isfinite(logits).all(),key+n+" arrays")
                    dimensions[n].add(h["train_h"].shape[1])
                    with np.load(refpath.with_name("predictions.npz"),allow_pickle=False) as r:
                        rk=n if n in r.files else ("big" if n in MODELS[:3] else "small")
                        base=r[rk]
                        if base.ndim==2: base=base.argmax(1)
                        check(np.array_equal(r["uids"].astype(str),ids["test_uid"]) and np.array_equal(r["y"],ids["test_y"]) and np.array_equal(base,h["test_logits"].argmax(1)),key+n+" reference parity")
                rows.append(dict(subject=s,seed=z,model=n,sha256=m["feature_sha256"]))
                count+=1
    check(count==162 and all(len(d)==1 for d in dimensions.values()),"coverage or feature dimension drift")
    report=dict(count=count,raw_folds=27,dimensions={n:sorted(d) for n,d in dimensions.items()},
        reference_parity="exact hard class per trial, UID and label; no claim of reference logit parity",
        feature_code_sha256=source_sha,audit_code_sha256=sha(Path(__file__)),rows=rows)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.output.with_suffix(".tmp");tmp.write_text(json.dumps(report,indent=2)+"\n");tmp.replace(a.output)
    print("PASS",count,"features; 27 raw folds",flush=True)
if __name__=="__main__": main()

