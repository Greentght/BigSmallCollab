"""Independent file-level and score audit for calibration feature exports."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import argparse,csv,time
import numpy as np
from experiments.bidir import run_mi_discriminative_complementarity_001 as run
from experiments.storage import REPORTS_ROOT,require_report_output

OUT=require_report_output(REPORTS_ROOT/run.ROOT.name/"audit.json").parent

def read(p): return run.protocol.read(p)
def check(ok,msg): run.check(ok,msg)
def wait():
    while True:
        p=run.ROOT/"queue.json"
        if p.exists():
            q=read(p)
            if q["failures"]: raise RuntimeError(str(q["failures"]))
            if q["complete"]==q["total"]==27 and not q["active"]: return
        time.sleep(30)

def logsoftmax(x):
    z=x-x.max(axis=1,keepdims=True)
    return z-np.log(np.exp(z).sum(axis=1,keepdims=True))

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--wait",action="store_true");args=ap.parse_args()
    if args.wait: wait()
    q=read(run.ROOT/"queue.json")
    check(q["complete"]==q["total"]==27 and not q["failures"],"Incomplete queue")
    run.manifest()
    rows=[];dims={};audit=dict(groups=0,models=0,teacher_exact_hashes=0,
        max_teacher_window_error=0.,max_student_val_logit_error=0.,max_fusion_error=0.,
        uid_checks=0,array_hash_checks=0,scope="inner_train_and_validation_only")
    for subject in range(1,10):
     for seed in run.SEEDS:
      p=run.folder(subject,seed)
      marker=read(p/"completion.json")
      models=run.old.TEACHERS+run.old.STUDENTS
      check(marker=={a:run.fixed.sha(p/(a+".complete.json")) for a in models},"Group marker mismatch")
      rp=run.prev.folder(subject,seed,"none")
      check(run.prev.complete(rp),"I source incomplete")
      ref=read(rp/"evaluation.json")
      with np.load(rp/"predictions.npz",allow_pickle=False) as f:
       vy=f["y"].copy();vu=f["uids"].astype(str).copy()
       original={s:{h:f[f"{s}_I_temporal_ce_{h}"].copy() for h in ("main","aux","fused")}
                 for s in run.old.STUDENTS}
      common=None
      for model in models:
       check(run.finished(p,model),"Incomplete "+model)
       rec=read(p/(model+".json"))
       check(rec["subject"]==subject and rec["seed"]==seed and rec["scope"]=="inner_train_and_validation_only"
             and rec["train_uid_sha256"]==ref["train_uid_sha256"] and
             rec["val_uid_sha256"]==ref["val_uid_sha256"] and rec["order_sha256"]==ref["order_sha256"],
             "Identity mismatch")
       with np.load(p/(model+".npz"),allow_pickle=False) as z:
        data={k:z[k].copy() for k in z.files}
       for k,a in rec["arrays"].items():
        check(list(data[k].shape)==a["shape"] and str(data[k].dtype)==a["dtype"] and
              run.fixed.array_sha(data[k])==a["sha256"],"Array mismatch "+model+" "+k)
        audit["array_hash_checks"]+=1
       tu=data["train_uids"].astype(str);vu2=data["val_uids"].astype(str)
       ty=data["train_y"];vy2=data["val_y"]
       check(tu.shape==(29,) and vu2.shape==(14,) and len(set(tu))==29 and len(set(vu2))==14
             and not set(tu).intersection(vu2) and ty.shape==(29,) and vy2.shape==(14,)
             and np.array_equal(vy2,vy) and np.array_equal(vu2,vu) and
             run.fixed.uid_hash(tu.tolist())==ref["train_uid_sha256"] and
             run.fixed.uid_hash(vu2.tolist())==ref["val_uid_sha256"],"UID/label mismatch")
       ident=(tu.tolist(),vu2.tolist(),ty.tolist(),vy2.tolist())
       if common is None: common=ident
       else: check(common==ident,"Model alignment mismatch")
       audit["uid_checks"]+=1
       isstudent=model in run.old.STUDENTS
       if isstudent:
        tr=ref["students"][model]["I_temporal_ce"]["trace"]
        check(rec["source_I_sha256"]==run.fixed.sha(rp/"evaluation.json") and
              all(rec[k]==tr[k] for k in ("initial_model_sha256","head_init","head_lr","stream_end","updates","optimizer")),
              "Student trace mismatch")
        for h in ("main","aux","fused"):
         a=data["val_"+h+"_logits"];b=original[model][h]
         err=float(np.max(np.abs(a-b)))
         check(err<1e-5 and np.array_equal(a.argmax(1),b.argmax(1)),"I score mismatch")
         audit["max_student_val_logit_error"]=max(audit["max_student_val_logit_error"],err)
       else:
        tp=run.old.teacher_cache_dir(model,subject,seed)
        te=read(tp/"evaluation.json")
        check(rec["source_target_sha256"]==te["trace"]["target_sha256"] and
              rec["initial_model_sha256"]==te["trace"]["initial_model_sha256"] and
              rec["updates"]==te["trace"]["updates"],"Teacher trace mismatch")
        audit["teacher_exact_hashes"]+=int(rec["exact_window_hash"])
        audit["max_teacher_window_error"]=max(audit["max_teacher_window_error"],rec["max_window_abs_error"])
       for split,n in (("train",29),("val",14)):
        feat=data[split+"_features"]
        check(feat.ndim==2 and feat.shape[0]==n and feat.shape[1]>0 and np.isfinite(feat).all(),"Bad features")
        check(dims.setdefault(model,feat.shape[1])==feat.shape[1],"Feature width changed")
        y=data[split+"_y"]
        for h in (("main","aux","fused") if isstudent else ("main",)):
         logits=data[split+"_"+h+"_logits"]
         check(logits.shape==(n,2) and np.isfinite(logits).all(),"Bad logits")
         m=run.old.metric(y,logits)
         rows.append(dict(model=model,role="student" if isstudent else "teacher",subject=subject,
                          seed=seed,split=split,head=h,feature_dim=feat.shape[1],
                          accuracy_percent=m["accuracy_percent"],balanced_accuracy_percent=m["balanced_accuracy_percent"]))
        if isstudent:
         alpha=tr["alpha"]
         mix=(1-alpha)*data[split+"_main_logits"]+alpha*data[split+"_aux_logits"]
         if model=="adfcnn": mix=logsoftmax(mix)
         err=float(np.max(np.abs(mix-data[split+"_fused_logits"])))
         check(err<1e-5,"Fusion mismatch")
         audit["max_fusion_error"]=max(audit["max_fusion_error"],err)
       audit["models"]+=1
      audit["groups"]+=1
    check(audit["models"]==162 and audit["uid_checks"]==162 and len(rows)==648,"Coverage mismatch")
    audit.update(status="PASS",feature_dimensions=dims,metric_rows=len(rows),
                 manifest_sha256=run.fixed.sha(run.MANIFEST),no_outer_test=True)
    OUT.mkdir(parents=True,exist_ok=True)
    run.old.write_json(OUT/"audit.json",audit)
    with (OUT/"metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print("audit complete",audit,flush=True)
if __name__=="__main__": main()
