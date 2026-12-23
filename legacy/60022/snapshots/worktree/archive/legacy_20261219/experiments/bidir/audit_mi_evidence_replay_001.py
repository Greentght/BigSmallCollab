"""Independent clean replay and frozen group audit for MI evidence interventions."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import csv,hashlib,json,time
from pathlib import Path
from collections import Counter
import numpy as np
from experiments.storage import RESULTS_ROOT,require_report_output

ROOT=RESULTS_ROOT/"bidir/mi_evidence_interventions_001_3seed_v1"
OLD=RESULTS_ROOT/"bidir/mi_disagreement_eeg_001_3seed_v1/pairs.csv"
REPORT=require_report_output(Path("results/mi_evidence_interventions_001_3seed_v1/clean_replay_audit.json")).parent
TEACHERS=("cbramod","mirepnet","neurogpt")
STUDENTS=("ifnet","eegnet","adfcnn")

def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def ck(ok,msg):
    if not ok:raise ValueError(msg)
def read(p):
    with Path(p).open(newline="") as f:return list(csv.DictReader(f))
def js(p):return json.loads(Path(p).read_text())
def main():
    while not (ROOT/"completion.json").exists():
        print("WAIT completion",flush=True);time.sleep(30)
    patch=ROOT/"patches/mirepnet_s2_seed666"
    while not (patch/"patch_manifest.json").exists():
        print("WAIT patch",flush=True);time.sleep(30)
    pm=js(patch/"patch_manifest.json")
    ck(pm["status"]=="PASS" and pm["original_completion_sha256"]==sha(ROOT/"completion.json"),"Patch identity")
    for name,digest in pm["files"].items():ck(sha(patch/name)==digest,"Patch file SHA "+name)
    done=js(ROOT/"completion.json")
    ck(done["status"]=="PASS" and done["folds"]==27 and done["model_replays"]==162,"Completion identity")
    ck(done["no_outer_test"] and done["no_source_csv"],"Scope")
    for name,digest in done["outputs"].items():ck(sha(ROOT/name)==digest,"Global output SHA "+name)
    original=read(OLD)
    ck(len(original)==3402,"Original pair count")
    old_by_key={(int(r["subject"]),int(r["seed"]),r["teacher"],r["student"],r["uid"]):r for r in original}
    ck(len(old_by_key)==3402,"Duplicate original pairs")
    counts=Counter();fold_rows=[];seen=set()
    for seed in (666,667,668):
        for subject in range(1,10):
            d=ROOT/"runs/BNCI2014001"/f"s{subject}_seed{seed}"
            audit=js(d/"fold_audit.json")
            ck(sha(d/"fold_audit.json")==done["fold_audits"][f"s{subject}_seed{seed}"],"Fold audit SHA")
            ck(audit["status"]=="PASS" and audit["no_outer_test"] and audit["no_source_csv"],"Fold scope")
            data={};max_clean=0.;max_old=0.;max_sd=0.
            for model in TEACHERS+STUDENTS:
                md=patch/"runs/BNCI2014001/s2_seed666" if (subject,seed,model)==(2,666,"mirepnet") else d
                marker=js(md/(model+".complete.json"))
                for name,digest in marker.items():ck(sha(md/name)==digest,"Model SHA "+name)
                info=js(md/(model+".json"))
                ck(info["status"]=="PASS" and info["zero_exact_logits"] and info["state_unchanged_after_eval"],"Model audit")
                with np.load(md/(model+".npz"),allow_pickle=False) as z:
                    student=model in STUDENTS
                    kind="fused" if student else "main"
                    train=z["train_"+kind+"_logits"]
                    clean=z["clean_"+kind+"_logits"]
                    zero=z["zero_"+kind+"_logits"]
                    variant=z["val_"+kind+"_logits"][:,0]
                    err=float(np.max(np.abs(variant-clean)));max_clean=max(max_clean,err)
                    ck(err<=1e-5 and np.array_equal(variant.argmax(-1),clean.argmax(-1)),"Clean variant")
                    ck(np.array_equal(zero,clean),"Zero equality")
                    sd=max(.1,float((train[:,1]-train[:,0]).std(ddof=0)))
                    delta=abs(sd-float(z["scale_sd"]));max_sd=max(max_sd,delta)
                    ck(delta<=1e-7,"Scale mismatch")
                    uids=z["val_uids"].astype(str);ys=z["val_y"]
                    ck(len(uids)==14 and len(set(uids))==14,"UID count")
                    data[model]={u:(int(y),logit.copy()) for u,y,logit in zip(uids,ys,clean)}
            n=0
            for t in TEACHERS:
                for s in STUDENTS:
                    ck(set(data[t])==set(data[s]),"Pair UID alignment")
                    for u,(y,tl) in data[t].items():
                        sy,sl=data[s][u];key=(subject,seed,t,s,u)
                        ck(y==sy and key in old_by_key and key not in seen,"Pair identity")
                        seen.add(key);r=old_by_key[key]
                        ck(y==int(r["true_label"]),"Pair label")
                        for scores,prefix in ((tl,"t"),(sl,"s")):
                            ref=np.array([float(r[prefix+"_logit_0"]),float(r[prefix+"_logit_1"])])
                            delta=float(np.max(np.abs(scores-ref)));max_old=max(max_old,delta)
                            ck(delta<=1e-5 and int(scores.argmax())==int(ref.argmax()),"Pair clean logits")
                        tc=int(tl.argmax())==y;sc=int(sl.argmax())==y
                        ck(tc==bool(int(r["teacher_correct"])) and sc==bool(int(r["student_correct"])),"Pair correctness")
                        group="both_correct" if tc and sc else "teacher_only" if tc else "student_only" if sc else "both_wrong"
                        ck(r["group"]==group,"Frozen group label mismatch")
                        counts[group]+=1;n+=1
            fold_rows.append(dict(subject=subject,seed=seed,pairs=n,max_clean_variant_error=max_clean,
                                  max_old_pair_logit_error=max_old,max_scale_error=max_sd))
    ck(len(seen)==len(old_by_key),"Pair coverage")
    ck(counts==Counter(both_correct=1835,teacher_only=706,student_only=499,both_wrong=362),"Four cell counts "+str(counts))
    REPORT.mkdir(parents=True,exist_ok=True)
    with (REPORT/"clean_replay_audit_by_fold.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(fold_rows[0]));w.writeheader();w.writerows(fold_rows)
    report=dict(status="PASS",folds=27,models=162,pairs=len(seen),groups=dict(counts),
                max_old_pair_logit_error=max(r["max_old_pair_logit_error"] for r in fold_rows),
                max_clean_variant_error=max(r["max_clean_variant_error"] for r in fold_rows),
                max_scale_error=max(r["max_scale_error"] for r in fold_rows),no_outer_test=True,
                completion_sha256=sha(ROOT/"completion.json"),patch_manifest_sha256=sha(patch/"patch_manifest.json"))
    (REPORT/"clean_replay_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print("CLEAN_GROUP_AUDIT_PASS",json.dumps(report),flush=True)
if __name__=="__main__":main()
