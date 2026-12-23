"""EEGNet diagnostics and exploratory matched IFNet contrast differences."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[key]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import csv
import numpy as np
from sklearn.metrics import roc_auc_score
from experiments.bidir import wcc_selective_c_eegnet_20261217 as p
from experiments.bidir.report_wcc_selective_c_eegnet_20261217 import OUT,ba,stats,CONTRASTS

def write(name,rows):
    with (OUT/name).open("w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    jobs=p.a.jobs()
    p.check(all(p.valid(j) and p.old.valid(j) for j in jobs),"Incomplete")
    eeg={}; ifn={}; p300=[]; scales=[]; shapes=[]; checks=[]; native=[]
    hist_manifest=p.a.read(p.b.ROOT/"manifest.json")
    hist_id=p.f.digest(hist_manifest)
    for ds,s,z in jobs:
        folder=p.folder((ds,s,z)); rec=p.a.read(folder/"evaluation.json")
        job=(ds,s,z)
        p.check(p.b.valid(job,hist_id),"Missing historical native result")
        hist=p.a.read(p.b.directory(job)/"evaluation.json")
        hcfg=hist_manifest["parameters"]["tasks"][ds]["eegnet"]["native"]["student"]
        p.check(hist["source"]==rec["source"] and p.f.digest(hist["train"])==rec["train_uid_sha"] and
                p.f.digest(hist["val"])==rec["val_uid_sha"] and hist["orders_sha"]==rec["orders_sha"] and
                hist["students"]["eegnet"]["trace"]==rec["student"] and hcfg==rec["student_recipe"]["student"],
                "Historical native identity mismatch")
        with np.load(folder/"predictions.npz",allow_pickle=False) as d, np.load(p.old.folder((ds,s,z))/"predictions.npz",allow_pickle=False) as old:
            p.check(np.array_equal(d["uids"],old["uids"]) and np.array_equal(d["y"],old["y"]) and
                np.array_equal(d["train_uids"],old["train_uids"]) and np.array_equal(d["train_y"],old["train_y"]) and
                np.array_equal(d["oof_teacher"],old["oof_teacher"]) and np.array_equal(d["mask_D"],old["mask_D"]),"Teacher identity mismatch")
            with np.load(p.b.directory(job)/"predictions.npz",allow_pickle=False) as h:
                p.check(np.array_equal(h["uids"],d["uids"]) and np.array_equal(h["y"],d["y"]),"Historical validation mismatch")
                native.append(dict(dataset=ds,subject=s,seed=z,native_ba=ba(h["y"],h["eegnet_native"]),
                    A_main_ba=ba(d["y"],d["A_main"]),A_fusion_ba=ba(d["y"],d["A_fusion"])))
            checks.append(dict(dataset=ds,subject=s,seed=z,teacher_oof_exact=True,teacher_mask_exact=True,
                historical_native_identity=True,
                eegnet_temporal_positions=rec["temporal_logits_shape"][-1],head_lr=rec["arms"]["C"]["head_lr"],
                updates=rec["arms"]["C"]["updates"],feature_channels=16,effective_native_ce=1,
                effective_aggregate_ce=1,configured_aux_ce_weight=rec["student_recipe"]["module"]["aux_ce_weight"],
                optimizer=rec["student_recipe"]["student"]["optimizer"],
                lr=rec["student_recipe"]["student"]["lr"],batch=rec["student_recipe"]["student"]["batch_size"]))
            for arm in ("A","C","D","E","F"):
                eeg[ds,s,z,arm]=ba(d["y"],d[arm+"_fusion"])
                ifn[ds,s,z,arm]=ba(old["y"],old[arm+"_fusion"])
                if ds=="BNCI2014008":
                    score=d[arm+"_main"]; pred=score.argmax(1); y=d["y"]
                    p300.append(dict(subject=s,seed=z,arm=arm,ba=ba(y,score),
                        target_recall=100*(pred[y==0]==0).mean(),nontarget_recall=100*(pred[y==1]==1).mean(),
                        auroc=100*roc_auc_score(y==0,score[:,0]-score[:,1])))
            for arm in ("E","F"):
                ar=rec["arms"][arm]
                if ar["selected"]>0: scales.append(dict(dataset=ds,arm=arm,scale=ar["scale"]))
    write("teacher_and_student_audit.csv",checks)
    write("historical_native_reference.csv",native)
    rows=[]; seedrows=[]; subjrows=[]
    for ds in ("BNCI2014001","BNCI2014008","Nakanishi2015"):
        subjects=sorted({s for d,s,z in jobs if d==ds})
        for u,v in CONTRASTS:
            def dd(s,z):
                return (eeg[ds,s,z,u]-eeg[ds,s,z,v])-(ifn[ds,s,z,u]-ifn[ds,s,z,v])
            vals=[np.mean([dd(s,z) for z in (666,667,668)]) for s in subjects]
            rows.append(dict(dataset=ds,contrast=u+"-"+v,**stats(vals)))
            for s,val in zip(subjects,vals): subjrows.append(dict(dataset=ds,contrast=u+"-"+v,subject=s,difference_of_differences=val))
            for z in (666,667,668):
                seedrows.append(dict(dataset=ds,contrast=u+"-"+v,seed=z,**stats([dd(s,z) for s in subjects])))
    write("eegnet_minus_ifnet_contrasts.csv",rows)
    write("eegnet_minus_ifnet_subjects.csv",subjrows); write("eegnet_minus_ifnet_seeds.csv",seedrows)
    summary=[]
    for arm in ("A","C","D","E","F"):
        for metric in ("ba","target_recall","nontarget_recall","auroc"):
            vals=[np.mean([r[metric] for r in p300 if r["subject"]==s and r["arm"]==arm]) for s in range(1,9)]
            summary.append(dict(arm=arm,metric=metric,**stats(vals)))
    write("p300_main_summary.csv",summary)
    scale_summary=[]
    for ds in ("BNCI2014001","BNCI2014008","Nakanishi2015"):
        for arm in ("E","F"):
            vals=[r["scale"] for r in scales if r["dataset"]==ds and r["arm"]==arm]
            scale_summary.append(dict(dataset=ds,arm=arm,nonempty=len(vals),median=float(np.median(vals)) if vals else "",
                maximum=float(max(vals)) if vals else ""))
    write("nonempty_scale_summary.csv",scale_summary)
    print("SUPPLEMENT VERIFIED",len(checks),flush=True)

if __name__=="__main__": main()
