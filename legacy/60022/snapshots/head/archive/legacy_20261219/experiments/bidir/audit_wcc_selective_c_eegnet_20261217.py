"""Read-only selection diagnostics for completed selective WCC runs."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[key]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import csv
from collections import defaultdict
import numpy as np
from sklearn.model_selection import StratifiedKFold
from experiments.bidir import wcc_selective_c_eegnet_20261217 as p
from experiments.storage import REPORTS_ROOT,require_report_output
OUT=require_report_output(REPORTS_ROOT/"wcc_selective_c_eegnet_20261217"/"report.md").parent

def write(name,rows):
    with (OUT/name).open("w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    jobs=p.a.jobs()
    p.check(all(p.valid(j) for j in jobs),"Incomplete")
    rows=[]; parity=[]
    for ds,s,z in jobs:
        out=p.folder((ds,s,z)); rec=p.a.read(out/"evaluation.json")
        with np.load(out/"predictions.npz",allow_pickle=False) as d:
            y=d["train_y"]; ids=d["train_uids"].astype(str).tolist(); val=d["uids"].astype(str).tolist()
            p.check(len(ids)==len(set(ids)) and not set(ids)&set(val),"Outer UID overlap")
            cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=z)
            coverage=np.zeros(len(y),int)
            for i,(tr,te) in enumerate(cv.split(np.zeros(len(y)),y)):
                p.check(not set(tr)&set(te),"Inner row overlap")
                p.check(p.f.digest([ids[j] for j in tr])==rec["oof_folds"][i]["train"] and
                        p.f.digest([ids[j] for j in te])==rec["oof_folds"][i]["held"],"Inner UID drift")
                coverage[te]+=1
            p.check(np.all(coverage==1),"Coverage")
            masks={a:d["mask_"+a] for a in ("D","E","F")}
            full=d["full_teacher_correct"]; oof=d["oof_teacher"].argmax(1)==y
            p.check(np.array_equal(masks["D"],oof),"Teacher selection")
            p.check(np.array_equal(masks["E"],oof & (d["oof_student"].argmax(1)!=y)),"Student selection")
            e=masks["E"]; rand=masks["F"]; overlap=int((e & rand).sum()); union=int((e | rand).sum())
            p.check(e.sum()==rand.sum(),"Random count")
            for arm,mask in masks.items():
                ar=rec["arms"][arm]; n=int(mask.sum())
                if n==0:
                    for head in ("main","aux","fusion"):
                        selected=d[arm+"_"+head]; base=d["A_"+head]
                        parity.append(dict(dataset=ds,subject=s,seed=z,arm=arm,head=head,
                            exactly_equal=bool(np.array_equal(selected,base)),
                            max_abs=float(np.max(np.abs(selected-base))),
                            changed_predictions=int((selected.argmax(1)!=base.argmax(1)).sum())))
                p.check(np.isfinite(ar["scale"]) and (n>0 or ar["scale"]==0),"Invalid empty scale")
                rows.append(dict(dataset=ds,subject=s,seed=z,arm=arm,n_train=len(y),selected=n,
                    selected_target0=int((mask & (y==0)).sum()),full_teacher_correct=int((mask & full).sum()),
                    oof_teacher_correct=int((mask & oof).sum()),ef_intersection=overlap,ef_union=union,
                    ef_jaccard=overlap/union if union else "",scale=ar["scale"]))
    write("selection_detail.csv",rows)
    summary=[]
    for ds in sorted(set(r["dataset"] for r in rows)):
        for arm in ("D","E","F"):
            rr=[r for r in rows if r["dataset"]==ds and r["arm"]==arm]
            n=np.array([r["selected"] for r in rr]); total=int(n.sum())
            summary.append(dict(dataset=ds,arm=arm,folds=len(rr),selected_total=total,
                selected_min=int(n.min()),selected_max=int(n.max()),selected_mean=float(n.mean()),
                selected_median=float(np.median(n)),empty=int((n==0).sum()),at_most_1=int((n<=1).sum()),
                at_most_3=int((n<=3).sum()),target0_fraction=sum(r["selected_target0"] for r in rr)/total if total else "",
                full_teacher_correct_fraction=sum(r["full_teacher_correct"] for r in rr)/total if total else "",
                oof_teacher_correct_fraction=sum(r["oof_teacher_correct"] for r in rr)/total if total else "",
                ef_intersection=sum(r["ef_intersection"] for r in rr),
                ef_union=sum(r["ef_union"] for r in rr),
                ef_jaccard=sum(r["ef_intersection"] for r in rr)/sum(r["ef_union"] for r in rr) if sum(r["ef_union"] for r in rr) else ""))
    write("selection_summary.csv",summary)
    if parity:
        write("empty_mask_parity.csv",parity)
    else:
        (OUT/"empty_mask_parity.csv").write_text("dataset,subject,seed,arm,head,exactly_equal,max_abs,changed_predictions\n")
    print("SELECTION AUDIT",len(jobs),flush=True)

if __name__=="__main__": main()
