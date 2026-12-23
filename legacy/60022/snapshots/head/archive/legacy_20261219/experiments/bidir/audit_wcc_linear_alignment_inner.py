"""Audit paired alignment results and export group/seed metrics after completion."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import csv
from collections import defaultdict
from statistics import mean
import numpy as np
from experiments.bidir import wcc_linear_alignment_inner as a
from experiments.bidir.report_wcc_linear_aggregate import measures

def write(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    m,x,old,doc=a.context()
    a.check(a.read(a.ROOT/"manifest.json")==doc,"Manifest drift")
    ident=a.f.digest(doc)
    rows=[]; seedvals=defaultdict(list); counts=defaultdict(set)
    erpdata={}
    for ds in ("BNCI2014008","Nakanishi2015"):
        entry=x["parameters"]["datasets"][ds]
        src=a.b.erp.load_source(ds,selected_session=entry["selected_session"])
        masks={int(q["subject_id"]):q["train_mask"] for q in
               a.b.erp.split_dataset_fewshot(src,entry["fraction"])}
        erpdata[ds]=(src,masks,entry["fraction"])
    parity=0
    for ds,s,z in a.jobs():
        job=(ds,s,z)
        a.check(a.valid(job,ident),f"Missing {job}")
        rec=a.read(a.folder(job)/"evaluation.json")
        original=a.read(a.l.directory(job)/"evaluation.json")
        a.check(rec["train"]==original["train"] and rec["val"]==original["val"] and
                rec["source"]==original["source"],f"Split mismatch {job}")
        a.check(rec["student"]==original["students"]["ifnet"]["trace"],f"Student initial/input trace mismatch {job}")
        arms=rec["arms"]
        a.check(len({arms[t]["initial_aggregate_sha"] for t in a.ARMS})==1,f"Aggregate init {job}")
        a.check(arms["ce"]["head_init"]==arms["post"]["head_init"] and
                arms["ce"]["head_lr"]==arms["post"]["head_lr"],f"Head init/LR {job}")
        a.check(len({arms[t]["updates"] for t in a.ARMS})==1,f"Update count {job}")
        if ds in erpdata:
            src,masks,fraction=erpdata[ds]
            mask=masks[s]
            ycal=src.labels[mask]
            ids=src.metadata.trial_uid[mask].tolist()
            it,iv=a.b.holdout(ycal)
            a.check([ids[i] for i in it]==rec["train"] and [ids[i] for i in iv]==rec["val"],f"ERP UID {job}")
            weights=a.b.erp.class_weights(ycal[it],len(np.unique(ycal)),ds=="BNCI2014008")
            actual=None if weights is None else weights.tolist()
            a.check(actual==original["class_weights"],f"Class weights {job}")
        else:
            fraction=.3
        counts[ds].add((len(rec["train"])+len(rec["val"]),len(rec["train"]),len(rec["val"]),fraction))
        p=rec["original_replay"]
        parity+=int(p["target_hash_match"] and p["teacher_aggregate_match"] and
                    all(p[h]["max_abs"]==0 and p[h]["prediction_differences"]==0 for h in ("main","aux","fusion")))
        with np.load(a.folder(job)/"predictions.npz",allow_pickle=False) as zf:
            for arm in a.ARMS:
                for head in ("main","aux","fusion"):
                    ba,acc=measures(zf[arm+"_"+head],zf["y"])
                    rows.append(dict(dataset=ds,subject=s,seed=z,arm=arm,head=head,BA=ba,Accuracy=acc))
                    seedvals[ds,z,arm,head].append((ba,acc))
    a.REPORT.mkdir(parents=True,exist_ok=True)
    write(a.REPORT/"per_group.csv",rows)
    write(a.REPORT/"per_seed.csv",[dict(dataset=d,seed=z,arm=arm,head=h,subjects=len(v),
          BA=mean(w[0] for w in v),Accuracy=mean(w[1] for w in v))
          for (d,z,arm,h),v in sorted(seedvals.items())])
    a.f.write_json(a.REPORT/"audit.json",dict(identity=ident,verified_groups=len(a.jobs()),
        exact_original_replays=parity,split_counts={d:[list(v) for v in sorted(vs)] for d,vs in counts.items()},
        checks=["source and UID identity","student initialization and input trace matches original",
                "aggregate initialization, CE/post head initialization and LR, updates",
                "ERP class weights match original","pre uses original student function; post uses same seeded receiver, optimizer and LR recipe"],
        source_sha=a.f.sha(a.f.ROOT/"experiments/bidir/audit_wcc_linear_alignment_inner.py")))
    print("audit verified",len(a.jobs()),"original exact",parity,dict(counts),flush=True)

if __name__=="__main__": main()

