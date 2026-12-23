"""Supplemental teacher metrics and parameter-identity audit for C search."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import csv
from collections import defaultdict
from statistics import mean
import numpy as np
from experiments.bidir import wcc_post_tune_inner as a
from experiments.bidir.report_wcc_post_tune_inner import metrics, write

def main():
    *_,doc=a.context()
    identity=a.f.digest(doc)
    a.check(a.read(a.ROOT/"manifest.json")==doc,"Manifest drift")
    rows=[]; byseed=defaultdict(list); maxdiff=0.; seconds=[]
    for job in a.jobs():
        ds,s,z=job
        a.check(a.complete(job,identity),f"Incomplete {job}")
        rec=a.read(a.folder(job)/"complete.json")
        orig=a.read(a.a.folder(job)/"evaluation.json")
        a.check(rec["student"]==orig["student"],f"Student trace drift {job}")
        a.check(rec["orders_sha"]==orig["orders_sha"],f"Order drift {job}")
        for k in ("targets_sha","aggregate_sha"):
            a.check(rec["teacher"][k]==orig["teacher"][k],f"Teacher {k} mismatch {job}")
        traces=[a.read(a.folder(job)/str(i)/"done.json")["trace"] for i in range(20)]
        for k in ("head_init","initial_aggregate_sha","head_lr","updates"):
            a.check(len({v[k] for v in traces})==1,f"{k} mismatch {job}")
        for i,v in enumerate(traces):
            a.check(abs(v["aggregate_lr"]-v["head_lr"]*a.GRID[i][3])<1e-12,f"Linear LR {job}/{i}")
        maxdiff=max(maxdiff,traces[0]["default_max_abs"])
        seconds.append(rec["seconds"])
        with np.load(a.a.folder(job)/"predictions.npz",allow_pickle=False) as old:
            ba,acc=metrics(old["teacher"],old["y"])
        rows.append(dict(dataset=ds,subject=s,seed=z,teacher_BA=ba,teacher_Accuracy=acc))
        byseed[ds,z].append((ba,acc))
    a.REPORT.mkdir(parents=True,exist_ok=True)
    write(a.REPORT/"teacher_per_group.csv",rows)
    write(a.REPORT/"teacher_per_seed.csv",[dict(dataset=d,seed=z,subjects=len(v),
         BA=mean(x[0] for x in v),Accuracy=mean(x[1] for x in v)) for (d,z),v in sorted(byseed.items())])
    a.f.write_json(a.REPORT/"paired_audit.json",dict(identity=identity,groups=81,
        default_max_abs=maxdiff,teacher_hash_matches=81,matched_initializations=81,
        matched_orders=81,matched_updates=81,matched_head_lr=81,
        linear_lr_multipliers_verified=1620,group_seconds_sum=sum(seconds),
        teacher_source="original aligned validation logits, same verified target identity",
        source_sha=a.f.sha(a.f.ROOT/"experiments/bidir/audit_wcc_post_tune_inner.py")))
    print("paired audit complete",len(rows),"default max diff",maxdiff,flush=True)

if __name__=="__main__": main()

