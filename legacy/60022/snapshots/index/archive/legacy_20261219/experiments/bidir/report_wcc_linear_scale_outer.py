"""Export scale-only and equal-fusion comparisons from frozen outer logits."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
import argparse,csv,json,math
from collections import defaultdict
import numpy as np
from scipy.stats import t as student_t
from experiments.bidir import wcc_linear_scale_outer as p
from experiments.bidir.report_wcc_linear_grid import metric
OUT=p.REPORT
ALPHA={"BNCI2014001":.8,"BNCI2014008":0.,"Nakanishi2015":.7}
def write(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def interval(x):
    x=np.asarray(x,dtype=float);m=float(x.mean())
    h=float(student_t.ppf(.975,len(x)-1)*x.std(ddof=1)/math.sqrt(len(x))) if len(x)>1 else float("nan")
    return m,m-h,m+h
def main(dataset=None):
    OUT.mkdir(parents=True,exist_ok=True)
    doc=p.read(p.ROOT/"manifest.json");identity=p.f.digest(doc)
    rows=[];stats=[]
    for job in p.jobs():
        t,d,s,z=job
        if dataset and d!=dataset:continue
        p.check(p.valid(job,identity),"missing scale "+str(job))
        rec=p.read(p.folder(job)/"evaluation.json")
        source=p.original(job).folder(job)
        p.check(rec["source_completion_sha"]==p.f.sha(source/"completion.json"),"source changed")
        with np.load(source/"predictions.npz",allow_pickle=False) as a:
            y=a["y"];teacher=metric(y,a["teacher"])
            for name in p.grid.STUDENTS:
                st=rec["students"][name]["calibration"];scale=st["scale"]
                p.check(np.isfinite(scale) and scale>0,"invalid scale")
                raw_main=a[name+"_main"];raw_aux=a[name+"_aux"]
                main=raw_main.astype(np.float64);aux=raw_aux.astype(np.float64)
                ce=metric(y,a[name+"_ce"]);alpha=ALPHA[d]
                scores=dict(raw_equal=metric(y,.5*raw_main+.5*raw_aux),scaled_equal=metric(y,.5*main+.5*scale*aux),
                    raw_frozen=metric(y,(1-alpha)*raw_main+alpha*raw_aux),
                    scaled_frozen=metric(y,(1-alpha)*main+alpha*scale*aux))
                base=dict(dataset=d,teacher=t,student=name,subject=s,seed=z,alpha=alpha,
                    scale=scale,teacher_ba_pct=teacher,ce_ba_pct=ce)
                rows.append(dict(**base,**{k+"_ba_pct":v for k,v in scores.items()},
                    scale_effect_equal_pp=scores["scaled_equal"]-scores["raw_equal"],
                    scale_effect_frozen_pp=scores["scaled_frozen"]-scores["raw_frozen"],
                    delta_scaled_equal_vs_ce_pp=scores["scaled_equal"]-ce,source=str(source)))
                stats.append(dict(dataset=d,teacher=t,student=name,subject=s,seed=z,**st,
                    main_replay_max_abs=rec["students"][name]["parity"]["main"]["max_abs"],
                    aux_replay_max_abs=rec["students"][name]["parity"]["aux"]["max_abs"]))
    keys={(r["dataset"],r["teacher"],r["student"],r["subject"],r["seed"]) for r in rows}
    ds=[dataset] if dataset else list(ALPHA)
    counts={"BNCI2014001":9,"BNCI2014008":8,"Nakanishi2015":10}
    expected={(d,t,n,s,z) for d in ds for t in p.grid.TEACHERS for n in p.grid.STUDENTS
              for s in range(1,counts[d]+1) for z in p.grid.old.SEEDS}
    p.check(keys==expected and len(keys)==len(rows),"coverage mismatch")
    groups=defaultdict(list)
    for r in rows:groups[(r["dataset"],r["teacher"],r["student"])].append(r)
    summaries=[];seedrows=[];contrasts=[]
    methods=("raw_equal","scaled_equal","raw_frozen","scaled_frozen")
    for (d,t,n),rr in sorted(groups.items()):
        for contrast,left,right in (("scale_at_equal","scaled_equal","raw_equal"),
                ("scale_at_frozen","scaled_frozen","raw_frozen"),
                ("equal_vs_frozen_raw","raw_equal","raw_frozen"),
                ("equal_vs_frozen_scaled","scaled_equal","scaled_frozen")):
            bysub=defaultdict(list)
            for r in rr:bysub[r["subject"]].append(r[left+"_ba_pct"]-r[right+"_ba_pct"])
            delta=[float(np.mean(v)) for v in bysub.values()]
            mean,lo,hi=interval(delta)
            contrasts.append(dict(dataset=d,teacher=t,student=n,contrast=contrast,n_subjects=len(bysub),
                delta_pp=mean,ci95_low_pp=lo,ci95_high_pp=hi,wins=sum(v>1e-9 for v in delta),
                ties=sum(abs(v)<=1e-9 for v in delta),losses=sum(v< -1e-9 for v in delta)))
        for method in methods:
            bysub=defaultdict(list)
            for r in rr:bysub[r["subject"]].append(r[method+"_ba_pct"]-r["ce_ba_pct"])
            delta=[float(np.mean(v)) for v in bysub.values()]
            mean,lo,hi=interval(delta)
            summaries.append(dict(dataset=d,teacher=t,student=n,method=method,n_subjects=len(bysub),
                teacher_ba_pct=np.mean([r["teacher_ba_pct"] for r in rr]),
                ce_ba_pct=np.mean([r["ce_ba_pct"] for r in rr]),ba_pct=np.mean([r[method+"_ba_pct"] for r in rr]),
                delta_vs_ce_pp=mean,ci95_low_pp=lo,ci95_high_pp=hi,wins=sum(v>1e-9 for v in delta),
                ties=sum(abs(v)<=1e-9 for v in delta),losses=sum(v< -1e-9 for v in delta)))
            for seed in p.grid.old.SEEDS:
                x=[r for r in rr if r["seed"]==seed]
                seedrows.append(dict(dataset=d,teacher=t,student=n,method=method,seed=seed,
                    ba_pct=np.mean([r[method+"_ba_pct"] for r in x]),ce_ba_pct=np.mean([r["ce_ba_pct"] for r in x])))
    suffix="_"+dataset if dataset else ""
    for name,data in (("fold_metrics",rows),("calibration_statistics",stats),("summary",summaries),("seed_summary",seedrows),("paired_contrasts",contrasts)):
        write(OUT/(name+suffix+".csv"),data)
    (OUT/("coverage"+suffix+".json")).write_text(json.dumps(dict(expected=len(expected),completed=len(rows),unique=len(keys)),indent=2))
    lines=["# C 校准尺度匹配外测","",
      "尺度仅由校准 logits 的全局标准差计算。主口径为等权融合，冻结权重作为尺度单因素对照。BA 单位为百分比，差值为百分点。95% 区间按被试先平均三种子后计算，为描述性配对 t 区间。","",
      "|任务|教师|学生|方法|BA|CE|差值 [95% CI]|胜/平/负|","|---|---|---|---|---:|---:|---:|---:|"]
    for r in summaries:
        lines.append(f'|{r["dataset"]}|{r["teacher"]}|{r["student"]}|{r["method"]}|{r["ba_pct"]:.2f}|{r["ce_ba_pct"]:.2f}|{r["delta_vs_ce_pp"]:+.2f} [{r["ci95_low_pp"]:+.2f}, {r["ci95_high_pp"]:+.2f}]|{r["wins"]}/{r["ties"]}/{r["losses"]}|')
    (OUT/("report"+suffix+".md")).write_text("\n".join(lines)+"\n")
    print("exported",len(rows),OUT,flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--dataset",choices=list(ALPHA));v=a.parse_args();main(v.dataset)

