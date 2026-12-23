"""Summarize matched frozen outer-test predictions; no fitting or selection."""
import csv
from collections import defaultdict
import numpy as np
from scipy.stats import t
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from experiments.bidir import wcc_mlp_outer_v1 as p
from experiments.storage import REPORTS_ROOT, require_report_output

def main():
    identity=p.f.digest(p.read(p.ROOT/"manifest.json"))
    rows=[]
    for job in p.jobs():
        p.check(p.valid(job,identity),"incomplete report")
        d,s,z=job; folder=p.folder(job)
        with np.load(folder/"predictions.npz",allow_pickle=False) as a:
            y=a["y"]; alpha=p.read(folder/"evaluation.json")["alpha"]
            for method,prefix in (("Linear","baseline_"),("GELU MLP","")):
                main=a[prefix+"main"]; aux=a[prefix+"aux"]
                for head,logits in (("main",main),("aux",aux),("fusion",(1-alpha)*main+alpha*aux)):
                    pred=logits.argmax(1)
                    rows.append(dict(dataset=d,subject=s,seed=z,method=method,head=head,alpha=alpha,
                        BA=100*balanced_accuracy_score(y,pred),Accuracy=100*accuracy_score(y,pred)))
    out=require_report_output(REPORTS_ROOT/"wcc_linear_mlp_outer_v1"/"report.md").parent; out.mkdir(parents=True,exist_ok=True)
    with (out/"fold_metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    lookup={(r["dataset"],r["subject"],r["seed"],r["method"],r["head"]):r for r in rows}
    contrasts=[]; summary=[]
    for d in p.old.DATASETS:
        subjects=sorted({r["subject"] for r in rows if r["dataset"]==d})
        for head in ("main","aux","fusion"):
            for metric in ("BA","Accuracy"):
                byseed={}; diffs=[]
                for s in subjects:
                    sd=[]
                    for z in p.old.SEEDS:
                        a=lookup[d,s,z,"Linear",head][metric]; b=lookup[d,s,z,"GELU MLP",head][metric]
                        sd.append(b-a); byseed.setdefault(z,[]).append(b-a)
                        contrasts.append(dict(dataset=d,subject=s,seed=z,head=head,metric=metric,linear=a,mlp=b,difference=b-a))
                    diffs.append(float(np.mean(sd)))
                n=len(diffs); mean=float(np.mean(diffs)); half=float(t.ppf(.975,n-1)*np.std(diffs,ddof=1)/np.sqrt(n))
                vals=lambda m:float(np.mean([r[metric] for r in rows if r["dataset"]==d and r["head"]==head and r["method"]==m]))
                summary.append(dict(dataset=d,head=head,metric=metric,subjects=n,linear=vals("Linear"),mlp=vals("GELU MLP"),
                    difference=mean,ci_low=mean-half,ci_high=mean+half,wins=sum(v>1e-10 for v in diffs),
                    ties=sum(abs(v)<=1e-10 for v in diffs),losses=sum(v < -1e-10 for v in diffs),
                    **{f"seed_{z}_difference":float(np.mean(byseed[z])) for z in p.old.SEEDS}))
    for name,data in (("paired_folds.csv",contrasts),("summary.csv",summary)):
        with (out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    lines=["# C 聚合层外测比较", "", "NeuroGPT → EEGNet；原 v4 固定融合权重。差值为 GELU MLP 减 Linear，单位为百分点。", "",
           "95% 区间为先按被试平均三种子后，基于被试配对差的描述性 t 区间。", "",
           "| 数据集 | 头 | 指标 | Linear | MLP | 差值 | 95% 区间 | 胜/平/负 |", "|---|---|---|---:|---:|---:|---|---|"]
    for r in summary:
        lines.append(f"| {r['dataset']} | {r['head']} | {r['metric']} | {r['linear']:.2f} | {r['mlp']:.2f} | {r['difference']:+.2f} | [{r['ci_low']:.2f}, {r['ci_high']:.2f}] | {r['wins']}/{r['ties']}/{r['losses']} |")
    (out/"report.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__": main()
