"""Export fixed MI-001 mutual results with subject-paired uncertainty."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"): os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import csv,json
from pathlib import Path
import numpy as np
from scipy.stats import t
from experiments.storage import REPORTS_ROOT,require_report_output
from experiments.bidir import mi001_csp_mutual_train as p
from experiments.bidir import mi001_csp_features as old
OUT=REPORTS_ROOT/"mi001_csp_mutual_43_101_v1"
def write(name,rows):
    path=require_report_output(OUT/name);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def metrics(y,z):
    pred=z.argmax(1)
    return dict(ba_pct=100*np.mean([np.mean(pred[y==c]==c) for c in (0,1)]),acc_pct=100*np.mean(pred==y))
def interval(d):
    d=np.asarray(d);m=float(d.mean());h=float(t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d)))
    return m,m-h,m+h
def main():
    folds=[];diag=[];sources=[]
    for s,z in old.JOBS:
      ab={}
      for m in p.BIG+p.SMALL:
        bp=p.folder(dict(arm="B",model=m,subject=s,seed=z))
        bj=dict(arm="B",model=m,subject=s,seed=z)
        if not p.valid(bj): raise ValueError("Incomplete B")
        with np.load(bp/"B.npz",allow_pickle=False) as d: by=d["test_y"];bl=d["test_logits"]
        src=old.ROOT/"features"/f"s{s}_seed{z}"/(m+".npz")
        with np.load(src,allow_pickle=False) as d:
          if not np.array_equal(by,d["test_y"]): raise ValueError("A/B labels differ")
          a=metrics(by,d["test_logits"])
        ab[m]=(a,metrics(by,bl),str(src),str(bp/"B.npz"))
      for big in p.BIG:
       for small in p.SMALL:
        for arm in "ABCDEF":
          if arm in "AB":
            sides=[(side,m,ab[m][0 if arm=="A" else 1],ab[m][2 if arm=="A" else 3]) for side,m in (("big",big),("small",small))]
          else:
            job=dict(arm=arm,big=big,small=small,subject=s,seed=z)
            if not p.valid(job): raise ValueError("Incomplete "+str(job))
            path=p.folder(job)/(arm+".npz")
            with np.load(path,allow_pickle=False) as d:
              y=d["test_y"]
              sides=[(side,m,metrics(y,d[side+"_test_logits"]),str(path)) for side,m in (("big",big),("small",small))]
              if arm=="F":
                qb=d["diagnostic_big_quality"];qs=d["diagnostic_small_quality"];base=d["diagnostic_baseline"]
                for side in ("big","small"):
                  w=d["diagnostic_"+side+"_weights"]
                  for k,label in enumerate(("cls","mu","beta")):
                    diag.append(dict(big=big,small=small,subject=s,seed=z,side=side,component=label,
                      mean_weight=float(w[...,k].mean()),effective_weight=float((w[...,k]*np.minimum(.5,np.maximum(0,(np.arange(1,101)-5)*.1))[:,None]).mean()),zero_fraction=float((w[...,k]==0).mean()),
                      both_suppressed_fraction=float(((qb[...,k]>=base[...,k])&(qs[...,k]>=base[...,k])).mean()),
                      receiver_quality=float((qb if side=="big" else qs)[...,k].mean()),
                      donor_quality=float((qs if side=="big" else qb)[...,k].mean()),
                      baseline=float(base[...,k].mean())))
          for side,m,met,src in sides:
            a,b,_,_=ab[m]
            folds.append(dict(big=big,small=small,arm=arm,side=side,model=m,subject=s,seed=z,**met,
              delta_A_ba=met["ba_pct"]-a["ba_pct"],delta_B_ba=met["ba_pct"]-b["ba_pct"],
              delta_A_acc=met["acc_pct"]-a["acc_pct"],delta_B_acc=met["acc_pct"]-b["acc_pct"],source=src))
    write("fold_metrics.csv",folds)
    write("f_diagnostics.csv",diag)
    dg={}
    for r in diag:
      k=tuple(r[n] for n in ("big","small","side","component"))
      dg.setdefault(k,[]).append(r)
    dgfields=("mean_weight","effective_weight","zero_fraction","both_suppressed_fraction","receiver_quality","donor_quality","baseline")
    write("f_summary.csv",[dict(zip(("big","small","side","component"),k),**{v:float(np.mean([r[v] for r in rr])) for v in dgfields}) for k,rr in dg.items()])
    keys=("big","small","arm","side","model")
    vals=("ba_pct","acc_pct","delta_A_ba","delta_B_ba","delta_A_acc","delta_B_acc")
    def aggregate(rows,ks):
      groups={}
      for r in rows: groups.setdefault(tuple(r[k] for k in ks),[]).append(r)
      return [dict(zip(ks,key),**{k:float(np.mean([r[k] for r in rr])) for k in vals}) for key,rr in groups.items()]
    subjects=aggregate(folds,keys+("subject",));seeds=aggregate(folds,keys+("seed",))
    summary=aggregate(subjects,keys)
    write("subject_metrics.csv",subjects);write("seed_metrics.csv",seeds);write("summary.csv",summary)
    pairs=[]
    for big in p.BIG:
      for small in p.SMALL:
       for side in ("big","small"):
        for metric in ("ba_pct","acc_pct"):
         for a,b in [(x,y) for x in "BCDEF" for y in "AB" if x!=y]+[("F","E")]:
          d=[]
          for s in range(1,10):
            get=lambda arm:next(r[metric] for r in subjects if r["big"]==big and r["small"]==small and r["side"]==side and r["arm"]==arm and r["subject"]==s)
            d.append(get(a)-get(b))
          m,lo,hi=interval(d)
          pairs.append(dict(big=big,small=small,side=side,metric=metric,contrast=a+"-"+b,mean_pp=m,ci_low=lo,ci_high=hi,
                            wins=sum(v>1e-9 for v in d),ties=sum(abs(v)<=1e-9 for v in d),losses=sum(v< -1e-9 for v in d)))
       for arm,ref in [(a,b) for a in "BCDEF" for b in "AB" if a!=b]+[("F","E")]:
        for metric in ("ba_pct","acc_pct"):
          diffs=[]
          for s in range(1,10):
            def get(a,side):
              return next(r[metric] for r in subjects if r["big"]==big and r["small"]==small and r["subject"]==s and r["arm"]==a and r["side"]==side)
            diffs.append([get(arm,side)-get(ref,side) for side in ("big","small")])
          pairs.append(dict(big=big,small=small,side="both",metric=metric,contrast=arm+"-"+ref+" joint",
            mean_pp=None,ci_low=None,ci_high=None,wins=sum(all(v>1e-9 for v in d) for d in diffs),
            ties=sum(all(abs(v)<=1e-9 for v in d) for d in diffs),losses=sum(all(v< -1e-9 for v in d) for d in diffs)))
    write("pairs.csv",pairs)
    timings=[]
    signals=p.ROOT/"signals"
    for path in signals.glob("*.json"):
      r=json.loads(path.read_text())
      if not r.get("ok"): continue
      token=path.stem.split("_")[0]
      if token.isdigit(): timings.append(dict(job=json.dumps(r["job"],sort_keys=True),seconds=max(0,path.stat().st_mtime-int(token)/1e9)))
    if timings: write("timings.csv",timings)
    coverage=dict(fold_rows=len(folds),expected_fold_rows=9*3*9*6*2,subject_rows=len(subjects),seed_rows=len(seeds),summary_rows=len(summary),
      note="A/B source shared across pairs. Subject-paired t intervals use 9 subjects after averaging 3 seeds. Scores in percent, differences in percentage points. Win/tie/loss tolerance 1e-9 pp.")
    require_report_output(OUT/"coverage.json").write_text(json.dumps(coverage,indent=2)+"\n")
    lines=["# MI-001 CSP 双向互学外测","", "9人×3种子×9对。各端原生分类头独立推理。A为历史原生CE，B为独立CE+CSP，C大到小，D小到大，E双向，F动态双向。","",
      "先在被试内平均种子，再等权平均被试。A/B跨配对共享，配对区间以9名被试为单位。胜平负按1e-9个百分点容差判定。完整数值见各CSV。","",
      "|教师|学生|组|大模型BA%|小模型BA%|大模型Acc%|小模型Acc%|","|---|---|---|---:|---:|---:|---:|"]
    for b in p.BIG:
      for n in p.SMALL:
       for arm in "ABCDEF":
        rr=[r for r in summary if r["big"]==b and r["small"]==n and r["arm"]==arm]
        big=next(r for r in rr if r["side"]=="big");small=next(r for r in rr if r["side"]=="small")
        lines.append(f"|{b}|{n}|{arm}|{big['ba_pct']:.2f}|{small['ba_pct']:.2f}|{big['acc_pct']:.2f}|{small['acc_pct']:.2f}|")
    require_report_output(OUT/"report.md").write_text("\n".join(lines)+"\n")
    print("Report complete",coverage,flush=True)
if __name__=="__main__": main()

