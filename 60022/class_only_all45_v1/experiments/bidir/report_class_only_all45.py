"""Report class-only selective bidirectional ablation against audited CSP results."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import csv, json, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import t
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from experiments.bidir import csp_all45_train as p, mi001_csp_mutual_train as old

ROOT=Path("/home/lixinli/BigSmallCollab/results")
HIST=ROOT/"csp_all45_v1"
OUT=ROOT/"class_only_all45_v1"
RUN=Path("/data1/llx/BigSmallcollab/results/bidir/class_only_all45_v1/runs")
DS=["BNCI2014001","BNCI2014001-4","BNCI2014004","BNCI2015001","AlexMI"]
ARMS=["A","B","X","Y","C","F","G","KD-gated-history"]
KEY=["dataset","big","small","arm","side","subject","seed"]
MET=["ba_pct","acc_pct"]

def read(path):
    with path.open(newline="") as f: return list(csv.DictReader(f))

def write(name, rows):
    if not rows: return
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def avg(rows,keys):
    g=defaultdict(list)
    for r in rows: g[tuple(r[k] for k in keys)].append(r)
    return [dict(zip(keys,k),**{m:float(np.mean([r[m] for r in v])) for m in MET}) for k,v in sorted(g.items())]

def score(y,l):
    pred=l.argmax(1)
    return dict(ba_pct=100*balanced_accuracy_score(y,pred),acc_pct=100*accuracy_score(y,pred))

def interval(meta,x):
    x=np.asarray(x,dtype=float); mu=float(x.mean())
    d=float(t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))
    return dict(**meta,mean_pp=mu,ci_low=mu-d,ci_high=mu+d,
                wins=int((x>1e-9).sum()),ties=int((abs(x)<=1e-9).sum()),losses=int((x< -1e-9).sum()))

def main():
    rows=read(HIST/"fold_metrics.csv")
    for r in rows:
        r["subject"]=int(r["subject"]);r["seed"]=int(r["seed"])
        for m in MET:r[m]=float(r[m])
    index={tuple(r[k] for k in KEY):r for r in rows}
    if len(index)!=len(rows): raise ValueError("Duplicate historical rows")
    checks=0; directions=[]
    for ds in DS:
      for b in p.BIG:
       for n in p.SMALL:
        for s in range(p.base.DATASETS[ds]):
         for z in p.SEEDS:
          folder=RUN/ds/(b+"_"+n)/f"s{s}_z{z}"/"G"
          meta=json.loads((folder/"result.json").read_text())
          fn=folder/"result.npz"
          if hashlib.sha256(fn.read_bytes()).hexdigest()!=meta["sha256"]:raise ValueError("G checksum")
          if meta["job"]!=dict(ds=ds,s=s,z=z,arm="G",big=b,small=n):raise ValueError("G identity")
          if ds=="BNCI2014001":
              fp=old.folder(dict(arm="F",big=b,small=n,subject=s+1,seed=z))/"F.npz"
          else:
              fp=p.folder(dict(ds=ds,s=s,z=z,arm="F",big=b,small=n))/"result.npz"
          with np.load(fn,allow_pickle=False) as g, np.load(fp,allow_pickle=False) as f:
           for k in ("train_uid","test_uid","train_y","test_y"):
            if not np.array_equal(g[k],f[k]):raise ValueError(f"G/F mismatch {ds} {b} {n} {s} {z} {k}")
           for side in ("big","small"):
            d=g[side+"_direction_diagnostics"]
            if d.shape!=(100,4) or not np.isfinite(d).all(): raise ValueError("Direction diagnostics")
            directions.append(dict(dataset=ds,big=b,small=n,subject=s,seed=z,side=side,
                mean_receive_fraction=float(d[:,0].mean()),mean_weight=float(d[:,1].mean()),
                received=int(d[:,2].sum()),exposures=int(d[:,3].sum())))
            sf=score(f["test_y"],f[side+"_test_logits"])
            h=index[ds,b,n,"F",side,s,z]
            if any(abs(sf[m]-h[m])>1e-7 for m in MET):raise ValueError("Historical F score mismatch")
            rows.append(dict(dataset=ds,big=b,small=n,arm="G",side=side,subject=s,seed=z,**score(g["test_y"],g[side+"_test_logits"])))
          checks+=1

    if checks!=1269:raise ValueError("Unexpected fold count")
    OUT.mkdir(parents=True,exist_ok=True)
    subjects=avg(rows,KEY[:-1])
    sk=["dataset","big","small","arm","side"]
    summary=avg(subjects,sk)
    write("summary.csv",summary);write("fold_metrics.csv",rows)
    write("subject_metrics.csv",subjects)
    task=avg(summary,["dataset","arm","side"]);write("task_scores.csv",task)
    overall=[]
    for scope,dslist in (("five",DS),("without_001_binary",DS[1:])):
     for arm in ARMS:
      for side in ("big","small"):
       rr=[r for r in task if r["dataset"] in dslist and r["arm"]==arm and r["side"]==side]
       if len(rr)!=len(dslist):raise ValueError("Incomplete historical arm")
       overall.append(dict(scope=scope,arm=arm,side=side,**{m:float(np.mean([r[m] for r in rr])) for m in MET}))
    write("overall.csv",overall)
    si={tuple(r[k] for k in KEY[:-1]):r["ba_pct"] for r in subjects}
    pi={tuple(r[k] for k in sk):r["ba_pct"] for r in summary}
    pairs=[];tasks=[];wins=[];seedout=[]
    fi={tuple(r[k] for k in KEY):r["ba_pct"] for r in rows}
    for ds in DS:
     for side in ("big","small"):
      for a in ("A","B","Y","C","F","KD-gated-history"):
       vals=[];pv=[]
       for b in p.BIG:
        for n in p.SMALL:
         dif=[si[ds,b,n,"G",side,s]-si[ds,b,n,a,side,s] for s in range(p.base.DATASETS[ds])]
         vals.append(dif); pv.append(pi[ds,b,n,"G",side]-pi[ds,b,n,a,side])
         pairs.append(interval(dict(dataset=ds,big=b,small=n,side=side,contrast="G-"+a),dif))
         for z in p.SEEDS:
          d=[fi[ds,b,n,"G",side,s,z]-fi[ds,b,n,a,side,s,z] for s in range(p.base.DATASETS[ds])]
          seedout.append(dict(dataset=ds,big=b,small=n,side=side,contrast="G-"+a,seed=z,mean_pp=float(np.mean(d))))
       tasks.append(interval(dict(dataset=ds,side=side,contrast="G-"+a),np.mean(vals,axis=0)))
       wins.append(dict(dataset=ds,side=side,contrast="G-"+a,mean_pp=float(np.mean(pv)),wins=sum(v>1e-9 for v in pv),ties=sum(abs(v)<=1e-9 for v in pv),losses=sum(v< -1e-9 for v in pv)))
    write("pair_differences.csv",pairs);write("task_differences.csv",tasks)
    write("pair_wins.csv",wins);write("seed_differences.csv",seedout);write("direction_diagnostics.csv",directions)
    sensitivity=[]
    for side in ("big","small"):
     for a in ("A","B","Y","C","F","KD-gated-history"):
      for scope in ("all","without_neurogpt_ifnet","without_AlexMI_neurogpt_ifnet"):
       dsvals=[]
       for ds in DS:
        vv=[pi[ds,b,n,"G",side]-pi[ds,b,n,a,side] for b in p.BIG for n in p.SMALL if not (b=="neurogpt" and n=="ifnet" and (scope=="without_neurogpt_ifnet" or (scope=="without_AlexMI_neurogpt_ifnet" and ds=="AlexMI")))]
        dsvals.extend(vv)
       sensitivity.append(dict(side=side,contrast="G-"+a,scope=scope,n_pairs=len(dsvals),mean_pp=float(np.mean(dsvals))))
    write("sensitivity.csv",sensitivity)
    both=[]
    for a in ("A","B","Y","C","F","KD-gated-history"):
     count=0
     for ds in DS:
      for b in p.BIG:
       for n in p.SMALL:
        count+=all(pi[ds,b,n,"G",side]-pi[ds,b,n,a,side]>1e-9 for side in ("big","small"))
     both.append(dict(contrast="G-"+a,both_improve=count,total=45))
    write("both_improve.csv",both)
    (OUT/"coverage.json").write_text(json.dumps(dict(status="PASS",verified_G_folds=checks,summary_rows=len(summary),historical_source=str(HIST),uid_check="G/F ordered train and test UID and labels; F scores match audited historical fold metrics",interval="paired t across subjects after seed averaging; task intervals average pairs within subject",sensitivity="post-hoc exclusion of prespecified NeuroGPT/IFNet"),indent=2))
    lines=["# \u4ec5\u7c7b\u522b\u9009\u62e9\u6027\u53cc\u5411\u84b8\u998f", "", "G \u4e0d\u542b CSP \u5934\u3002\u88ab\u8bd5\u5185\u540c\u4f1a\u8bdd\u7559\u51fa\uff0c\u4e09\u79cd\u5b50\uff1b\u4efb\u52a1\u548c\u914d\u5bf9\u7b49\u6743\u3002BA \u5355\u4f4d\u4e3a\u767e\u5206\u6bd4\u3002", "", "|\u4efb\u52a1|A|B|Y|C|F|G|\u5386\u53f2\u52a0\u6743KD|", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for ds in DS:
     v={r["arm"]:r["ba_pct"] for r in task if r["dataset"]==ds and r["side"]=="small"}
     lines.append("|"+ds+"|"+"|".join(f"{v[a]:.2f}" for a in ("A","B","Y","C","F","G","KD-gated-history"))+"|")
    lines+=["","\u4e24\u7aef\u6210\u7ee9\u3001\u9010\u5bf9\u80dc\u8d1f\u3001\u88ab\u8bd5\u914d\u5bf9\u533a\u95f4\u3001\u654f\u611f\u6027\u5206\u6790\u89c1\u540c\u76ee\u5f55 CSV\u3002\u5386\u53f2 KD \u7684\u8bad\u7ec3\u6d41\u7a0b\u4e0d\u540c\u3002\u533a\u95f4\u4e3a\u63a2\u7d22\u6027\u53cc\u4fa7 t \u533a\u95f4\uff0c\u672a\u505a\u591a\u91cd\u6bd4\u8f83\u6821\u6b63\u3002",""]
    (OUT/"report.md").write_text("\n".join(lines),encoding="utf-8")
    print("REPORT PASS",checks,len(summary),OUT,flush=True)
if __name__=="__main__":main()
