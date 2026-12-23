"""Summarize fixed one-way CSP/category ablation after complete training."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"): os.environ[k]="1"
import csv,json
from pathlib import Path
import numpy as np
from scipy.stats import t
from experiments.storage import REPORTS_ROOT,require_report_output
from experiments.bidir import mi001_csp_single_train as p, mi001_csp_mutual_train as old
OUT=REPORTS_ROOT/"mi001_csp_single_43_101_v1"
OLD=Path("/home/lixinli/BigSmallCollab/results/mi001_csp_mutual_43_101_v1/fold_metrics.csv")
LABEL={"A":"A","B":"B","C":"C","X":"C-CSP","Y":"C-类别"}
def write(name,rows):
    path=require_report_output(OUT/name);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ba(y,l):
    pred=l.argmax(1)
    return 50*sum(float((pred[y==c]==c).mean()) for c in (0,1))
def ci(v):
    v=np.asarray(v);m=float(v.mean());h=float(t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v)))
    return m,m-h,m+h
def main():
    with OLD.open() as f:
        rows=list(csv.DictReader(f))
    ref={(r["big"],r["small"],r["arm"],r["side"],int(r["subject"]),int(r["seed"])):float(r["ba_pct"]) for r in rows if r["arm"] in "ABC"}
    folds=[]; seen=set()
    for s in range(1,10):
      for z in (666,667,668):
       for b in p.BIG:
        for n in p.SMALL:
         cj=dict(arm="C",big=b,small=n,subject=s,seed=z)
         assert old.valid(cj),cj
         with np.load(old.folder(cj)/"C.npz",allow_pickle=False) as d:
            uid=d["train_uid"].copy();tuid=d["test_uid"].copy();y=d["test_y"].copy()
            for side in ("big","small"):
                np.testing.assert_allclose(ba(y,d[side+"_test_logits"]),ref[b,n,"C",side,s,z],atol=1e-8)
         for side,m in (("big",b),("small",n)):
            bj=dict(arm="B",model=m,subject=s,seed=z)
            assert old.valid(bj),bj
            with np.load(old.folder(bj)/"B.npz",allow_pickle=False) as d:
                np.testing.assert_array_equal(d["train_uid"],uid)
                np.testing.assert_array_equal(d["test_uid"],tuid)
                np.testing.assert_array_equal(d["test_y"],y)
                np.testing.assert_allclose(ba(y,d["test_logits"]),ref[b,n,"B",side,s,z],atol=1e-8)
            ap=old.oldfile(m,s,z)
            with np.load(ap,allow_pickle=False) as d:
                np.testing.assert_array_equal(d["test_y"],y)
                np.testing.assert_allclose(ba(y,d["test_logits"]),ref[b,n,"A",side,s,z],atol=1e-8)
            for arm in "ABC":
                folds.append(dict(big=b,small=n,subject=s,seed=z,side=side,model=m,arm=arm,ba_pct=ref[b,n,arm,side,s,z]))
         for arm in "XY":
            j=dict(arm=arm,big=b,small=n,subject=s,seed=z)
            assert p.valid(j),j
            k=(b,n,s,z,arm);assert k not in seen;seen.add(k)
            with np.load(p.folder(j)/(arm+".npz"),allow_pickle=False) as d:
                np.testing.assert_array_equal(d["train_uid"],uid)
                np.testing.assert_array_equal(d["test_uid"],tuid)
                np.testing.assert_array_equal(d["test_y"],y)
                for side,m in (("big",b),("small",n)):
                    v=ba(y,d[side+"_test_logits"])
                    if side=="big": np.testing.assert_allclose(v,ref[b,n,"B",side,s,z],atol=1e-8)
                    folds.append(dict(big=b,small=n,subject=s,seed=z,side=side,model=m,arm=arm,ba_pct=v))
    assert len(seen)==486 and len(folds)==9*3*9*5*2
    write("fold_metrics.csv",folds)
    def avg(rows,keys):
        g={}
        for r in rows:g.setdefault(tuple(r[k] for k in keys),[]).append(r["ba_pct"])
        return [dict(zip(keys,k),ba_pct=float(np.mean(v))) for k,v in g.items()]
    subjects=avg(folds,("big","small","side","model","arm","subject"))
    summary=avg(subjects,("big","small","side","model","arm"))
    write("subject_metrics.csv",subjects);write("summary.csv",summary)
    contrasts=[("X","B"),("Y","B"),("C","Y"),("C","X"),("X","Y"),("X","A"),("Y","A")]
    pairs=[];overall=[];seedrows=[]
    lookup={(r["big"],r["small"],r["side"],r["arm"],r["subject"]):r["ba_pct"] for r in subjects}
    for side in ("big","small"):
      for a,b in contrasts:
       allsub=[]
       for s in range(1,10):
        diffs=[lookup[bb,nn,side,a,s]-lookup[bb,nn,side,b,s] for bb in p.BIG for nn in p.SMALL]
        allsub.append(float(np.mean(diffs)))
       m,lo,hi=ci(allsub)
       overall.append(dict(side=side,contrast=a+"-"+b,mean_pp=m,ci_low=lo,ci_high=hi,
           wins=sum(v>1e-9 for v in allsub),ties=sum(abs(v)<=1e-9 for v in allsub),losses=sum(v< -1e-9 for v in allsub)))
       for bb in p.BIG:
        for nn in p.SMALL:
         d=[lookup[bb,nn,side,a,s]-lookup[bb,nn,side,b,s] for s in range(1,10)]
         m,lo,hi=ci(d)
         pairs.append(dict(big=bb,small=nn,side=side,contrast=a+"-"+b,mean_pp=m,ci_low=lo,ci_high=hi,
            wins=sum(v>1e-9 for v in d),ties=sum(abs(v)<=1e-9 for v in d),losses=sum(v< -1e-9 for v in d)))
       for z in (666,667,668):
        get=lambda arm:np.mean([r["ba_pct"] for r in folds if r["side"]==side and r["arm"]==arm and r["seed"]==z])
        seedrows.append(dict(side=side,contrast=a+"-"+b,seed=z,mean_pp=float(get(a)-get(b))))
    write("pairs.csv",pairs);write("overall.csv",overall);write("seed_differences.csv",seedrows)
    pairwins=[]
    for side in ("big","small"):
      for a,b in contrasts:
        vals=[r["mean_pp"] for r in pairs if r["side"]==side and r["contrast"]==a+"-"+b]
        assert len(vals)==9
        pairwins.append(dict(side=side,contrast=a+"-"+b,wins=sum(v>1e-9 for v in vals),
            ties=sum(abs(v)<=1e-9 for v in vals),losses=sum(v< -1e-9 for v in vals)))
    write("pair_wins.csv",pairwins)

    write("seed_metrics.csv",avg(folds,("big","small","side","model","arm","seed")))
    means=avg(subjects,("side","arm"));write("overall_scores.csv",means)
    coverage=dict(new_jobs=len(seen),expected=486,fold_rows=len(folds),unique=True,
        uid_labels_match=True,original_ABC_recomputed=True,teacher_equals_B=True,
        intervals="paired t, 9 subjects after averaging 3 seeds and 9 pairs within subject",
        labels=LABEL,metric="balanced accuracy percent",protocol="same-session exploratory 43/101")
    require_report_output(OUT/"coverage.json").write_text(json.dumps(coverage,ensure_ascii=False,indent=2)+"\n")
    lines=["# MI-001 单向 CSP 与类别传递消融","","X 为 C-CSP，Y 为 C-类别。两组均保留 CE 和自身 CSP 回归。教师采用原 B 的逐轮快照。测试仅使用原生分类头。","",
      "BA 为平衡准确率。每人先平均三种子及九对，再对九名被试计算配对 t 区间。各对区间另见 pairs.csv。三次划分共享原始数据，属于探索性同会话评估。","",
      "|端|组|BA (%)|","|---|---|---:|"]
    for r in means:lines.append(f"|{r['side']}|{LABEL[r['arm']]}|{r['ba_pct']:.2f}|")
    lines+=["","|端|对比|差值 (百分点)|95% 区间|","|---|---|---:|---|"]
    for r in overall:lines.append(f"|{r['side']}|{r['contrast']}|{r['mean_pp']:+.2f}|[{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]|")
    lines+=["","完整逐折、逐被试、逐对及分种子数值见同目录 CSV。X 仅开启跨模型 CSP MSE，Y 仅开启跨模型类别 KL。关掉的一路不重新缩放。"]
    require_report_output(OUT/"report.md").write_text("\n".join(lines)+"\n")
    print("REPORT PASS",coverage,flush=True)
if __name__=="__main__":main()
