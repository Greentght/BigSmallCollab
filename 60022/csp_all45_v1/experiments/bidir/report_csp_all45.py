"""Summarize fixed CSP ablations, preserving subject-level paired comparisons."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[k]="1"
import csv, json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import t
from experiments.bidir import csp_all45_train as p, mi001_csp_mutual_train as original, mi001_csp_single_train as single
from experiments.bidir import all45_nocam_vs_kd_protocol as hist
from experiments.storage import REPORTS_ROOT,require_report_output
OUT=require_report_output(REPORTS_ROOT/"csp_all45_v1"/"summary.csv").parent
ALL=["BNCI2014001","BNCI2014001-4","BNCI2014004","BNCI2015001","AlexMI"]
def write(name,rows):
    if not rows:return
    with (OUT/name).open("w",newline="") as f:
      w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def score(y,logits):
    pred=logits.argmax(1) if logits.ndim==2 else logits
    return hist.metrics(y,pred)
def add(rows,ds,b,n,a,side,s,z,y,l):
    v=score(y,l)
    rows.append(dict(dataset=ds,big=b,small=n,arm=a,side=side,subject=s,seed=z,ba_pct=v["balanced_accuracy"],acc_pct=v["accuracy"]))
def collect():
    fz=p.frozen();hf=hist.read(hist.ROOT/"frozen.json");rows=[];missing=[]
    for ds in ALL:
     for s in range(p.base.DATASETS[ds]):
      for z in p.SEEDS:
       for b in p.BIG:
        for n in p.SMALL:
         if ds=="BNCI2014001":
          sub=s+1
          for side,model in (("big",b),("small",n)):
           with np.load(original.old.oldfile(model,sub,z) if hasattr(original.old,"oldfile") else original.old.ROOT/"features"/f"s{sub}_seed{z}"/(model+".npz"),allow_pickle=False) as v:
            y=v["test_y"];add(rows,ds,b,n,"A",side,s,z,y,v["test_logits"])
           spec=dict(arm="B",model=model,subject=sub,seed=z)
           with np.load(original.folder(spec)/"B.npz",allow_pickle=False) as v:
            add(rows,ds,b,n,"B",side,s,z,v["test_y"],v["test_logits"])
          for arm in ("X","Y","C","F"):
           if arm in ("X","Y"):
            path=single.folder(dict(arm=arm,big=b,small=n,subject=sub,seed=z))/(arm+".npz")
           else: path=original.folder(dict(arm=arm,big=b,small=n,subject=sub,seed=z))/(arm+".npz")
           with np.load(path,allow_pickle=False) as v:
            for side in ("big","small"):add(rows,ds,b,n,arm,side,s,z,v["test_y"],v[side+"_test_logits"])
         else:
          for side,model in (("big",b),("small",n)):
           spec=dict(ds=ds,s=s,z=z,arm="B",model=model)
           if not p.valid(spec):raise ValueError("Missing B")
           with np.load(p.folder(spec)/"result.npz",allow_pickle=False) as v:
            y=v["test_y"];add(rows,ds,b,n,"B",side,s,z,y,v["test_logits"])
           ref=p.ref(fz,ds,s,z,model)
           u,yy,l=hist.prediction(ref["path"],model)
           if not np.array_equal(y,yy):raise ValueError("A labels")
           add(rows,ds,b,n,"A",side,s,z,yy,l)
          for arm in ("X","Y","C","F"):
           spec=dict(ds=ds,s=s,z=z,arm=arm,big=b,small=n)
           if not p.valid(spec):raise ValueError("Missing pair")
           with np.load(p.folder(spec)/"result.npz",allow_pickle=False) as v:
            for side in ("big","small"):add(rows,ds,b,n,arm,side,s,z,v["test_y"],v[side+"_test_logits"])
         # Historical gated KD is a separate protocol reference.
         pair=b+"_"+n;spec=hist.job(pair,ds,"direct_fc_kd_gated",s,z)
         try:
          rec=hist.reuse_record(hf,spec)
          if rec: hist.verify_record(rec)
          else:
           hist.validate_result(hf,spec)
           hp=hist.folder(spec)/"evaluation.json"
           completion=hist.read(hp.with_name("completion.json"))
           if completion["evaluation_sha256"]!=p.f.sha(hp) or completion["predictions_sha256"]!=p.f.sha(hp.with_name("predictions.npz")): raise ValueError("KD completion hash")
          path=Path(rec["path"]) if rec else hist.folder(spec)/"evaluation.json"
          for side,model in (("big",b),("small",n)):
           u,y,l=hist.prediction(path,model)
           ref=p.ref(fz,ds,s,z,model);ru,ry,_=hist.prediction(ref["path"],model)
           if not np.array_equal(u,ru) or not np.array_equal(y,ry):raise ValueError("KD ordered test mismatch")
           if ds=="BNCI2014001" and fz["references"][hist.ref_key(pair,ds,s,z)]["ce"][model]["identity"]["test_uid_sha256"]!=p.f.uid_hash(list(u)):
            raise ValueError("KD 001 UID mismatch")
           add(rows,ds,b,n,"KD-gated-history",side,s,z,y,l)
         except (ValueError,FileNotFoundError,KeyError,AssertionError) as e:
          missing.append(dict(dataset=ds,big=b,small=n,subject=s,seed=z,reason=str(e)))
    return rows,missing
def avg(rows,keys):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    return [dict(zip(keys,k),**{m:float(np.mean([v[m] for v in vs])) for m in ("ba_pct","acc_pct")}) for k,vs in sorted(groups.items())]
def summarize(rows,missing):
    # First average seeds within person for every dataset/pair/arm/side.
    keys=["dataset","big","small","arm","side"]
    subjects=avg(rows,keys+["subject"])
    summary=avg(subjects,keys)
    seeds=avg(rows,keys+["seed"])
    lookup={(r["dataset"],r["big"],r["small"],r["arm"],r["side"],r["subject"]):r["ba_pct"] for r in subjects}
    pairs=[]; tasks=[]
    contrasts=[("F","B"),("F","X"),("F","Y"),("F","C"),("X","B"),("Y","B"),("C","Y"),("C","X")]
    for ds in ALL:
     for side in ("big","small"):
      for left,right in contrasts:
       taskvals=[]
       for b in p.BIG:
        for n in p.SMALL:
         vals=[lookup[ds,b,n,left,side,s]-lookup[ds,b,n,right,side,s] for s in range(p.base.DATASETS[ds])]
         taskvals.append(vals)
         pairs.append(interval(dict(dataset=ds,big=b,small=n,side=side,contrast=left+"-"+right),vals))
       tasks.append(interval(dict(dataset=ds,side=side,contrast=left+"-"+right),np.mean(taskvals,axis=0)))
    task_scores=avg(summary,["dataset","arm","side"])
    overall=[]
    for scope,datasets in (("five",ALL),("without_001_binary",ALL[1:])):
     for arm in ("A","B","X","Y","C","F","KD-gated-history"):
      for side in ("big","small"):
       rr=[r for r in task_scores if r["dataset"] in datasets and r["arm"]==arm and r["side"]==side]
       if len(rr)==len(datasets) and (arm!="KD-gated-history" or not any(r["dataset"] in datasets for r in missing)):
        overall.append(dict(scope=scope,arm=arm,side=side,ba_pct=float(np.mean([r["ba_pct"] for r in rr])),acc_pct=float(np.mean([r["acc_pct"] for r in rr]))))
    return subjects,summary,seeds,pairs,tasks,task_scores,overall
def interval(meta,vals):
    x=np.asarray(vals);mu=float(x.mean());half=float(t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))
    return dict(**meta,mean_pp=mu,ci_low=mu-half,ci_high=mu+half,wins=int((x>1e-9).sum()),ties=int((abs(x)<=1e-9).sum()),losses=int((x< -1e-9).sum()))
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows,missing=collect()
    subjects,summary,seeds,pairs,tasks,task_scores,overall=summarize(rows,missing)
    for name,rr in [("fold_metrics.csv",rows),("subject_metrics.csv",subjects),("summary.csv",summary),("seed_metrics.csv",seeds),("pair_differences.csv",pairs),("task_differences.csv",tasks),("task_scores.csv",task_scores),("overall.csv",overall),("historical_kd_missing.csv",missing)]:write(name,rr)
    # Paired per-seed differences, preserving dataset, pair and side.
    ix={(r["dataset"],r["big"],r["small"],r["side"],r["arm"],r["seed"]):r for r in seeds}
    out=[]
    for ds in ALL:
     for b in p.BIG:
      for n in p.SMALL:
       for side in ("big","small"):
        for a in ("B","X","Y","C"):
         for z in p.SEEDS:
          l=ix[ds,b,n,side,"F",z];r=ix[ds,b,n,side,a,z]
          out.append(dict(dataset=ds,big=b,small=n,side=side,contrast="F-"+a,seed=z,mean_pp=l["ba_pct"]-r["ba_pct"]))
    write("seed_differences.csv",out)
    ps=[]
    si={(r["dataset"],r["big"],r["small"],r["side"],r["arm"]):r["ba_pct"] for r in summary}
    for ds in ALL:
     for side in ("big","small"):
      for a in ("B","X","Y","C"):
       vals=[si[ds,b,n,side,"F"]-si[ds,b,n,side,a] for b in p.BIG for n in p.SMALL]
       ps.append(dict(dataset=ds,side=side,contrast="F-"+a,mean_pp=float(np.mean(vals)),wins=sum(v>1e-9 for v in vals),ties=sum(abs(v)<=1e-9 for v in vals),losses=sum(v< -1e-9 for v in vals)))
    write("pair_wins.csv",ps)
    (OUT/"coverage.json").write_text(json.dumps(dict(fold_rows=len(rows),new_jobs=4788,historical_kd_missing=len(missing),interval="paired t over subjects after averaging seeds, task-level also averages pairs within person; unadjusted",overall="equal task means; no pooled independence assumption"),indent=2))
    coverage=defaultdict(list)
    for r in rows:
      if r["arm"]=="KD-gated-history":
       coverage[(r["dataset"],r["big"],r["small"])].append((r["subject"],r["seed"]))
    cv=[dict(dataset=ds,big=b,small=n,verified_folds=len(set(coverage[ds,b,n])),expected_folds=p.base.DATASETS[ds]*len(p.SEEDS)) for ds in ALL for b in p.BIG for n in p.SMALL]
    write("historical_kd_coverage.csv",cv)
    if not missing:
      with (OUT/"historical_kd_missing.csv").open("w",newline="") as f:
       csv.DictWriter(f,fieldnames=["dataset","big","small","subject","seed","reason"]).writeheader()
    lines=["# MI 全 45 配对 CSP 蒸馏结果","", "被试内同会话探索性留出测试，100 轮，3 个种子。001 二分类 43/101，001 四分类 86/202，004 为 36/84 或 48/112，5001 为 60/140，AlexMI 为 12/28（训练/测试）。BA 为平衡准确率，单位为百分比。每个任务内先对种子和被试取均值，再对九个配对等权。", "", "## 学生原生分类头", "", "|任务|A|B|X|Y|C|F|", "|---|---:|---:|---:|---:|---:|---:|"]
    for ds in ALL:
      values={r["arm"]:r["ba_pct"] for r in task_scores if r["dataset"]==ds and r["side"]=="small"}
      lines.append("|"+ds+"|"+"|".join(f"{values[a]:.4f}" for a in ("A","B","X","Y","C","F"))+"|")
    lines += ["", "## 等权平均", "", "|范围|A|B|X|Y|C|F|", "|---|---:|---:|---:|---:|---:|---:|"]
    for scope in ("five","without_001_binary"):
      values={r["arm"]:r["ba_pct"] for r in overall if r["scope"]==scope and r["side"]=="small"}
      lines.append("|"+scope+"|"+"|".join(f"{values[a]:.4f}" for a in ("A","B","X","Y","C","F"))+"|")
    lines += ["", "A 为原生分类，B 为类别与 CSP 自身监督，X 只传 CSP，Y 只传类别，C 两路单向，F 逐试次逐路选择性双向。", "", "逐被试、种子、教师端及准确率见 CSV。配对区间使用被试均值的双侧 t 区间，未做多重比较校正。任务平均先在同一被试内对九对求均值。总体按任务等权，未将配对视为独立样本。历史 KD 仅保留通过身份核验的记录，覆盖率与缺失原因单列。"]
    (OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("REPORT PASS",len(rows),len(missing),OUT,flush=True)
if __name__=="__main__":main()

