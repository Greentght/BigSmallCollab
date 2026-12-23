#!/usr/bin/env python3
"""Independent audit and paired summary for WCC-CSP G/H. No training."""
import argparse,csv,hashlib,json,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from experiments.storage import RESULTS_ROOT,require_report_output
DATA={"BNCI2014001":9,"BNCI2014001-4":9,"BNCI2014004":9,"BNCI2015001":12,"AlexMI":8}
PAIRS=[f"{b}_{s}" for b in ("mirepnet","cbramod","neurogpt") for s in ("ifnet","eegnet","adfcnn")]
SEEDS=(666,667,668); ARMS=("G","H")
ROOT=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_csp_gh_v1")
PRIOR=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_csp_windows_v1")
FIELDS=("initial","parameters","preprocessing","teacher_target_sha256","module","protocol","train_uid_sha256","test_uid_sha256","source_manifest_sha256","csp_identity")
def sha(path):
 h=hashlib.sha256()
 with Path(path).open("rb") as f:
  for b in iter(lambda:f.read(1048576),b""):h.update(b)
 return h.hexdigest()
def readj(p):return json.loads(Path(p).read_text())
def readcsv(p):
 with Path(p).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def writecsv(p,rows,fields=None):
 if not rows:return
 with Path(p).open("w",encoding="utf-8",newline="") as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def folder(pair,ds,sub,seed,arm):return ROOT/"runs"/pair/ds/f"s{sub}_seed{seed}"/arm
def score(y,p):
 a=np.asarray(p);p=a.argmax(1) if a.ndim==2 else a
 return (100*float(np.mean(p==y)),100*float(np.mean([np.mean(p[y==c]==c) for c in np.unique(y)])))
def dkey(row):return (row["dataset"],row["big"].lower(),row["small"].lower(),int(row["subject"]),int(row["seed"]))
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--out",default="results/wcc_csp_gh_v1");ap.add_argument("--wait",action="store_true");ap.add_argument("--partial",action="store_true");ap.add_argument("--expected",type=int,default=1269);a=ap.parse_args()
 if a.wait:
  while True:
   n=sum(1 for q in ROOT.glob("runs/*/*/s*_seed*/[GH]/completion.json"))
   print("G/H completion files",n,"/",2*a.expected,flush=True)
   if n>=2*a.expected:break
   time.sleep(90)
 out=require_report_output(Path(a.out)/"gh_audit_status.json").parent;out.mkdir(parents=True,exist_ok=True)
 old={};replay={}
 for e in readcsv(Path("results/wcc_csp_windows_v1/fold_metrics.csv")):
  old[dkey(e)+(e["arm"],)]={k:float(e[k]) for k in ("acc_pct","ba_pct","main_acc_pct","main_ba_pct")}
 for e in readcsv(Path("results/wcc_csp_windows_v1/B_replay_fold_metrics.csv")):
  replay[dkey(e)]={"acc_pct":float(e["folded_replay_acc"]),"ba_pct":float(e["folded_replay_ba"])}
 folds=[];issues=[];teach=[];diagnostics=[]
 seen=set(); shared=0; old_identity=0
 def issue(k,s):issues.append({"key":str(k),"issue":str(s)})
 for pair in PAIRS:
  big,small=pair.split("_")
  for ds,n in DATA.items():
   for sub in range(n):
    for seed in SEEDS:
     k=(ds,big,small,sub,seed); uid_y=None; idref=None
     for arm in ARMS:
      d=folder(pair,ds,sub,seed,arm); cp=d/"completion.json"
      if not cp.exists():
       if not a.partial:issue(k,arm+" missing completion")
       continue
      comp=readj(cp);evp=d/"evaluation.json";npzp=d/"predictions.npz";idp=d/"resolved_identity.json"
      if comp.get("arm")!=arm or comp.get("job",{}).get("pair")!=pair:issue(k,arm+" completion identity")
      for fn,h in comp.get("files",{}).items():
       p=d/fn
       if not p.exists() or sha(p)!=h:issue(k,arm+" completion hash "+fn)
      ident=readj(idp);ev=readj(evp)
      if ident.get("experiment_arm")!=arm:issue(k,arm+" identity arm")
      if idref is None:idref=ident
      else:
       for f in FIELDS:
        if ident.get(f)!=idref.get(f):issue(k,"G/H identity differs "+f)
       shared+=1
      with np.load(npzp,allow_pickle=False) as z:
       uid=np.asarray(z["uids"]).astype(str); y=np.asarray(z["y"])
       preds={"main":z[small].copy(),"aux":z[small+"_aux"].copy(),"folded":z[small+"_folded"].copy()}
      if uid.ndim!=1 or y.ndim!=1 or uid.shape!=y.shape or len(np.unique(uid))!=len(uid):issue(k,arm+" invalid UID/y")
      if uid_y is None:uid_y=(uid.copy(),y.copy())
      elif not np.array_equal(uid,uid_y[0]) or not np.array_equal(y,uid_y[1]):issue(k,"G/H test UID/y mismatch")
      acc,ba=score(y,preds["folded"]);ma,mb=score(y,preds["main"]);aa,ab=score(y,preds["aux"])
      rows={"dataset":ds,"big":big,"small":small,"subject":sub,"seed":seed,"arm":arm,"acc_pct":acc,"ba_pct":ba,"main_acc_pct":ma,"main_ba_pct":mb,"aux_acc_pct":aa,"aux_ba_pct":ab}
      for metric,v in rows.items():
       if metric in ("acc_pct","ba_pct","main_acc_pct","main_ba_pct","aux_acc_pct","aux_ba_pct"):
        field=metric
        head="folded" if metric in ("acc_pct","ba_pct") else ("main" if metric.startswith("main") else "aux")
      rec=ev["models"][small]["folded"] if head=="folded" else (ev["models"][small] if head=="main" else ev["models"][small]["aux"])
      ek="accuracy" if metric.endswith("acc_pct") else "balanced_accuracy"
      if abs(float(rec[ek])-v)>1e-5:issue(k,arm+" metric mismatch "+metric)
      folds.append(rows);seen.add(k+(arm,))
      for dg in ev.get("diagnostics",[]):
       diagnostics.append(dict(dataset=ds,big=big,small=small,subject=sub,seed=seed,arm=arm,**dg))
      ta=ident.get("teacher_replay_audit")
      if ta:
       tp=Path(ta["path"])
       if not tp.exists() or sha(tp)!=ta["sha256"]:issue(k,arm+" teacher audit SHA mismatch")
       else:
        tj=readj(tp);cnt=int(tj.get("disagreement_n",-1))
        if cnt!=int(ta["disagreement_n"]):issue(k,arm+" teacher disagreement mismatch")
        teach.append(dict(dataset=ds,big=big,small=small,subject=sub,seed=seed,arm=arm,disagreement_n=cnt,audit_sha256=ta["sha256"]))
     # Cross-check same exact training identity against completed prior D, where present.
     gd=folder(pair,ds,sub,seed,"G");di=PRIOR/"runs"/pair/ds/f"s{sub}_seed{seed}"/"D"/"resolved_identity.json"
     if gd.joinpath("completion.json").exists() and di.exists():
      ni=readj(gd/"resolved_identity.json");oi=readj(di);old_identity+=1
      for f in FIELDS:
       if ni.get(f)!=oi.get(f):issue(k,"G vs prior D mismatch "+f)
 old_num=sum(1 for x in old if x[-1]=="B")
 if len(folds)!=2*a.expected and not a.partial:issue("all",f"Expected {2*a.expected} rows got {len(folds)}")
 if len(seen)!=2*a.expected and not a.partial:issue("all",f"Expected unique {2*a.expected} keys got {len(seen)}")
 folds.sort(key=lambda e:(list(DATA).index(e["dataset"]),e["big"],e["small"],e["subject"],e["seed"],e["arm"]))
 writecsv(out/"gh_audit_fold_metrics.csv",folds,["dataset","big","small","subject","seed","arm","acc_pct","ba_pct","main_acc_pct","main_ba_pct","aux_acc_pct","aux_ba_pct"])
 writecsv(out/"gh_teacher_replay_audit.csv",teach)
 # Convert prior and new into keyed scores, all metric comparisons use folded Acc and BA.
 vals={dkey(e)+(e["arm"],):e for e in folds}
 contrasts={"G-B":("G","B"),"G-A":("G","A"),"G-C":("G","C"),"D-G":("D","G"),"D-H":("D","H"),"H-B":("H","B"),"H-C":("H","C")}
 contrastnames=list(contrasts)+["G-Bprime","interaction_(D-C)-(G-B)"]
 allsub={name:{met:{ds:np.zeros(DATA[ds]) for ds in DATA} for met in ("acc_pct","ba_pct")} for name in contrastnames}
 rowscomp=[]
 for pair in PAIRS:
  big,small=pair.split("_")
  for ds,n in DATA.items():
   for sub in range(n):
    for seed in SEEDS:
     k=(ds,big,small,sub,seed)
     x={arm:vals.get(k+(arm,)) for arm in "GH"}
     refs={arm:old.get(k+(arm,)) for arm in "ABCDEF"}
     if any(v is None for v in x.values()) or any(v is None for v in (refs["A"],refs["B"],refs["C"],refs["D"])):continue
     for met in ("acc_pct","ba_pct"):
      z={arm:x[arm][met] for arm in "GH"}|{arm:refs[arm][met] for arm in "ABCD"}
      z["Bprime"]=replay.get(k,refs["B"])[met]
      dsval={"G-B":z["G"]-z["B"],"G-A":z["G"]-z["A"],"G-C":z["G"]-z["C"],"D-G":z["D"]-z["G"],"D-H":z["D"]-z["H"],"H-B":z["H"]-z["B"],"H-C":z["H"]-z["C"],"G-Bprime":z["G"]-z["Bprime"],"interaction_(D-C)-(G-B)":(z["D"]-z["C"])-(z["G"]-z["B"])}
      for name,dv in dsval.items():
       rowscomp.append(dict(dataset=ds,big=big,small=small,subject=sub,seed=seed,contrast=name,metric=met,difference_pp=dv))
 # per dataset/pair means first: subjects equal after averaging their seeds; paired contrast remains matched.
 per_task={};overall=[];seed_rows=[];pair_rows=[]
 for name in contrastnames:
  for met in ("acc_pct","ba_pct"):
   taskvals={}
   for ds,n in DATA.items():
    dat=[r for r in rowscomp if r["dataset"]==ds and r["contrast"]==name and r["metric"]==met]
    sp={sub:np.mean([r["difference_pp"] for r in dat if r["subject"]==sub]) for sub in range(n)}
    pairmeans=[]
    for pair in PAIRS:
     big,small=pair.split("_");q=[r["difference_pp"] for r in dat if r["big"]==big and r["small"]==small]
     pairmeans.append(float(np.mean(q)))
    taskvals[ds]=float(np.mean(pairmeans))
    per_task[(name,met,ds)]=taskvals[ds]
   overall.append(dict(contrast=name,metric=met,mean_pp=float(np.mean(list(taskvals.values()))),by_task=json.dumps(taskvals)))
   for z in SEEDS:
    zmeans=[]
    for ds in DATA:
     dsmean=[]
     for pair in PAIRS:
      big,small=pair.split("_");q=[r["difference_pp"] for r in rowscomp if r["dataset"]==ds and r["big"]==big and r["small"]==small and r["seed"]==z and r["contrast"]==name and r["metric"]==met]
      dsmean.append(float(np.mean(q)))
     zmeans.append(float(np.mean(dsmean)))
    seed_rows.append(dict(contrast=name,metric=met,seed=z,mean_pp=float(np.mean(zmeans))))
   for ds,n in DATA.items():
    dat_pair=[r for r in rowscomp if r["dataset"]==ds and r["contrast"]==name and r["metric"]==met]
    for pair in PAIRS:
     big,small=pair.split("_");q=[r["difference_pp"] for r in dat_pair if r["big"]==big and r["small"]==small]
     mean=float(np.mean(q));win=int(mean>1e-9);tie=int(abs(mean)<=1e-9);loss=int(mean< -1e-9)
     pair_rows.append(dict(dataset=ds,contrast=name,metric=met,big=big,small=small,mean_pp=mean,win=win,tie=tie,loss=loss,fold_wins=sum(v>1e-9 for v in q),fold_ties=sum(abs(v)<=1e-9 for v in q),fold_losses=sum(v< -1e-9 for v in q)))
   # Validate the 45 task-by-pair means before carrying them into the summary.
   check=[r for r in pair_rows if r["contrast"]==name and r["metric"]==met]
   if len(check)!=len(DATA)*len(PAIRS) or not all(np.isfinite(r["mean_pp"]) for r in check):
    raise RuntimeError(f"incomplete task-pair comparison for {name}/{met}: rows={len(check)}")
 # Exact bootstrap protocol from v4. Use numpy seed and common draws for each paired contrast.
 rng=np.random.default_rng(20261220); draws={}; draws["BNCI2014001"]=rng.integers(0,9,size=(20000,9));draws["BNCI2014001-4"]=draws["BNCI2014001"]
 for ds in ("BNCI2014004","BNCI2015001","AlexMI"):draws[ds]=rng.integers(0,DATA[ds],size=(20000,DATA[ds]))
 boots=[]
 for name in contrastnames:
  for met in ("acc_pct","ba_pct"):
   per={}
   for ds,n in DATA.items():
    ar=np.zeros((n,9),float)
    for sub in range(n):
     for j,pair in enumerate(PAIRS):
      b,s=pair.split("_");q=[r["difference_pp"] for r in rowscomp if r["dataset"]==ds and r["big"]==b and r["small"]==s and r["subject"]==sub and r["contrast"]==name and r["metric"]==met]
      ar[sub,j]=float(np.mean(q))
    per[ds]=ar.mean(axis=1)
   boot=np.zeros(20000)
   for ds in DATA:boot+=per[ds][draws[ds]].mean(axis=1)/5
   ci=np.quantile(boot,[.025,.975])
   rr=next(x for x in overall if x["contrast"]==name and x["metric"]==met)
   wins=sum(r["win"] for r in pair_rows if r["contrast"]==name and r["metric"]==met);ties=sum(r["tie"] for r in pair_rows if r["contrast"]==name and r["metric"]==met);loss=sum(r["loss"] for r in pair_rows if r["contrast"]==name and r["metric"]==met)
   boots.append(dict(contrast=name,metric=met,mean_pp=rr["mean_pp"],ci_low=float(ci[0]),ci_high=float(ci[1]),wins=wins,ties=ties,losses=loss,by_seed=json.dumps({str(z):next(q["mean_pp"] for q in seed_rows if q["contrast"]==name and q["metric"]==met and q["seed"]==z) for z in SEEDS}),by_task=rr["by_task"]))
 writecsv(out/"gh_comparison_summary.csv",boots)
 writecsv(out/"gh_pair_metrics.csv",pair_rows)
 writecsv(out/"gh_seed_metrics.csv",seed_rows)
 writecsv(out/"gh_paired_folds.csv",rowscomp)
 # Sampled calibration diagnostics are intentionally reported as sampled-batch summaries, not all batches.
 diagrows=[]
 for arm in ARMS:
  for epoch in (1,10,20,50,100):
   subset=[d for d in diagnostics if d.get("arm")==arm and d.get("epoch")==epoch]
   for metric in ("changed_fraction","allocation_l1_mean","allocation_l1_max","alpha_mean","alpha_nonzero_fraction","correct_window_mass","csp_correct_extra_mass","h_d_allocation_l1_mean","h_d_allocation_l1_max","h_d_changed_fraction"):
    q=[float(d[metric]) for d in subset if metric in d]
    if q:diagrows.append(dict(arm=arm,epoch=epoch,metric=metric,n=len(q),mean=float(np.mean(q)),min=min(q),max=max(q)))
 writecsv(out/"gh_weight_diagnostics.csv",diagrows)
 # Sensitivity: drop any (dataset,subject,seed) whose current teacher replay differs from archived prediction, consistently across all nine pairs.
 excluded={(r["dataset"],int(r["subject"]),int(r["seed"])) for r in teach if int(r["disagreement_n"])>0}
 exclusion=[]
 if excluded:
  for name in contrastnames:
   for met in ("acc_pct","ba_pct"):
    taskmeans={}
    for ds,n in DATA.items():
     pairmeans=[]
     for pair in PAIRS:
      big,small=pair.split("_")
      personmeans=[]
      for sub in range(n):
       q=[r["difference_pp"] for r in rowscomp if r["dataset"]==ds and r["big"]==big and r["small"]==small and r["subject"]==sub and r["contrast"]==name and r["metric"]==met and (ds,sub,int(r["seed"])) not in excluded]
       if q:personmeans.append(float(np.mean(q)))
      if personmeans:pairmeans.append(float(np.mean(personmeans)))
     if pairmeans:taskmeans[ds]=float(np.mean(pairmeans))
    if taskmeans:exclusion.append(dict(contrast=name,metric=met,mean_pp=float(np.mean(list(taskmeans.values()))),excluded_dataset_subject_seed=len(excluded),by_task=json.dumps(taskmeans)))
 writecsv(out/"gh_teacher_exclusion_summary.csv",exclusion)
 status={"expected_rows":2*a.expected,"observed_rows":len(folds),"unique_rows":len(seen),"completion_hash_files_verified":True,"pairs_identity_verified":shared,"prior_D_identities_crosschecked":old_identity,"issues":issues,"teacher_replay_records":len(teach),"bootstrap_seed":20261220,"bootstrap_replicates":20000,"complete":not a.partial and len(folds)==2*a.expected and len(seen)==2*a.expected and not issues}
 (out/"gh_audit_status.json").write_text(json.dumps(status,indent=2)+"\n")
 with (out/"gh_report.md").open("w") as f:
  f.write("# G/H 独立审计与配对比较\n\n")
  f.write(f"- 覆盖 {len(folds)}/{2*a.expected} 条学生折记录，唯一键 {len(seen)}。\n- G/H 配对身份比较 {shared} 组，历史 D 对照身份检查 {old_identity} 组。\n- 问题数 {len(issues)}，完整审计 {'通过' if status['complete'] else '未通过'}。\n- Bootstrap 使用 NumPy seed 20261220，20,000 次，被试配对抽样，001 两任务共用重抽样。\n\n")
  f.write("| Contrast | Acc pp | 95% CI | BA pp |\n|---|---:|---:|---:|\n")
  for name in contrastnames:
   ac=next(x for x in boots if x["contrast"]==name and x["metric"]=="acc_pct");ba=next(x for x in boots if x["contrast"]==name and x["metric"]=="ba_pct")
   f.write(f"| {name} | {ac['mean_pp']:+.3f} | [{ac['ci_low']:+.3f}, {ac['ci_high']:+.3f}] | {ba['mean_pp']:+.3f} |\n")
  f.write("\nG = g(1+r)，H = g(1+a alpha)，其中 alpha 按教师正确窗的 g 加权平均 CSP 支持度计算。H 与 D 的增量质量相等，逐窗分布不同。G 仍乘以 WCC 原始 g。\n")
 print(json.dumps(status))
if __name__=="__main__":main()
