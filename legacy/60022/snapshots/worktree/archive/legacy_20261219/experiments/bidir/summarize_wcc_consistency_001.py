"""Verify saved inner predictions and summarize temporal regularization controls."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import argparse
import csv
import json
import math
from pathlib import Path
import statistics as st
import time
import numpy as np
from experiments.bidir import run_wcc_consistency_001 as run
from experiments.storage import REPORTS_ROOT, require_report_output

ROOT=run.ROOT
OUT=require_report_output(REPORTS_ROOT/ROOT.name/"report.md").parent
BASE=run.glob.ROOT/"summary_input.json"
T95=2.3060041350333704
HEADS=("main","aux","fused")
ARM={"A_native":"A","B_global":"B","F_pooled":"F","I_temporal_ce":"I",
     "J_pooled_ce":"J","K_consistency":"K","L_hard_gated":"L"}
CONTRASTS=("B-I","F-J","I-J","I-A","J-A","K-A","B-L","L-I","B-A","F-B","K-I")
METRICS=("balanced_accuracy_percent","accuracy_percent")

def read(p): return json.loads(p.read_text())
def sha(p): return run.fixed.sha(p)
def write(p,v): run.old.write_json(p,v)
def check(ok,msg): run.check(ok,msg)
def stats(v,delta=False):
    v=list(v);check(len(v)==9,"Expected nine subjects")
    m=st.mean(v);h=T95*st.stdev(v)/3
    r=dict(mean=m,ci_low=m-h,ci_high=m+h,n_subjects=9)
    if delta: r.update(positive=sum(x>1e-9 for x in v),tie=sum(abs(x)<=1e-9 for x in v),
                       negative=sum(x< -1e-9 for x in v))
    return r

def logsoftmax(x,axis):
    x=x-np.max(x,axis=axis,keepdims=True)
    return x-np.log(np.exp(x).sum(axis=axis,keepdims=True))

def check_windows(z,y):
    # Exact CE decomposition at T=1 and self-KL nonnegativity at T=4.
    z=z.astype(np.float64)
    lp=logsoftmax(z,1)
    lbar=logsoftmax(z.mean(-1),1)
    ce_window=-lp[np.arange(len(y)),y,:].mean(-1)
    ce_pool=-lbar[np.arange(len(y)),y]
    consistency=(np.exp(lbar)[:,:,None]*(lbar[:,:,None]-lp)).sum(1).mean(-1)
    err=float(np.max(np.abs(ce_window-ce_pool-consistency)))
    lp4=logsoftmax(z/4,1);lb4=logsoftmax(z.mean(-1)/4,1)
    tc=16*(np.exp(lb4)[:,:,None]*(lb4[:,:,None]-lp4)).sum(1).mean(-1)
    check(err<1e-10 and np.min(tc)>-1e-10,"Window identity failed")
    return err,float(tc.mean())

def wait():
    while True:
        p=ROOT/"queue.json"
        if p.exists():
            q=read(p)
            if q["failures"]: raise RuntimeError(str(q["failures"]))
            if q["complete"]==q["total"]==108 and not q["active"]: return
        time.sleep(30)

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--wait",action="store_true");args=parser.parse_args()
    if args.wait: wait()
    q=read(ROOT/"queue.json")
    check(q["complete"]==q["total"]==108 and not q["failures"],"Incomplete queue")
    base=read(BASE);check(base["meta"]["scope"]=="inner_validation","Invalid base")
    check(sha(BASE)==read(run.glob.ROOT/"summary_audit.json")["summary_input_sha256"],"Old summary SHA")
    rows=[dict(r) for r in base["runs"] if r["arm"] in ("A_native","B_global","F_pooled")]
    diag=[];audit=dict(groups=0,new_heads=0,receiver_checks=0,max_fold_error=0.,max_ce_identity_error=0.)
    msha=sha(run.MANIFEST)
    for subject in range(1,10):
      for seed in run.old.SEEDS:
       for teacher in ("none",)+run.old.TEACHERS:
        p=run.folder(subject,seed,teacher)
        check(run.complete(p),"Missing "+str(p))
        ev=read(p/"evaluation.json")
        check(ev["manifest_sha256"]==msha and ev["scope"]=="inner_validation","Manifest")
        t0=run.old.TEACHERS[0] if teacher=="none" else teacher
        oldp=run.old.group_dir(t0,subject,seed)
        ref=read(oldp/"evaluation.json")
        check(ev["source_evaluation_sha256"]==sha(oldp/"evaluation.json") and
              ev["train_uid_sha256"]==ref["train_uid_sha256"] and
              ev["val_uid_sha256"]==ref["val_uid_sha256"] and
              ev["order_sha256"]==ref["order_sha256"],"Source mismatch")
        pred=p/"predictions.npz";psha=sha(pred)
        with np.load(pred,allow_pickle=False) as z,np.load(oldp/"predictions.npz",allow_pickle=False) as oz:
         y=z["y"]
         check(y.shape==(14,) and np.array_equal(y,oz["y"]) and np.array_equal(z["uids"],oz["uids"])
               and z["uids"].astype(str).tolist()==ref["val_uids"],"UID mismatch")
         for student,arms in ev["students"].items():
          b=ref["students"][student]["arms"]["B_global"]
          for arm,record in arms.items():
           tr=record["trace"]
           for k in ("head_init","head_lr","initial_model_sha256","train_sha","val_sha","stream_end","updates","optimizer"):
            check(tr[k]==b[k],"Receiver mismatch "+k)
           audit["receiver_checks"]+=1
           audit["max_fold_error"]=max(audit["max_fold_error"],tr["max_abs_fold_error"])
           wz=z[f"{student}_{arm}_windows"]
           check(wz.shape==(14,2,4) and np.isfinite(wz).all(),"Window shape")
           err,tc=check_windows(wz,y)
           audit["max_ce_identity_error"]=max(audit["max_ce_identity_error"],err)
           diag.append(dict(teacher="shared" if teacher=="none" else teacher,student=student,subject=subject,
                            seed=seed,arm=arm,consistency_t4=tc,**record["diagnostics"]))
           template=next(r for r in rows if r["arm"]=="A_native" and r["student"]==student
                         and r["subject"]==subject and r["seed"]==seed)
           for head in HEADS:
            key=f"{student}_{arm}_{head}"
            m=run.old.metric(y,z[key])
            check(all(abs(m[k]-record["metrics"][head][k])<1e-9 for k in METRICS),"Metric mismatch")
            identity=run.fixed.digest(dict(manifest=msha,student=student,subject=subject,seed=seed,
                                           teacher=teacher,arm=arm,head=head))
            rows.append(dict(dataset="BNCI2014001",scope="inner_validation",teacher="shared" if teacher=="none" else teacher,
                             student=student,subject=subject,seed=seed,arm=arm,head=head,shared=teacher=="none",
                             **m,prediction_key=key,prediction_path=str(pred),prediction_sha256=psha,
                             uid_train_sha=ev["train_uid_sha256"],uid_val_sha=ev["val_uid_sha256"],
                             train_n=29,val_n=14,class_counts=template["class_counts"],
                             run_identity=identity,record_identity=identity,recipe_sha=msha,
                             trace_ids=tr,source_kind="trained_here",reuse=None))
            audit["new_heads"]+=1
        audit["groups"]+=1
    check(audit["groups"]==108 and audit["receiver_checks"]==486 and audit["new_heads"]==1458,"Coverage")
    meta=dict(scope="inner_validation",schema_version="wcc_temporal_regularization_v2",manifest_sha256=msha,
              base_sha256=sha(BASE),artifact_root=str(ROOT),dataset="BNCI2014001",subjects=list(range(1,10)),
              seeds=list(run.old.SEEDS),teachers=list(run.old.TEACHERS),students=list(run.old.STUDENTS),
              note="I/J/K shared across teachers; L teacher-specific. All decisions use inner validation.")
    OUT.mkdir(parents=True,exist_ok=True)
    write(ROOT/"summary_input.json",dict(meta=meta,runs=rows))
    audit["summary_input_sha256"]=sha(ROOT/"summary_input.json")
    write(ROOT/"summary_audit.json",audit)
    write(OUT/"diagnostics.json",diag)
    index={(ARM[r["arm"]],r["teacher"],r["student"],r["subject"],r["seed"],r["head"]):
            r["balanced_accuracy_percent"] for r in rows}
    def score(a,t,s,u,z,h):
        teacher="shared" if a in "AIJK" else t
        head="main" if a=="A" else h
        return index[(a,teacher,s,u,z,head)]
    def subj(a,h,teachers,students):
        return [st.mean(score(a,t,s,u,z,h) for t in teachers for s in students for z in run.old.SEEDS)
                for u in range(1,10)]
    all_t=run.old.TEACHERS;all_s=run.old.STUDENTS
    agg=[]
    for tset,sset,scope in [(all_t,all_s,"overall")]+[(all_t,(s,),s) for s in all_s]+[
                ((t,),(s,),t+"_"+s) for t in all_t for s in all_s]:
     for h in HEADS:
      for a in "ABFIJKL":
       if a=="A" and h=="aux": continue
       agg.append(dict(scope=scope,head=h,arm=a,contrast=None,**stats(subj(a,h,tset,sset))))
      for c in CONTRASTS:
       a,b=c.split("-")
       if h=="aux" and "A" in (a,b): continue
       x=subj(a,h,tset,sset);y=subj(b,h,tset,sset)
       agg.append(dict(scope=scope,head=h,arm=None,contrast=c,**stats([v-w for v,w in zip(x,y)],True)))
    write(OUT/"aggregate_summary.json",agg)
    with (OUT/"aggregate_summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=sorted(set().union(*(x.keys() for x in agg))))
        w.writeheader();w.writerows(agg)
    lines=["# 时间正则化对照","", "BNCI2014001 校准内验证，9 人、3 种子、3 学生。B/F/L 使用三教师。","",
           "先在被试内平均种子和适用师生组合，再以 9 名被试计算双侧 95% 配对 t 区间。未校正多重比较。","",
           "I 为逐窗真实标签 CE，J 为平均 logits 后 CE，均为 T1；K 为 T4² 一致性 KL，双路径求导。L 用真实标签替换 B 的软目标，保留教师置信度门控与 T4²。","",
           "| 方法 | 主头 BA | 辅助头 BA | 融合 BA |","|---|---:|---:|---:|"]
    def find(h,a=None,c=None):
        return next(r for r in agg if r["scope"]=="overall" and r["head"]==h and r["arm"]==a and r["contrast"]==c)
    for a in "ABFIJKL":
        vals=[f'{find(h,a)["mean"]:.2f}' if a!="A" or h!="aux" else "—" for h in HEADS]
        lines.append(f"| {a} | "+" | ".join(vals)+" |")
    lines+=["","## 配对差（百分点）","","| 对比 | 主头 [95% CI] | 融合 [95% CI] |","|---|---|---|"]
    for c in CONTRASTS:
        vals=[]
        for h in ("main","fused"):
            r=find(h,c=c); vals.append(f'{r["mean"]:+.2f} [{r["ci_low"]:+.2f}, {r["ci_high"]:+.2f}]')
        lines.append("| "+c+" | "+" | ".join(vals)+" |")
    lines+=["","## K 辅助头诊断","","下表为校准内验证的 T1 概率统计，先在被试内平均种子，再平均被试。标准差为每个被试的试次概率标准差。","",
            "| 学生 | 左手概率均值 | 试次间概率标准差 | 窗间平均绝对差 | 预测左手比例 |","|---|---:|---:|---:|---:|"]
    for s in all_s:
        d=[x for x in diag if x["arm"]=="K_consistency" and x["student"]==s]
        vals=[st.mean(x[k] for x in d) for k in ("left_probability_mean","left_probability_trial_std",
              "mean_window_abs_difference","predicted_left_fraction")]
        lines.append("| "+s+" | "+" | ".join(f"{v:.4f}" for v in vals)+" |")
    lines+=["","I/J 与 B 的温度、门控和目标均有差异。B−L 固定门控和温度，比较软目标与硬目标。K 一致性本身允许常量解。全部分学生和组合差值见 CSV。","",
            "仅使用校准内数据，未读取外层测试集。"]
    (OUT/"report.md").write_text("\n".join(lines)+"\n")
    print("summary complete",audit,flush=True)

if __name__=="__main__": main()
