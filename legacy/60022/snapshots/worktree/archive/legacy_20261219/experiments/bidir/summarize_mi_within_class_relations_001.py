"""Recompute calibration-only relation pilot metrics and subject-paired intervals."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import argparse,csv,json,statistics as st,time
import numpy as np
from experiments.bidir import run_mi_within_class_relations_001 as run
from experiments.storage import REPORTS_ROOT,require_report_output

ROOT=run.ROOT
OUT=require_report_output(REPORTS_ROOT/ROOT.name/"report.md").parent
T95=2.3060041350333704
HEADS=("main","aux","fused")
ARMS=("I","R","S")
CONTRASTS=("R-I","R-S","S-I")
METRICS=("balanced_accuracy_percent","accuracy_percent")

def check(ok,msg): run.check(ok,msg)
def read(p): return json.loads(p.read_text())
def write(p,v): run.old.write_json(p,v)
def stats(v):
    check(len(v)==9,"Expected 9 subject values")
    m=st.mean(v);h=T95*st.stdev(v)/3
    return dict(mean=m,ci_low=m-h,ci_high=m+h,positive=sum(x>1e-9 for x in v),
                tie=sum(abs(x)<=1e-9 for x in v),negative=sum(x< -1e-9 for x in v),n_subjects=9)

def wait():
    while True:
        p=ROOT/"queue.json"
        if p.exists():
            q=read(p)
            if q["failures"]: raise RuntimeError(str(q["failures"]))
            if q["complete"]==q["total"]==27 and not q["active"]: return
        time.sleep(25)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--wait",action="store_true");args=ap.parse_args()
    if args.wait: wait()
    q=read(ROOT/"queue.json")
    check(q["complete"]==q["total"]==27 and not q["failures"],"Incomplete queue")
    rows=[];diagnostics=[];teachers=[];perm_by_subject={}
    audit=dict(groups=0,new_student_runs=0,recomputed_heads=0,source_checks=0,
               max_fold_error=0.,max_metric_error=0.,exact_teacher_hashes=0,max_teacher_window_error=0.)
    msha=run.fixed.sha(run.MANIFEST)
    for subject in range(1,10):
      refp=run.prev.folder(subject,run.SEED,"none")
      check(run.prev.complete(refp),"Missing I reference")
      ref=read(refp/"evaluation.json")
      with np.load(refp/"predictions.npz",allow_pickle=False) as oz:
       oy=oz["y"].copy();ouid=oz["uids"].copy()
       for student in run.old.STUDENTS:
        for h in HEADS:
         m=run.old.metric(oy,oz[f"{student}_I_temporal_ce_{h}"])
         rr=ref["students"][student]["I_temporal_ce"]["metrics"][h]
         check(all(abs(m[k]-rr[k])<1e-9 for k in METRICS),"I metric mismatch")
         rows.append(dict(teacher="shared",student=student,subject=subject,seed=run.SEED,
                          arm="I",head=h,**m))
      for teacher in run.old.TEACHERS:
       p=run.folder(teacher,subject)
       check(run.done(p),"Missing group")
       e=read(p/"evaluation.json")
       check(e["manifest_sha256"]==msha and e["scope"]=="inner_validation" and
             e["source_I_sha256"]==run.fixed.sha(refp/"evaluation.json") and
             e["train_uid_sha256"]==ref["train_uid_sha256"] and
             e["val_uid_sha256"]==ref["val_uid_sha256"] and
             e["order_sha256"]==ref["order_sha256"],"Source mismatch")
       ph=e["permutation_sha256"]
       check(perm_by_subject.setdefault(subject,ph)==ph,"Permutation differs by teacher")
       tp=ROOT/"teacher_features"/run.old.DATASET/f"s{subject}_seed{run.SEED}"/teacher
       tr=read(tp/"evaluation.json")
       check(read(tp/"completion.json")=={n:run.fixed.sha(tp/n) for n in ("evaluation.json","features.npz")},
             "Teacher feature completion mismatch")
       check(tr["feature_sha256"]==e["teacher_feature_sha256"] and
             tr["identity"]["train_uid_sha256"]==e["train_uid_sha256"],"Teacher feature source mismatch")
       with np.load(tp/"features.npz",allow_pickle=False) as tz:
        tf=tz["features"]
        check(tf.shape[0]==29 and run.fixed.array_sha(tf)==tr["feature_sha256"],"Teacher feature hash mismatch")
       audit["exact_teacher_hashes"]+=int(tr["exact_window_hash"])
       audit["max_teacher_window_error"]=max(audit["max_teacher_window_error"],tr["max_window_abs_error"])
       teachers.append(dict(teacher=teacher,subject=subject,**tr))
       with np.load(p/"predictions.npz",allow_pickle=False) as z:
        y=z["y"];check(np.array_equal(y,oy) and np.array_equal(z["uids"],ouid),"Validation UID mismatch")
        for student in run.old.STUDENTS:
         base=ref["students"][student]["I_temporal_ce"]["trace"]
         for arm,code in zip(run.ARMS,("R","S")):
          rec=e["students"][student][arm];t=rec["trace"]
          for k in ("initial_model_sha256","train_sha","val_sha","stream_end","updates",
                    "head_init","head_lr","optimizer","kd_weight","warmup_epochs","ramp_epochs","alpha"):
           check(t[k]==base[k],"I training mismatch "+k)
          check(t["permutation_sha256"]==ph,"Permutation mismatch")
          audit["source_checks"]+=1
          audit["new_student_runs"]+=1
          audit["max_fold_error"]=max(audit["max_fold_error"],t["max_abs_fold_error"])
          diagnostics.append(dict(teacher=teacher,student=student,subject=subject,arm=code,**t))
          for h in HEADS:
           a=z[f"{student}_{arm}_{h}"]
           check(a.shape==(14,2) and np.isfinite(a).all(),"Invalid scores")
           m=run.old.metric(y,a)
           for k in METRICS:
            err=abs(m[k]-rec["metrics"][h][k])
            audit["max_metric_error"]=max(audit["max_metric_error"],err)
            check(err<1e-9,"Metric mismatch")
           rows.append(dict(teacher=teacher,student=student,subject=subject,seed=run.SEED,arm=code,head=h,**m))
           audit["recomputed_heads"]+=1
       audit["groups"]+=1
    check(audit["groups"]==27 and audit["new_student_runs"]==162 and audit["recomputed_heads"]==486,
          "Coverage mismatch")
    index={(r["teacher"],r["student"],r["subject"],r["arm"],r["head"]):r for r in rows}
    check(len(index)==len(rows)==567,"Duplicate or missing rows")
    def get(t,s,u,a,h,metric):
        return index[("shared" if a=="I" else t,s,u,a,h)][metric]
    agg=[];paired=[]
    ts=run.old.TEACHERS;ss=run.old.STUDENTS
    scopes=[("overall",ts,ss)]+[(s,ts,(s,)) for s in ss]+[(t, (t,),ss) for t in ts]+[
        (t+"_"+s,(t,),(s,)) for t in ts for s in ss]
    for scope,tt,ss2 in scopes:
     for h in HEADS:
      for metric in METRICS:
       vals={a:[st.mean(get(t,s,u,a,h,metric) for t in tt for s in ss2) for u in range(1,10)]
             for a in ARMS}
       for a in ARMS:
        agg.append(dict(scope=scope,head=h,metric=metric,arm=a,contrast="",**stats(vals[a])))
       for c in CONTRASTS:
        a,b=c.split("-");d=[x-y for x,y in zip(vals[a],vals[b])]
        agg.append(dict(scope=scope,head=h,metric=metric,arm="",contrast=c,**stats(d)))
        for u,x,y,v in zip(range(1,10),vals[a],vals[b],d):
         paired.append(dict(scope=scope,head=h,metric=metric,contrast=c,subject=u,
                            first=x,second=y,difference=v))
    OUT.mkdir(parents=True,exist_ok=True)
    for filename,data in (("metric_records.csv",rows),("aggregate_summary.csv",agg),("paired_subjects.csv",paired)):
     keys=sorted(set().union(*(d.keys() for d in data)))
     with (OUT/filename).open("w",newline="") as f:
      w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(data)
    write(OUT/"relation_diagnostics.json",diagnostics)
    write(OUT/"teacher_replay_audit.json",teachers)
    write(ROOT/"summary_input.json",dict(meta=dict(scope="inner_validation",seed=run.SEED,
          manifest_sha256=msha),runs=rows))
    audit["summary_input_sha256"]=run.fixed.sha(ROOT/"summary_input.json")
    write(ROOT/"summary_audit.json",audit)
    def find(scope,h,a=None,c=None):
     return next(r for r in agg if r["scope"]==scope and r["head"]==h and
                 r["metric"]==METRICS[0] and r["arm"]==(a or "") and r["contrast"]==(c or ""))
    lines=["# MI 类内试次关系蒸馏先导实验","",
           "BNCI2014001 左右手，9 人，种子 666，三教师 × 三学生。仅校准内验证，未访问外层测试集。","",
           "I 为复用的逐窗真实标签 CE。R 在 I 上添加真实配对的类内相似关系损失。S 使用相同损失，教师试次在每人每类内固定无不动点置换。","",
           "以每人等权汇总，教师和学生等权。I 在教师间共享。95% 配对 t 区间以 9 人为单位，未校正多重比较。","",
           "| 方法 | 主头 BA % | 辅助头 BA % | 融合 BA % |","|---|---:|---:|---:|"]
    for a in ARMS:
     lines.append("| "+a+" | "+" | ".join(f'{find("overall",h,a=a)["mean"]:.2f}' for h in HEADS)+" |")
    lines+=["","## 配对差","", "| 对比 | 融合百分点 [95% CI] | 主头百分点 [95% CI] | 融合胜/平/负 |",
            "|---|---:|---:|---:|"]
    for c in CONTRASTS:
     f=find("overall","fused",c=c);m=find("overall","main",c=c)
     lines.append(f'| {c} | {f["mean"]:+.2f} [{f["ci_low"]:+.2f}, {f["ci_high"]:+.2f}] | '
                  f'{m["mean"]:+.2f} [{m["ci_low"]:+.2f}, {m["ci_high"]:+.2f}] | '
                  f'{f["positive"]}/{f["tie"]}/{f["negative"]} |')
    lines+=["","## 分师生组合融合差","", "| 教师 | 学生 | R−I | R−S | S−I |","|---|---|---:|---:|---:|"]
    for t in ts:
     for s in ss:
      lines.append("| "+t+" | "+s+" | "+" | ".join(f'{find(t+"_"+s,"fused",c=c)["mean"]:+.2f}' for c in CONTRASTS)+" |")
    lines+=["","## 训练内关系诊断","",
            "相关为类内中心化后两两余弦向量的 Pearson 相关。终态在 29 条训练试次的 eval 特征上计算。","",
            "| 方法 | 训练早期批相关 | 后期批相关 | 终态真实关系 | 终态打乱关系 |","|---|---:|---:|---:|---:|"]
    for a in ("R","S"):
     ds=[r for r in diagnostics if r["arm"]==a]
     vals=[st.mean(r[k] for r in ds if r[k] is not None) for k in
           ("mean_corr_early","mean_corr_late","final_train_eval_true_corr","final_train_eval_shuffled_corr")]
     lines.append("| "+a+" | "+" | ".join(f"{v:.4f}" for v in vals)+" |")
    lines+=["","## 核验与限制","",
            f"完成 {audit['groups']} 个师生被试组，{audit['new_student_runs']} 次新增学生训练，"
            f"{audit['recomputed_heads']} 个新头指标由预测复算。教师窗哈希完全一致 "
            f"{audit['exact_teacher_hashes']}/27，最大窗误差 {audit['max_teacher_window_error']:.3g}。"
            f"最大折叠误差 {audit['max_fold_error']:.3g}。",
            "I 与两种新增方法共享初始化、输入、随机流、更新次数、学习率和融合。关系损失只更新学生。",
            "单种子与少量校准内验证样本限制结论。R−S 反映配对关系是否有帮助，"
            "R−I 才反映加入关系约束后的增量。S 保留类内教师特征集合。"]
    (OUT/"report.md").write_text("\n".join(lines)+"\n")
    print("summary complete",audit,flush=True)

if __name__=="__main__": main()
