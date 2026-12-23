"""Read-only validation-window diagnostics of completed temporal controls."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import json
import statistics as st
import numpy as np
from experiments.bidir import run_wcc_consistency_001 as run
from experiments.storage import REPORTS_ROOT, require_report_output

OUT=require_report_output(REPORTS_ROOT/run.ROOT.name/"diagnostics_summary.md")
ARMS=run.ARMS
STUDENTS=run.old.STUDENTS

def read(p): return json.loads(p.read_text())
def stats(v):
    run.check(len(v)==9,"Expected 9 subjects")
    m=st.mean(v); h=2.3060041350333704*st.stdev(v)/3
    return dict(mean=m,low=m-h,high=m+h,positive=sum(x>1e-9 for x in v),
                tie=sum(abs(x)<=1e-9 for x in v),negative=sum(x< -1e-9 for x in v))

def main():
    q=read(run.ROOT/"queue.json")
    run.check(q["complete"]==q["total"]==108 and not q["failures"],"Incomplete")
    rec=[]
    for subject in range(1,10):
      for seed in run.old.SEEDS:
        p=run.folder(subject,seed,"none")
        run.check(run.complete(p),"Bad completion")
        ev=read(p/"evaluation.json")
        with np.load(p/"predictions.npz",allow_pickle=False) as z:
          for student in STUDENTS:
            for arm in ARMS:
              key=f"{student}_{arm}"
              a=z[key+"_windows"].astype(np.float64)
              aux=z[key+"_aux"]
              run.check(a.shape==(14,2,4) and aux.shape==(14,2),"Wrong shape")
              a=a-a.max(axis=1,keepdims=True)
              prob=np.exp(a);prob=prob/prob.sum(axis=1,keepdims=True)
              left=prob[:,0,:]
              wd=float(np.mean([np.abs(left[:,i]-left[:,j]).mean()
                                for i in range(4) for j in range(i+1,4)]))
              sd=float(left.mean(-1).std(ddof=0))
              d=ev["students"][student][arm]["diagnostics"]
              run.check(abs(wd-d["mean_window_abs_difference"])<1e-6 and
                        abs(sd-d["left_probability_trial_std"])<1e-6,"Diagnostic mismatch")
              pred=aux.argmax(1)
              rec.append(dict(subject=subject,seed=seed,student=student,arm=arm,
                              window_abs_difference=wd,trial_std=sd,
                              all_same_class=bool((pred==pred[0]).all()),
                              predicted_class=int(pred[0]) if (pred==pred[0]).all() else None))
    def group(arm,student=None):
      return [x for x in rec if x["arm"]==arm and (student is None or x["student"]==student)]
    def by_subject(arm,student,key):
      r=group(arm,student)
      return [st.mean(x[key] for x in r if x["subject"]==s) for s in range(1,10)]
    summary=[]
    for student in STUDENTS+(None,):
      for arm in ARMS:
        r=group(arm,student)
        item=dict(student=student or "overall",arm=arm,n_folds=len(r),
                  all_same_class=sum(x["all_same_class"] for x in r),
                  all_left=sum(x["predicted_class"]==0 for x in r),
                  all_right=sum(x["predicted_class"]==1 for x in r))
        for key in ("window_abs_difference","trial_std"):
            item[key]=stats(by_subject(arm,student,key))
        summary.append(item)
    diffs=[]
    for student in STUDENTS+(None,):
      i=by_subject(ARMS[0],student,"window_abs_difference")
      j=by_subject(ARMS[1],student,"window_abs_difference")
      diffs.append(dict(student=student or "overall",**stats([a-b for a,b in zip(i,j)])))
    lines=["# 时间窗口输出诊断","",
           "仅使用 14 条校准内验证试次的已保存输出。类别索引 0 为左手，1 为右手，由数据源 manifest 的 class_map 核验。",
           "每窗先做 T=1 softmax。窗差是每条试次六种窗对的左手概率绝对差均值，再平均试次。试次标准差是每条试次四窗左手概率均值在 14 条试次间的总体标准差（ddof=0）。",
           "先在被试内平均种子及适用学生，再对 9 人等权平均。区间为 9 人双侧配对 t 区间，未校正多重比较。数值单位为概率（0–1）。","",
           "| 学生 | 方法 | 窗间绝对差 | 试次间标准差 |","|---|---|---:|---:|"]
    for x in summary:
        lines.append(f'| {x["student"]} | {x["arm"]} | {x["window_abs_difference"]["mean"]:.5f} | {x["trial_std"]["mean"]:.5f} |')
    lines+=["","## I 减 J 的窗间绝对差","","| 学生 | 差值 [95% CI] | 正 / 平 / 负（被试） |","|---|---:|---|"]
    for d in diffs:
        lines.append(f'| {d["student"]} | {d["mean"]:+.5f} [{d["low"]:+.5f}, {d["high"]:+.5f}] | {d["positive"]}/{d["tie"]}/{d["negative"]} |')
    lines+=["","## K 的辅助头单类预测","","以实际辅助头 logits 的 argmax 判断每个试次。每个学生 27 个被试种子组合，统计 14 条验证试次全部预测同一类的组合数。","",
            "| 学生 | 全部同类 / 总数 | 全左手 | 全右手 |","|---|---:|---:|---:|"]
    for x in summary:
      if x["arm"]==ARMS[2]:
        lines.append(f'| {x["student"]} | {x["all_same_class"]}/{x["n_folds"]} | {x["all_left"]} | {x["all_right"]} |')
    lines+=["","一致性下降量反映实际输出变化，单类预测可提示坍塌。四窗均值与原长辅助头读出对 EEGNet 可能有细微差异。",
            "本诊断不单独证明准确率变化由一致性引起。"]
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text("\n".join(lines)+"\n")
    (OUT.parent/"diagnostics_extended.json").write_text(json.dumps(dict(summary=summary,paired_I_J=diffs,folds=rec),
        ensure_ascii=False,indent=2)+"\n")
    print("diagnostics complete",flush=True)

if __name__=="__main__": main()
