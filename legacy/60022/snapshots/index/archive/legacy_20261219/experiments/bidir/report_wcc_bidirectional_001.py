"""Paired subject-level reporting for bidirectional WCC."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import csv,json
from collections import defaultdict
import numpy as np
from scipy.stats import t as student_t
from experiments.bidir import run_wcc_bidirectional_001 as run
from experiments.bidir.queue_wcc_bidirectional_001 import tasks,valid
from experiments.storage import require_report_output
OUT=require_report_output("wcc_bidirectional_001_v1/report.md").parent
HEADS=("main","aux","fused")
CONTRASTS=(("bidirectional","oneway"),("reverse_label_ce","oneway"),("bidirectional","reverse_label_ce"))

def ba(y,p):
    return 100*float(np.mean([np.mean(p[y==c]==c) for c in np.unique(y)]))

def stats(x):
    a=np.asarray(x,float); m=float(a.mean())
    d=float(student_t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a)))
    return dict(mean=m,low=m-d,high=m+d,n=len(a),positive=int((a>1e-8).sum()),
                tie=int((np.abs(a)<=1e-8).sum()),negative=int((a< -1e-8).sum()))

def main():
    run.manifest()
    run.check(all(valid(x) for x in tasks()),"Incomplete groups")
    scores={}; diag=defaultdict(lambda:defaultdict(int)); folds=[]; grads=[]; times=[]
    for teacher,sub,seed in tasks():
        p=run.folder(teacher,sub,seed)
        r=run.protocol.read(p/"evaluation.json")
        folds.append(r["baseline_audit"])
        times.append(r["baseline_teacher"]["train_seconds"])
        grads.append(r["reverse_label_teacher"]["backbone_reverse_grad_norm"])
        with np.load(p/"predictions.npz",allow_pickle=False) as z:
            y=z["y"]
            for s in run.old.STUDENTS:
                tr=r["students"][s]["bidirectional"]
                folds.append(dict(max_fold_error=tr["max_abs_fold_error"]))
                grads.append(tr["backbone_reverse_grad_norm"])
                folds.append(dict(max_fold_error=r["students"][s]["reverse_label_ce_student"]["max_abs_fold_error"]))
                times.append(tr["train_seconds"])
                for side in ("student","teacher"):
                    pred={}
                    for mode in run.ARMS:
                        for h in HEADS:
                            if side=="student":
                                key=f"{s}_{mode}_student_{h}"
                            elif mode=="bidirectional":
                                key=f"{s}_{mode}_teacher_{h}"
                            else:
                                key=f"teacher_{mode}_{h}"
                            pred[(mode,h)]=z[key].argmax(1)
                            scores[(teacher,s,sub,seed,mode,side,h)]=ba(y,pred[(mode,h)])
                    for mode,base in CONTRASTS:
                        for h in HEADS:
                            a,b=pred[(mode,h)],pred[(base,h)]
                            d=diag[(side,mode+"-"+base,h)]
                            d["n"]+=len(y);d["changed"]+=int((a!=b).sum())
                            d["corrected"]+=int(((a==y)&(b!=y)).sum())
                            d["harmed"]+=int(((a!=y)&(b==y)).sum())
    rows=[]
    for teacher in ("all",)+run.old.TEACHERS:
        for s in ("all",)+run.old.STUDENTS:
            for seed in ("all",)+run.old.SEEDS:
                ts=run.old.TEACHERS if teacher=="all" else (teacher,)
                ss=run.old.STUDENTS if s=="all" else (s,)
                zs=run.old.SEEDS if seed=="all" else (seed,)
                def vals(mode,side,h):
                    return np.array([np.mean([scores[(t,s0,n,z,mode,side,h)] for t in ts for s0 in ss for z in zs])
                                     for n in range(1,10)])
                for side in ("student","teacher"):
                    for h in HEADS:
                        for mode in run.ARMS:
                            rows.append(dict(kind="mean",teacher=teacher,student=s,seed=seed,side=side,head=h,
                                             method=mode,**stats(vals(mode,side,h))))
                        for a,b in CONTRASTS:
                            rows.append(dict(kind="difference",teacher=teacher,student=s,seed=seed,side=side,head=h,
                                             method=a+"-"+b,**stats(vals(a,side,h)-vals(b,side,h))))
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    details=dict(manifest_sha256=run.fixed.sha(run.MANIFEST),report_source_sha256=run.fixed.sha(run.fixed.ROOT/"experiments/bidir/report_wcc_bidirectional_001.py"),
                 max_teacher_window_error=max(x.get("max_window_error",0.) for x in folds),
                 max_teacher_native_error=max(x.get("max_native_train_error",0.) for x in folds),
                 max_fold_error=max(x.get("max_fold_error",0.) for x in folds),
                 min_reverse_backbone_gradient=min(grads),mean_recorded_train_seconds=float(np.mean(times)),
                 diagnostics=[dict(side=s,contrast=m,head=h,counts=dict(v)) for (s,m,h),v in diag.items()])
    (OUT/"diagnostics.json").write_text(json.dumps(details,indent=2))
    lines=["# 双向逐窗 WCC 校准内验证","",
           "9 名被试、3 种子、3 教师 × 3 学生。指标为平衡准确率。先在被试内平均种子和适用组合，再以 9 名被试计算双侧 95% t 区间。区间未校正多重比较。","",
           "| 模型侧 | 方法 | 主头 | 辅助头 | 融合 |","|---|---|---:|---:|---:|"]
    def fmt(r): return f"{r['mean']:.2f} [{r['low']:.2f}, {r['high']:.2f}]"
    for side in ("student","teacher"):
        for mode in run.ARMS:
            rr={r["head"]:r for r in rows if r["kind"]=="mean" and r["teacher"]==r["student"]==r["seed"]=="all"
                and r["side"]==side and r["method"]==mode}
            lines.append(f"| {side} | {mode} | "+" | ".join(fmt(rr[h]) for h in HEADS)+" |")
    lines+=["","## 配对差","", "| 模型侧 | 对比 | 头 | 差值 [95% CI] | 正/平/负 |","|---|---|---|---:|---:|"]
    for r in rows:
        if r["kind"]=="difference" and r["teacher"]==r["student"]==r["seed"]=="all":
            lines.append(f"| {r['side']} | {r['method']} | {r['head']} | {fmt(r)} | {r['positive']}/{r['tie']}/{r['negative']} |")
    lines+=["",f"最大教师窗误差 {details['max_teacher_window_error']:.3g}，原生教师轨迹误差 {details['max_teacher_native_error']:.3g}，学生折叠误差 {details['max_fold_error']:.3g}，反向骨干梯度范数最小值 {min(grads):.3g}。",
             "单向学生使用历史 D，三个教师各在被试1种子666验证双向实现的零反向复现。教师原生轨迹和窗轨迹逐组核验。",
             "反向标签组使用 T1 等权逐窗 CE，无学生门控。双向组使用学生置信门控和 T4 KL，二者的温度、门控与梯度尺度不同。",
             "教师和学生各自使用原生批次。大批图保留至小批依次更新完成，所有目标取对应模型更新前预测。跨模型预测时刻可不同。",
             "分教师、学生和种子的结果见 metrics.csv。改对改错计数见 diagnostics.json，含重复试次，不作独立样本推断。"]
    (OUT/"report.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__": main()
