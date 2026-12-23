"""Summarize matched inner-validation results without accessing outer test data."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import csv,json
from collections import defaultdict
import numpy as np
from scipy.stats import t
from experiments.bidir import run_mi_native_dual_kd_001 as run
from experiments.bidir import run_wcc_consistency_001 as cons
from experiments.bidir.queue_mi_native_dual_kd_001 import tasks,valid
from experiments.storage import require_report_output

OUT=require_report_output("mi_native_dual_kd_001_v1/report.md").parent
CONTRASTS=(("direct_kd","A_native"),("fc_kd","direct_kd"),("temporal_kd","direct_kd"),
           ("temporal_kd","fc_kd"),("fc_kd","fc_ce"),("temporal_kd","temporal_ce"),
           ("temporal_kd","temporal_detach"),("temporal_kd_wcc","temporal_kd"),
           ("temporal_kd_wcc","temporal_ce"),("temporal_kd_wcc","historical_D"),("temporal_kd","historical_J"))

def ba(y,p):
    return 100*float(np.mean([np.mean(p[y==c]==c) for c in np.unique(y)]))

def stats(a):
    a=np.asarray(a,dtype=float)
    m=float(a.mean())
    h=float(t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))) if len(a)>1 else 0.
    return dict(mean=m,low=m-h,high=m+h,n=len(a),positive=int((a>1e-8).sum()),
                tie=int((np.abs(a)<=1e-8).sum()),negative=int((a< -1e-8).sum()))

def main():
    run.manifest()
    run.check(all(valid(q) for q in tasks()),"Incomplete groups; report withheld")
    scores={}
    diag=defaultdict(lambda:defaultdict(int))
    maxfold=0.
    maxdetach=0.
    times=defaultdict(list)
    feature_root=run.require_external_output(run.RESULTS_ROOT/"bidir/mi_discriminative_complementarity_001_3seed_v1")
    for teacher,subject,seed in tasks():
        p=run.folder(teacher,subject,seed)
        rec=run.protocol.read(p/"evaluation.json")
        fp=feature_root/"features"/run.old.DATASET/f"s{subject}_seed{seed}"
        run.check((fp/(teacher+".complete.json")).exists(),"Missing teacher validation features")
        with np.load(fp/(teacher+".npz"),allow_pickle=False) as f:
            ty=f["val_y"].copy()
            tu=f["val_uids"].astype(str).copy()
            tp=f["val_main_logits"].argmax(1)
        with np.load(p/"predictions.npz",allow_pickle=False) as z:
            y=z["y"].copy()
            run.check(np.array_equal(y,ty) and np.array_equal(z["uids"].astype(str),tu),"Teacher validation UID mismatch")
            hp=run.old.group_dir(teacher,subject,seed)
            jp=cons.folder(subject,seed)
            run.check(run.glob.completed(hp,("evaluation.json","predictions.npz")) and cons.complete(jp),"Historical results incomplete")
            with np.load(hp/"predictions.npz",allow_pickle=False) as hz, np.load(jp/"predictions.npz",allow_pickle=False) as jz:
                run.check(np.array_equal(hz["uids"].astype(str),z["uids"].astype(str)) and
                          np.array_equal(jz["uids"].astype(str),z["uids"].astype(str)),"Historical UID mismatch")
                for s in run.old.STUDENTS:
                    for h in ("main","aux","fused"):
                        scores[(teacher,s,subject,seed,"historical_D",h)]=ba(y,hz[f"{s}_D_temporal_{h}"].argmax(1))
                        scores[(teacher,s,subject,seed,"historical_J",h)]=ba(y,jz[f"{s}_J_pooled_ce_{h}"].argmax(1))
            for s in run.old.STUDENTS:
                a=z[f"{s}_A_native"].argmax(1)
                scores[(teacher,s,subject,seed,"A_native","main")]=ba(y,a)
                scores[(teacher,s,subject,seed,"A_native","fused")]=ba(y,a)
                for arm in run.ARMS:
                    tr=rec["students"][s][arm]
                    maxfold=max(maxfold,tr["max_abs_fold_error"])
                    maxdetach=max(maxdetach,tr["max_detached_main_error"] or 0.)
                    times[(s,arm)].append(tr["train_seconds"])
                    for head in ("main","aux","fused"):
                        pred=z[f"{s}_{arm}_{head}"].argmax(1)
                        scores[(teacher,s,subject,seed,arm,head)]=ba(y,pred)
                        d=diag[(s,arm,head)]
                        d["n"]+=len(y)
                        d["changed"]+=int((pred!=a).sum())
                        d["corrected"]+=int(((a!=y)&(pred==y)).sum())
                        d["harmed"]+=int(((a==y)&(pred!=y)).sum())
                        for label,mask in (("all",np.ones(len(y),dtype=bool)),
                            ("teacher_a_disagree",tp!=a),("teacher_wrong",tp!=y),
                            ("changed",pred!=a)):
                            d[label+"_n"]+=int(mask.sum())
                            d[label+"_teacher_match"]+=int(((pred==tp)&mask).sum())
                            d[label+"_a_teacher_match"]+=int(((a==tp)&mask).sum())
    heads=("main","aux","fused")
    arms=("A_native",)+run.ARMS+("historical_D","historical_J")
    rows=[]
    for teacher in ("all",)+run.old.TEACHERS:
        for student in ("all",)+run.old.STUDENTS:
            ts=run.old.TEACHERS if teacher=="all" else (teacher,)
            ss=run.old.STUDENTS if student=="all" else (student,)
            def subj(arm,head):
                if arm=="A_native" and head=="aux": return None
                return np.array([np.mean([scores[(t0,s0,n,z,arm,head)] for t0 in ts for s0 in ss
                                            for z in run.old.SEEDS]) for n in range(1,10)])
            for arm in arms:
                for head in heads:
                    v=subj(arm,head)
                    if v is not None: rows.append(dict(kind="mean",teacher=teacher,student=student,arm=arm,head=head,**stats(v)))
            for a,b in CONTRASTS+tuple((arm,"A_native") for arm in run.ARMS):
                for head in heads:
                    av,bv=subj(a,head),subj(b,head)
                    if av is None or bv is None: continue
                    rows.append(dict(kind="difference",teacher=teacher,student=student,arm=a+"-"+b,head=head,**stats(av-bv)))
            for arm in run.ARMS:
                rows.append(dict(kind="fusion_gain",teacher=teacher,student=student,arm=arm,head="fused-main",
                                 **stats(subj(arm,"fused")-subj(arm,"main"))))
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    details=dict(manifest_sha256=run.fixed.sha(run.MANIFEST),max_fold_error=maxfold,max_detached_main_error=maxdetach,
                 diagnostics=[dict(student=s,arm=a,head=h,counts=dict(v)) for (s,a,h),v in diag.items()],
                 training_seconds=[dict(student=s,arm=a,mean=float(np.mean(v))) for (s,a),v in times.items()])
    (OUT/"diagnostics.json").write_text(json.dumps(details,indent=2))
    lines=["# 原生教师整段蒸馏校准内验证","",
           "9 名被试，3 种子，3 教师 × 3 学生。指标为平衡准确率，先在被试内平均种子及适用组合，再计算被试均值和未校正双侧 95% t 区间。","",
           "| 方法 | 主头 | 辅助头 | 融合 |","|---|---:|---:|---:|"]
    def fmt(r): return f"{r['mean']:.2f} [{r['low']:.2f}, {r['high']:.2f}]"
    for arm in arms:
        rr={r["head"]:r for r in rows if r["kind"]=="mean" and r["teacher"]=="all" and r["student"]=="all" and r["arm"]==arm}
        lines.append("| "+arm+" | "+" | ".join(fmt(rr[h]) if h in rr else "—" for h in heads)+" |")
    lines+=["","## 配对差","", "| 对比 | 头 | 差值 [95% CI] | 正/平/负 |","|---|---|---:|---:|"]
    for r in rows:
        if r["teacher"]==r["student"]=="all" and r["kind"] in ("difference","fusion_gain"):
            lines.append(f"| {r['arm']} | {r['head']} | {fmt(r)} | {r['positive']}/{r['tie']}/{r['negative']} |")
    lines+=["",f"折叠最大绝对误差 {maxfold:.3g}，阻断组主头与 A 最大误差 {maxdetach:.3g}。",
             "分学生和教师的统计见 metrics.csv。改判、教师同判计数及耗时见 diagnostics.json。",
             "历史 D 使用逐窗目标与门控，历史 J 使用四窗均值 CE 及原 WCC 学习率和联合裁剪。两者只作为历史配对参考。",
             "诊断计数包含同一试次在不同种子和组合的重复，不作为独立样本推断。"]
    (OUT/"report.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__": main()
