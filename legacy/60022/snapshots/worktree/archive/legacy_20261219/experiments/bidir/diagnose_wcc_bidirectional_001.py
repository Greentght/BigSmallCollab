"""Diagnose saved bidirectional WCC predictions without training."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import json
from collections import defaultdict
import numpy as np
from experiments.bidir import run_wcc_bidirectional_001 as run
from experiments.bidir.queue_wcc_bidirectional_001 import tasks,valid
from experiments.bidir.report_wcc_bidirectional_001 import ba,OUT

def main():
    run.manifest()
    run.check(all(valid(x) for x in tasks()),"Incomplete groups")
    aux=defaultdict(lambda:defaultdict(float))
    diff=defaultdict(list)
    grad=defaultdict(list)
    nonfinite=0
    fusion_error=0.
    for t,sub,seed in tasks():
        p=run.folder(t,sub,seed)
        rec=run.protocol.read(p/"evaluation.json")
        with np.load(p/"predictions.npz",allow_pickle=False) as z:
            y=z["y"]
            bad=sum(int((~np.isfinite(z[k])).sum()) for k in z.files if k not in ("y","uids"))
            nonfinite+=bad
            if bad: continue
            for s in run.old.STUDENTS:
                g=rec["students"][s]["bidirectional"]["backbone_reverse_grad_norm"]
                grad[(t,s)].append(g)
                tp={}; sp={}
                for side in ("teacher","student"):
                    for mode in run.ARMS:
                        for head in ("main","aux","fused"):
                            if side=="student": key=f"{s}_{mode}_student_{head}"
                            elif mode=="bidirectional": key=f"{s}_{mode}_teacher_{head}"
                            else: key=f"teacher_{mode}_{head}"
                            a=z[key]
                            pred=a.argmax(1)
                            if head=="aux":
                                d=aux[(t,s,side,mode)]
                                d["groups"]+=1;d["single_class"]+=int(len(np.unique(pred))==1)
                                d["class1_fraction_sum"]+=float((pred==1).mean())
                                d["majority_fraction_sum"]+=float(max((pred==0).mean(),(pred==1).mean()))
                            if side=="teacher": tp[(mode,head)]=a.copy()
                            else: sp[(mode,head)]=pred
                    if side=="teacher":
                        for mode in run.ARMS:
                            fusion_error=max(fusion_error,float(np.max(np.abs(
                                tp[(mode,"fused")]-(.5*tp[(mode,"main")]+.5*tp[(mode,"aux")])))))
                td=ba(y,tp[("bidirectional","main")].argmax(1))-ba(y,tp[("oneway","main")].argmax(1))
                sd=ba(y,sp[("bidirectional","fused")])-ba(y,sp[("oneway","fused")])
                tc=ba(y,tp[("bidirectional","main")].argmax(1))-ba(y,tp[("reverse_label_ce","main")].argmax(1))
                diff[(t,s)].append((td,sd,tc))
    rows=[]
    for (t,s),v in diff.items():
        a=np.asarray(v)
        gg=np.asarray(grad[(t,s)])
        rows.append(dict(teacher=t,student=s,teacher_main_delta=float(a[:,0].mean()),
            student_fused_delta=float(a[:,1].mean()),teacher_main_vs_label=float(a[:,2].mean()),
            simultaneous_improvement=bool((a.mean(0)[:2]>1e-8).all()),
            group_simultaneous_improvement=int(((a[:,0]>1e-8)&(a[:,1]>1e-8)).sum()),
            gradient_min=float(gg.min()),gradient_median=float(np.median(gg)),gradient_max=float(gg.max()),
            gradient_nonfinite=int((~np.isfinite(gg)).sum())))
    bias=[dict(teacher=t,student=s,side=side,method=m,groups=int(d["groups"]),
          single_class=int(d["single_class"]),class1_fraction=d["class1_fraction_sum"]/d["groups"],
          majority_fraction=d["majority_fraction_sum"]/d["groups"]) for (t,s,side,m),d in aux.items()]
    out=dict(source_sha256=run.fixed.sha(run.fixed.ROOT/"experiments/bidir/diagnose_wcc_bidirectional_001.py"),
             nonfinite_logit_values=nonfinite,teacher_fusion_max_error=fusion_error,
             simultaneous_combinations=sum(r["simultaneous_improvement"] for r in rows),
             simultaneous_subject_seed_pairs=sum(r["group_simultaneous_improvement"] for r in rows),
             combinations=rows,auxiliary_bias=bias)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"diagnosis.json").write_text(json.dumps(out,indent=2))
    lines=["# 双向 WCC 预测诊断","",
      "仅使用已保存的校准内预测。每个师生组合有 9 人 × 3 种子共 27 组，每组 14 条验证试次。单类指该组辅助头的 14 条试次全部预测同一类。教师单向与标签教师跨学生复用，以下按师生组合列示。","",
      "| 教师 | 学生 | 学生辅助单类 单向/双向/标签 | 教师辅助单类 单向/双向/标签 | 教师主头双向−单向 | 学生融合双向−单向 | 教师主头双向−标签 |","|---|---|---:|---:|---:|---:|---:|"]
    lookup={(r["teacher"],r["student"],r["side"],r["method"]):r for r in bias}
    for r in rows:
        t,s=r["teacher"],r["student"]
        def counts(side):
            return "/".join(str(lookup[(t,s,side,m)]["single_class"]) for m in run.ARMS)
        lines.append(f"| {t} | {s} | {counts('student')} | {counts('teacher')} | {r['teacher_main_delta']:+.2f} | {r['student_fused_delta']:+.2f} | {r['teacher_main_vs_label']:+.2f} |")
    lines+=["",f"教师主头与学生融合同时改善 {out['simultaneous_combinations']}/9 个组合，按每被试种子组计 {out['simultaneous_subject_seed_pairs']}/243。组合均值先对种子及被试等权平均。","",
      f"非有限预测值 {nonfinite}，教师融合最大重算误差 {fusion_error:.3g}。教师融合为原生 logits 与探针时间均值 logits 各占 0.5。","",
      "梯度统计为每次训练首次启用反向损失时的教师骨干梯度范数，详细范围见 diagnosis.json。训练每步执行非有限梯度裁剪检查。此处未保存全程梯度曲线。单类组计数和类别比例为描述性诊断。"]
    (OUT/"diagnosis.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__": main()
