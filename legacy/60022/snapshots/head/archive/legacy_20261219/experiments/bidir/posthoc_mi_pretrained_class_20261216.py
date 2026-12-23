"""Post-hoc paired classification comparisons from completed fold table."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
import csv
from pathlib import Path
import numpy as np
from experiments.bidir.summarize_mi_structure_probes_20261216 import stat,bysub
R=Path("results/mi_pretrained_structure_20261216")
def main():
    with (R/"classification_folds.csv").open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==972
    out=[];subj=[]
    for model in ("cbramod","neurogpt","mirepnet"):
      for condition in ("A","B","C","D"):
        subsets=[("all", [r for r in rows if r["model"]==model and r["condition"]==condition])]
        if model=="mirepnet" and condition=="A":
            subsets += [(st,[r for r in rows if r["model"]==model and r["condition"]==condition and r["student"]==st]) for st in ("ifnet","eegnet","adfcnn")]
        for student,rr in subsets:
            assert len(rr)==(81 if student=="all" else 27)
            vals={k:np.array(bysub(rr,k)) for k in ("H","H_predJ","H_shuffleJ","H_class","teacher_BA")}
            vals.update({"H_predJ-"+k:vals["H_predJ"]-vals[k] for k in ("H","H_shuffleJ","H_class","teacher_BA")})
            for metric,a in vals.items():
                out.append(dict(model=model,condition=condition,student=student,metric=metric,**stat(a)))
                for i,v in enumerate(a,1):subj.append(dict(model=model,condition=condition,student=student,metric=metric,subject=i,value=v))
    for name,data in (("posthoc_class_summary.csv",out),("posthoc_class_subjects.csv",subj)):
        with (R/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    lines=["# 分类增量的事后对照","","每位被试内先等权平均三种子和三学生，再对九人等权。差值按被试配对，区间为未校正 95% t 描述区间，方向为正/平/负人数。此表为事后诊断，不更改筛查规则。","","| 教师 | 条件 | 学生 | 指标 | 均值 | 95% 区间 | 方向 |","|---|---|---|---|---:|---|---|"]
    for r in out:
        lines.append(f"| {r['model']} | {r['condition']} | {r['student']} | {r['metric']} | {r['mean']:.3f} | [{r['ci_low']:.3f}, {r['ci_high']:.3f}] | {r['positive']}/{r['zero']}/{r['negative']} |")
    lines+=["","H_predJ 为学生特征加教师预测 J 的联合分类，H_shuffleJ 为类内错配目标的联合分类，H_class 为教师类别分数参照，teacher_BA 为教师特征独立线性分类。BA 单位为百分比，差值单位为百分点。教师参与验证，不能视为学生独立部署收益。",""]
    (R/"posthoc_class_report.md").write_text("\n".join(lines))
    print("POSTHOC_CLASS_COMPLETE",flush=True)
if __name__=="__main__":main()

