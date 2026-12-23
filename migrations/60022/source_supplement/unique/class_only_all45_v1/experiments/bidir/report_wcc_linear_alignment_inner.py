"""Report verified paired Linear alignment controls on internal validation."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import csv
from collections import defaultdict
from statistics import mean
import numpy as np
from experiments.bidir import wcc_linear_alignment_inner as a
from experiments.bidir.report_wcc_linear_aggregate import measures, interval

HEADS=("main","aux","fusion")
CONTRASTS=(("post","pre"),("post","ce"),("pre","ce"))

def main():
    *_,doc=a.context()
    a.check(a.read(a.ROOT/"manifest.json")==doc,"Manifest drift")
    identity=a.f.digest(doc)
    values=defaultdict(dict)
    parity=[]
    for ds,s,z in a.jobs():
        job=(ds,s,z)
        a.check(a.valid(job,identity),f"Incomplete {job}")
        path=a.folder(job)
        rec=a.read(path/"evaluation.json")
        parity.append(rec["original_replay"])
        with np.load(path/"predictions.npz",allow_pickle=False) as data:
            y=data["y"]
            a.check(data["uids"].astype(str).tolist()==rec["val"],f"UID mismatch {job}")
            for arm in a.ARMS:
                main,aux,fusion=(data[arm+"_"+h] for h in HEADS)
                a.check(np.allclose(fusion,(main+aux)*.5,rtol=1e-5,atol=1e-5),f"Fusion mismatch {job}")
                for h in HEADS:
                    values[ds,s,z][arm,h]=measures(data[arm+"_"+h],y)
    lines=["# Linear 前后对齐与无蒸馏对照","","81/81 组，NeuroGPT → IFNet。校准集内验证，外测未使用。",
           "BA 为各类召回率均值，Accuracy 为准确率。先在被试内平均三个种子，再等权平均被试。配对区间为被试层面的双侧 t 95% 区间，未作多重比较校正。",
           "CE 为主头 CE + 学生学习的整段 Linear 辅助 CE。pre 额外使用逐窗 KL，post 额外使用双方各自 Linear 后的整段 KL。两者使用相同的教师逐窗熵门控总质量和温度平方。融合为两头 logits 各半。","",
           "## 表现","","|任务|条件|头|被试数|BA (%)|Accuracy (%)|","|---|---|---|---:|---:|---:|"]
    csvrows=[]
    for ds in sorted({k[0] for k in values}):
        subs=sorted({s for d,s,z in values if d==ds})
        for arm in a.ARMS:
            for head in HEADS:
                ba,acc=(mean(mean(values[ds,s,z][arm,head][i] for z in (666,667,668)) for s in subs) for i in (0,1))
                lines.append(f"|{ds}|{arm}|{head}|{len(subs)}|{ba:.2f}|{acc:.2f}|")
                csvrows.append(dict(dataset=ds,arm=arm,head=head,subjects=len(subs),BA=ba,Accuracy=acc))
    lines+=["","## 配对差值（百分点）","","|任务|对比|头|指标|差值 [95% CI]|胜/平/负|666|667|668|","|---|---|---|---|---:|---|---:|---:|---:|"]
    for ds in sorted({k[0] for k in values}):
        subs=sorted({s for d,s,z in values if d==ds})
        for first,second in CONTRASTS:
            for head in HEADS:
                for metric,i in (("BA",0),("Accuracy",1)):
                    delta=lambda s,z: values[ds,s,z][first,head][i]-values[ds,s,z][second,head][i]
                    diffs=[mean(delta(s,z) for z in (666,667,668)) for s in subs]
                    mid,lo,hi=interval(diffs)
                    pos=sum(d>1e-10 for d in diffs); neg=sum(d< -1e-10 for d in diffs)
                    seeds=[mean(delta(s,z) for s in subs) for z in (666,667,668)]
                    lines.append(f"|{ds}|{first}−{second}|{head}|{metric}|{mid:.2f} [{lo:.2f}, {hi:.2f}]|{pos}/{len(diffs)-pos-neg}/{neg}|"+ "|".join(f"{v:.2f}" for v in seeds)+"|")
    lines+=["","## 原 learned 重放核对","",
            f"教师目标哈希一致 {sum(p['target_hash_match'] for p in parity)}/{len(parity)}，教师聚合层哈希一致 {sum(p['teacher_aggregate_match'] for p in parity)}/{len(parity)}。"]
    for head in HEADS:
        mx=max(p[head]["max_abs"] for p in parity)
        dif=sum(p[head]["prediction_differences"] for p in parity)
        lines.append(f"{head} 最大绝对差 {mx:.8g}，预测类别不同 {dif} 条。")
    a.REPORT.mkdir(parents=True,exist_ok=True)
    (a.REPORT/"report.md").write_text("\n".join(lines)+"\n")
    with (a.REPORT/"summary.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(csvrows[0])); writer.writeheader(); writer.writerows(csvrows)
    print("verified",len(values),a.REPORT,flush=True)

if __name__=="__main__": main()

