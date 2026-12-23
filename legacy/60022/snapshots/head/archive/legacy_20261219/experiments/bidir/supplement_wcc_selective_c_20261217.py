"""Supplementary read-only checks of completed selective WCC predictions."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[key]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import csv
import numpy as np
from experiments.bidir import wcc_selective_c_20261217 as p
from experiments.bidir.report_wcc_selective_c_20261217 import OUT,ba,stats
from sklearn.metrics import roc_auc_score

def write(name,rows):
    with (OUT/name).open("w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    jobs=p.a.jobs()
    p.check(all(p.valid(j) for j in jobs),"Incomplete")
    refchecks=[]; scale=[]; p300=[]; ss={}
    for ds,s,z in jobs:
        folder=p.folder((ds,s,z)); rec=p.a.read(folder/"evaluation.json")
        with np.load(folder/"predictions.npz",allow_pickle=False) as d, np.load(p.a.folder((ds,s,z))/"predictions.npz",allow_pickle=False) as old:
            for arm,orig in (("A","ce"),("C","post")):
                for head in ("main","aux","fusion"):
                    new=d[arm+"_"+head]; prev=old[orig+"_"+head]
                    p.check(np.array_equal(new,prev),"Reused prediction mismatch")
                    refchecks.append(dict(dataset=ds,subject=s,seed=z,arm=arm,head=head,exact=True))
            for arm in ("E","F"):
                ar=rec["arms"][arm]
                if ar["selected"]>0:
                    scale.append(dict(dataset=ds,arm=arm,scale=ar["scale"]))
            y=d["y"]
            for arm in ("A","C","D","E","F"):
                logits=d[arm+"_main"]
                if ds=="BNCI2014008":
                    pred=logits.argmax(1)
                    p300.append(dict(subject=s,seed=z,arm=arm,ba=ba(y,logits),
                        target_recall=100*(pred[y==0]==0).mean(),
                        nontarget_recall=100*(pred[y==1]==1).mean(),
                        auroc=100*roc_auc_score(y==0,logits[:,0]-logits[:,1])))
                if ds=="Nakanishi2015":
                    ss[s,z,arm]=ba(y,d[arm+"_fusion"])
    write("reused_prediction_check.csv",refchecks)
    summary=[]
    for arm in ("A","C","D","E","F"):
        for metric in ("ba","target_recall","nontarget_recall","auroc"):
            vals=[np.mean([r[metric] for r in p300 if r["subject"]==s and r["arm"]==arm]) for s in range(1,9)]
            summary.append(dict(arm=arm,metric=metric,**stats(vals)))
    write("p300_main_summary.csv",summary)
    scale_summary=[]
    for ds in ("BNCI2014001","BNCI2014008","Nakanishi2015"):
        for arm in ("E","F"):
            vals=[r["scale"] for r in scale if r["dataset"]==ds and r["arm"]==arm]
            scale_summary.append(dict(dataset=ds,arm=arm,nonempty=len(vals),median=float(np.median(vals)) if vals else "",
                maximum=float(max(vals)) if vals else ""))
    write("nonempty_scale_summary.csv",scale_summary)
    srows=[]
    for u,v in (("F","C"),("E","C")):
        vals=[np.mean([ss[s,z,u]-ss[s,z,v] for z in (666,667,668)]) for s in range(1,11)]
        srows.append(dict(contrast=u+"-"+v,seed="all",**stats(vals)))
        for z in (666,667,668):
            vals=[ss[s,z,u]-ss[s,z,v] for s in range(1,11)]
            srows.append(dict(contrast=u+"-"+v,seed=z,**stats(vals)))
    write("ssvep_extra_contrasts.csv",srows)
    lines=["# 补充核验","",
      "复核 A/C 的主头、辅助头与等权融合 logits，共 486 个数组与原存档逐元素一致。空掩码的三头逐元素比较见 empty_mask_parity.csv。",
      "选样统计按训练行出现次数汇总，重复种子分别计数。完整教师正确率以实际被选中的训练行数为分母。E/F 重叠度为所有划分交集数之和除以并集数之和。缩放仅汇总非空掩码。","",
      "|任务|E 条数范围|中位数|空/≤1/≤3|D/E/F 完整教师正确率|E/F Jaccard|",
      "|---|---:|---:|---:|---:|---:|"]
    with (OUT/"selection_summary.csv").open() as fh:
        import csv
        sr=list(csv.DictReader(fh))
    for ds in ("BNCI2014001","BNCI2014008","Nakanishi2015"):
        r={x["arm"]:x for x in sr if x["dataset"]==ds}
        e=r["E"]; rates="/".join(f'{100*float(r[a]["full_teacher_correct_fraction"]):.2f}%' for a in ("D","E","F"))
        lines.append(f'|{ds}|{e["selected_min"]}–{e["selected_max"]}|{e["selected_median"]}|{e["empty"]}/{e["at_most_1"]}/{e["at_most_3"]}|{rates}|{float(e["ef_jaccard"]):.3f}|')
    lines+=["","|任务|组|非空折|缩放中位数|最大值|","|---|---|---:|---:|---:|"]
    for r in scale_summary:
        lines.append(f'|{r["dataset"]}|{r["arm"]}|{r["nonempty"]}|{r["median"]:.2f}|{r["maximum"]:.2f}|')
    lines+=["","|P300 主头|BA|目标召回|非目标召回|AUROC|","|---|---:|---:|---:|---:|"]
    for arm in ("A","C","D","E","F"):
        r={x["metric"]:x["mean"] for x in summary if x["arm"]==arm}
        lines.append(f'|{arm}|{r["ba"]:.2f}|{r["target_recall"]:.2f}|{r["nontarget_recall"]:.2f}|{r["auroc"]:.2f}|')
    lines+=["","|SSVEP 等权融合|种子|差值 [95% 区间]|正/平/负|","|---|---|---:|---:|"]
    for r in srows:
        lines.append(f'|{r["contrast"]}|{r["seed"]}|{r["mean"]:.2f} [{r["lo"]:.2f}, {r["hi"]:.2f}]|{r["positive"]}/{r["tie"]}/{r["negative"]}|')
    lines+=["","区间按被试配对计算。缩放很大且部分折选样极少，可能影响训练稳定性。数据仅覆盖校准集内部验证，不能据此推断外测效果。"]
    (OUT/"supplement.md").write_text("\n".join(lines)+"\n")
    print("SUPPLEMENT verified",len(refchecks),"reused arrays",flush=True)

if __name__=="__main__": main()
