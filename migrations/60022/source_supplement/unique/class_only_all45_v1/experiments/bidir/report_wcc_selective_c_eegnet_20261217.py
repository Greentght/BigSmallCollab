"""Summarize completed selective WCC results, using subjects as the paired unit."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[key]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import csv
from collections import defaultdict
import numpy as np
from scipy.stats import t
from sklearn.metrics import roc_auc_score
from experiments.bidir import wcc_selective_c_eegnet_20261217 as p
from experiments.storage import REPORTS_ROOT,require_report_output

OUT=require_report_output(REPORTS_ROOT/"wcc_selective_c_eegnet_20261217"/"report.md").parent
ARMS=("A","C","D","E","F")
FIXED={"BNCI2014001":.8,"BNCI2014008":0.,"Nakanishi2015":.7}
CONTRASTS=(("C","A"),("E","F"),("E","C"),("E","A"),("D","C"),("D","A"),("E","D"))

def write_csv(name,rows):
    with (OUT/name).open("w",newline="") as fh:
        writer=csv.DictWriter(fh,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

def ba(y,score):
    pred=score.argmax(1)
    return 100*np.mean([(pred[y==k]==k).mean() for k in np.unique(y)])

def stats(vals):
    vals=np.asarray(vals,dtype=float); n=len(vals)
    mean=float(vals.mean())
    half=float(t.ppf(.975,n-1)*vals.std(ddof=1)/np.sqrt(n)) if n>1 else 0.
    eps=1e-9
    return dict(mean=mean,lo=mean-half,hi=mean+half,positive=int((vals>eps).sum()),
                tie=int((np.abs(vals)<=eps).sum()),negative=int((vals < -eps).sum()),n=n)

def main():
    jobs=p.a.jobs()
    p.check(all(p.valid(j) for j in jobs),"Incomplete jobs")
    OUT.mkdir(parents=True,exist_ok=True)
    folds=[]; audits=[]; lookup={}
    for ds,s,z in jobs:
        folder=p.folder((ds,s,z)); rec=p.a.read(folder/"evaluation.json")
        with np.load(folder/"predictions.npz",allow_pickle=False) as d:
            y=d["y"]; ty=d["train_y"]
            p.check(rec["oof_coverage"]==len(ty),"Incomplete OOF coverage")
            p.check(len(d["mask_E"])==len(ty) and d["mask_E"].sum()==d["mask_F"].sum(),"Mask count")
            p.check(np.all(~d["mask_E"]|d["mask_D"]),"E not subset D")
            for arm in ARMS:
                main=d[arm+"_main"]; aux=d[arm+"_aux"]
                scores=dict(main=main,aux=aux,fusion=(main+aux)*.5,
                            fixed=(1-FIXED[ds])*main+FIXED[ds]*aux)
                p.check(np.max(np.abs(scores["fusion"]-d[arm+"_fusion"]))<1e-6,"Fusion mismatch")
                for head,score in scores.items():
                    value=float(ba(y,score))
                    row=dict(dataset=ds,subject=s,seed=z,arm=arm,head=head,ba=value,
                             target_recall="",nontarget_recall="",auroc="")
                    if ds=="BNCI2014008" and head=="main":
                        pred=score.argmax(1)
                        row.update(target_recall=100*float((pred[y==0]==0).mean()),
                                   nontarget_recall=100*float((pred[y==1]==1).mean()),
                                   auroc=100*float(roc_auc_score(y==0,score[:,0]-score[:,1])))
                    folds.append(row); lookup[ds,s,z,arm,head]=value
            for arm in ("D","E","F"):
                mask=d["mask_"+arm]
                counts=np.bincount(ty[mask],minlength=int(ty.max())+1)
                ar=rec["arms"][arm]
                audits.append(dict(dataset=ds,subject=s,seed=z,arm=arm,n_train=len(ty),
                    n_selected=int(mask.sum()),target_count=int(counts[0]),
                    target_fraction=float(counts[0]/max(1,mask.sum())),
                    mass_total=ar["mass_total"],mass_selected=ar["mass_selected"],scale=ar["scale"],
                    oof_full_agreement=rec["oof_full_teacher_correct_agreement"],
                    oof_teacher_correct=rec["oof_teacher_correct"],full_teacher_correct=rec["full_teacher_correct"]))
    write_csv("fold_metrics.csv",folds); write_csv("selection_audit.csv",audits)
    summaries=[]; contrasts=[]; subject_diffs=[]; seed_diffs=[]; simultaneous=[]
    for ds in FIXED:
        subjects=sorted({s for d,s,z in jobs if d==ds}); seeds=(666,667,668)
        for head in ("main","aux","fusion","fixed"):
            for arm in ARMS:
                vals=[np.mean([lookup[ds,s,z,arm,head] for z in seeds]) for s in subjects]
                summaries.append(dict(dataset=ds,head=head,arm=arm,**stats(vals)))
            for u,v in CONTRASTS:
                vals=[np.mean([lookup[ds,s,z,u,head]-lookup[ds,s,z,v,head] for z in seeds]) for s in subjects]
                contrasts.append(dict(dataset=ds,head=head,contrast=u+"-"+v,**stats(vals),
                    loo_min=min(np.delete(vals,i).mean() for i in range(len(vals))),
                    loo_max=max(np.delete(vals,i).mean() for i in range(len(vals)))))
                for s,val in zip(subjects,vals):
                    subject_diffs.append(dict(dataset=ds,head=head,contrast=u+"-"+v,subject=s,difference=val))
                for z in seeds:
                    seed_diffs.append(dict(dataset=ds,head=head,contrast=u+"-"+v,seed=z,
                        difference=float(np.mean([lookup[ds,s,z,u,head]-lookup[ds,s,z,v,head] for s in subjects]))))
            for name,comparisons in (("E>F,C,A",(("E","F"),("E","C"),("E","A"))),
                                     ("D>C,A",(("D","C"),("D","A")))):
                wins=0
                for s in subjects:
                    if all(np.mean([lookup[ds,s,z,u,head]-lookup[ds,s,z,v,head] for z in seeds])>1e-9 for u,v in comparisons):
                        wins+=1
                simultaneous.append(dict(dataset=ds,head=head,comparison=name,wins=wins,n=len(subjects)))
    write_csv("summary.csv",summaries); write_csv("paired_contrasts.csv",contrasts)
    write_csv("subject_differences.csv",subject_diffs); write_csv("seed_differences.csv",seed_diffs)
    write_csv("simultaneous_wins.csv",simultaneous)
    lines=["# WCC 选择性蒸馏","",
       "校准集内部验证。A 为无蒸馏，C 为全样本蒸馏，D 为教师交叉拟合正确，E 为教师正确且学生错误，F 为与 E 等量随机选样。主终点为主辅 logits 等权融合 BA（%）。",
       "每人先平均三个种子，再等权平均被试。差值为百分点，95% 区间为被试配对 t 描述区间，未校正多重比较。固定融合系数仅作辅助分析，MI/P300/SSVEP 分别为 0.8/0/0.7。","",
       "|任务|A|C|D|E|F|","|---|---:|---:|---:|---:|---:|"]
    for ds in FIXED:
        vals=[next(r["mean"] for r in summaries if r["dataset"]==ds and r["head"]=="fusion" and r["arm"]==arm) for arm in ARMS]
        lines.append("|"+ds+"|"+"|".join(f"{v:.2f}" for v in vals)+"|")
    lines+=["","|任务|比较|差值 [95% 区间]|正/平/负|","|---|---|---:|---:|"]
    for r in contrasts:
        if r["head"]=="fusion":
            lines.append(f'|{r["dataset"]}|{r["contrast"]}|{r["mean"]:.2f} [{r["lo"]:.2f}, {r["hi"]:.2f}]|{r["positive"]}/{r["tie"]}/{r["negative"]}|')
    lines+=["","完整主头、辅助头、固定融合、种子差值、逐人差值、同时胜过人数和 P300 主头召回/AUROC 见同目录 CSV。P300 类别 0 为目标类。","",
       "筛选由内训练分层三折交叉拟合产生。教师按 WCC 聚合后的预测筛选，学生按 A 的原生主头筛选。教师软目标来自 C 的完整内训练拟合。每折掩码固定，按完整训练折的有效熵权总量缩放，保留原批次分母。审计表记录选样与类别构成、权重及交叉拟合与完整教师一致度。","",
       "三任务各首折核对独立 C 与全一掩码、A 与空掩码的逐头预测；所有划分核对教师缓存、初始化、数据顺序、更新数与目标哈希。各组及 OOF A 均使用主 CE 系数 1、整段辅助 CE 系数 1。配置中的 aux_ce_weight=0 未被原 C 实现读取。结果只涉及内部验证，未使用外测。"]
    (OUT/"report.md").write_text("\n".join(lines)+"\n")
    print("REPORT",OUT,len(jobs),flush=True)

if __name__=="__main__": main()
