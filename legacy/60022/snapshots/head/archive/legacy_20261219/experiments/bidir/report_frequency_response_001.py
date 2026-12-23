"""Summarize saved inner-validation predictions; performs no training."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import csv,json,math
from pathlib import Path
import numpy as np
from scipy.stats import t
from experiments.bidir import run_frequency_response_001 as run

OUT=run.fixed.ROOT/"results/frequency_response_ifnet_neurogpt_001_v1"

def ba(y,z):
    pred=z.argmax(axis=1)
    return float(np.mean([np.mean(pred[y==c]==c) for c in np.unique(y)]))

def correlation(a,b):
    a,b=np.asarray(a,dtype=float).ravel(),np.asarray(b,dtype=float).ravel()
    if a.std()==0 or b.std()==0: return None
    return float(np.corrcoef(a,b)[0,1])

def summarize(values):
    a=np.asarray(values,dtype=float)
    mean=float(a.mean())
    half=float(t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))) if len(a)>1 else 0.
    return dict(mean=mean,low=mean-half,high=mean+half,positive=int((a>1e-12).sum()),
                zero=int((abs(a)<=1e-12).sum()),negative=int((a < -1e-12).sum()))

def main():
    run.manifest()
    rows=[]; checks=[]; changes={}
    for subject in range(1,10):
        for seed in run.old.SEEDS:
            p=run.folder(subject,seed)
            run.check(run.glob.completed(p,("evaluation.json","predictions.npz")),f"Incomplete {p}")
            ev=run.protocol.read(p/"evaluation.json")
            run.check(ev["manifest_sha256"]==run.fixed.sha(run.MANIFEST),"Manifest mismatch")
            checks.append(ev)
            with np.load(p/"predictions.npz",allow_pickle=False) as z:
                y=z["y"]; tr=z["teacher_response"]
                run.check(np.isfinite(tr).all() and np.isfinite(z["teacher_logits"]).all(),"Nonfinite teacher")
                for arm in run.ARMS:
                    logits=z[arm+"_logits"]; sr=z[arm+"_response"]
                    run.check(np.isfinite(logits).all() and np.isfinite(sr).all(),"Nonfinite student")
                    run.check(sr.shape==tr.shape,"Response shape mismatch")
                    row=dict(subject=subject,seed=seed,arm=arm,ba=ba(y,logits),
                             teacher_ba=ba(y,z["teacher_logits"]),response_r=correlation(sr,tr),
                             response_r_within_band=correlation(sr-sr.mean(axis=0),tr-tr.mean(axis=0)),
                             response_nmse=float(np.mean((sr-tr)**2)),
                             seconds=ev["arms"][arm]["train_seconds"])
                    rows.append(row)
                for a in run.ARMS:
                    for b in run.ARMS:
                        if a==b: continue
                        ac=z[a+"_logits"].argmax(axis=1)==y
                        bc=z[b+"_logits"].argmax(axis=1)==y
                        c=changes.setdefault((a,b),[0,0])
                        c[0]+=int((ac & ~bc).sum());c[1]+=int((~ac & bc).sum())
    index={(r["subject"],r["seed"],r["arm"]):r for r in rows}
    def subject_values(arm,metric):
        vals=[]
        for subj in range(1,10):
            v=[index[subj,seed,arm][metric] for seed in run.old.SEEDS]
            run.check(all(x is not None for x in v),f"Undefined {metric}")
            vals.append(float(np.mean(v)))
        return np.array(vals)
    metrics=("ba","response_r","response_r_within_band","response_nmse")
    means={arm:{m:float(subject_values(arm,m).mean()) for m in metrics} for arm in run.ARMS}
    pairs=[(a,"native_ce") for a in run.ARMS if a!="native_ce"]+[
        ("matched",a) for a in run.ARMS if a not in ("matched","native_ce")]
    contrasts={}
    for a,b in pairs:
        contrasts[a+" - "+b]={m:summarize(subject_values(a,m)-subject_values(b,m)) for m in metrics}
        contrasts[a+" - "+b]["corrected_harmed"]=changes[a,b]
    def ci(s,scale=1):
        return f'{s["mean"]*scale:+.3f} [{s["low"]*scale:+.3f}, {s["high"]*scale:+.3f}]'
    lines=["# IFNet → NeuroGPT 频带响应蒸馏","",
      "仅 BNCI2014001 校准内 29/14，9 名被试，3 个种子。每位被试先平均种子，再计算配对 95% t 区间。BA 为百分比。响应在未训练幅度 0.2 上评估。","",
      "| 方法 | BA (%) | 响应相关 | 去频带均值相关 | 响应归一化 MSE |",
      "|---|---:|---:|---:|---:|"]
    for a in run.ARMS:
        m=means[a];lines.append(f'| {a} | {100*m["ba"]:.3f} | {m["response_r"]:.4f} | {m["response_r_within_band"]:.4f} | {m["response_nmse"]:.4f} |')
    lines+=["","## 配对比较","",
      "| 比较 | BA 差（百分点，95% CI） | 正/平/负 | 改对/改错 | 响应相关差（95% CI） | MSE 差（95% CI） |",
      "|---|---:|---:|---:|---:|---:|"]
    for name,c in contrasts.items():
        v=c["ba"];ch=c["corrected_harmed"]
        lines.append(f'| {name} | {ci(v,100)} | {v["positive"]}/{v["zero"]}/{v["negative"]} | {ch[0]}/{ch[1]} | {ci(c["response_r"])} | {ci(c["response_nmse"])} |')
    lines+=["","改对/改错按全部被试和种子的验证预测计数，重复种子不作为独立样本。MSE 越低越好。","",
            "## 分种子 BA（%）","","| 种子 | "+" | ".join(run.ARMS)+" |","|---|"+"---:|"*len(run.ARMS)]
    for seed in run.old.SEEDS:
        lines.append("| "+str(seed)+" | "+" | ".join(f'{100*np.mean([index[s,seed,a]["ba"] for s in range(1,10)]):.3f}' for a in run.ARMS)+" |")
    teacher_ba=float(np.mean([r["teacher_ba"] for r in rows]))
    grad=[e["arms"][a]["aux_gradient_norm"] for e in checks for a in ("aug_ce","matched","within_class","swapped_band")]
    eff={k:[v for e in checks for v in e["effective_perturbation"][k]] for k in checks[0]["effective_perturbation"]}
    lines+=["","## 核验","",f"- 完成 {len(checks)}/27 组，IFNet 原生教师 BA {teacher_ba*100:.3f}%。",
      f'- IFNet / NeuroGPT 原生基线最大 logit 误差分别为 {max(e["teacher_ce_max_error"] for e in checks):.3g} / {max(e["student_ce_max_error"] for e in checks):.3g}。',
      f"- 辅助梯度范数范围 {min(grad):.4g}–{max(grad):.4g}，所有预测和响应均有限。"]
    for k,v in eff.items(): lines.append(f"- {k} 原生预处理后对称扰动相对范数 {min(v):.4g}–{max(v):.4g}。")
    lines+=["","响应相关为同一验证试次与频带的相关，去频带均值相关进一步去除各频带平均差异。归一化只使用未扰动训练数据。全部组的 UID、初始化和随机流均由运行脚本核验。结果只代表校准内验证。",""]
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"report.md").write_text("\n".join(lines),encoding="utf-8")
    with (OUT/"fold_metrics.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (OUT/"paired_metrics.json").write_text(json.dumps(dict(means=means,contrasts=contrasts),indent=2,allow_nan=False),encoding="utf-8")
    print("Reports:",OUT,flush=True)
if __name__=="__main__": main()
