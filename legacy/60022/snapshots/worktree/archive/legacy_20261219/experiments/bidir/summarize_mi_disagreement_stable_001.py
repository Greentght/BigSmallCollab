"""Summarize stable-direction physical UIDs with subject and hand stratification."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from experiments.storage import require_external_output,require_report_output,REPORTS_ROOT
NAME="mi_disagreement_eeg_001_3seed_v1"
ROOT=require_external_output(Path("/data1/llx/BigSmallcollab/results/bidir")/NAME)
DEST=ROOT/"stable"
OUT=require_report_output(REPORTS_ROOT/NAME/"stable"/"report.md").parent
METRICS=["mu_log_power_mean_c3_c4","beta_log_power_mean_c3_c4",
 "mu_c3_minus_c4","beta_c3_minus_c4","mu_ipsi_minus_contra","beta_ipsi_minus_contra",
 "reference_margin","reference_correct","mu_window_sign_consistency","beta_window_sign_consistency",
 "mu_window_sd_difference","beta_window_sd_difference","mu_sensorimotor_minus_posterior",
 "beta_sensorimotor_minus_posterior","global_peak_to_peak_uv","global_max_abs_uv",
 "global_extreme_fraction_6mad","relative_power_1_4","relative_power_40_75",
 "spectral_entropy_1_75","cov_top_eigen_fraction","cov_effective_rank"]
GROUPS=["teacher_only","student_only","both_directions","no_disagreement"]
NAMES=dict(zip(GROUPS,["仅出现教师独对","仅出现学生独对","出现双向","无分歧"]))
CN=dict(zip(METRICS,["μ C3/C4 平均对数功率","β C3/C4 平均对数功率",
 "μ C3−C4","β C3−C4","μ 同侧减对侧","β 同侧减对侧","模板真实类优势","模板正确率",
 "μ 窗符号一致率","β 窗符号一致率","μ 窗差值标准差","β 窗差值标准差",
 "μ 运动区减后部","β 运动区减后部","全局峰峰值 μV","全局最大绝对值 μV",
 "极端值比例","低频相对功率","高频相对功率","频谱熵","协方差首特征值占比","协方差有效秩"]))
def check(v,msg):
    if not v: raise ValueError(msg)
def interval(a):
    a=np.asarray(a,dtype=float);a=a[np.isfinite(a)]
    if not len(a): return (0,np.nan,np.nan,np.nan)
    m=float(a.mean())
    d=float(t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))) if len(a)>1 else np.nan
    return len(a),m,m-d,m+d
def main():
    import hashlib
    DEST.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    audit=json.loads((ROOT/"audit.json").read_text())
    check(audit["status"]=="PASS" and audit["no_outer_test"],"Audit")
    for n in ("trials.csv","uid_counts.csv","fold_reference.csv","pairs.csv"):
        check(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==audit["file_sha256"][n],"Hash "+n)
    u=pd.read_csv(ROOT/"uid_counts.csv");tr=pd.read_csv(ROOT/"trials.csv")
    ref=pd.read_csv(ROOT/"fold_reference.csv");pairs=pd.read_csv(ROOT/"pairs.csv")
    check(u.uid.is_unique and tr.uid.is_unique and len(u)==324,"UID count")
    check(u.direction_category.value_counts().to_dict()==
      {"both_directions":112,"teacher_only":87,"no_disagreement":71,"student_only":54},"Groups")
    rm=ref.groupby("uid")[["reference_margin","reference_correct","mu_ipsi_minus_contra","beta_ipsi_minus_contra"]].mean()
    d=u[["uid","subject","true_label","direction_category","within_seed_reversal"]].merge(tr.drop(columns=["subject"]),on="uid",validate="one_to_one").merge(rm,on="uid",validate="one_to_one")
    check(len(d)==324 and not d[METRICS].isna().any().any(),"Missing values")
    strata=d.groupby(["subject","true_label","direction_category"],as_index=False)[METRICS].mean()
    sizes=d.groupby(["subject","true_label","direction_category"]).size().rename("n_uid").reset_index()
    strata=strata.merge(sizes,on=["subject","true_label","direction_category"],validate="one_to_one")
    strata.to_csv(DEST/"subject_hand_group.csv",index=False)
    sizes.to_csv(DEST/"subject_hand_counts.csv",index=False)
    group_summary=[]
    for g in GROUPS:
      q=d[d.direction_category==g]
      for m in METRICS:
        by=strata[strata.direction_category==g].groupby("subject")[m].mean()
        n,mean,lo,hi=interval(by)
        group_summary.append(dict(group=g,metric=m,n_uid=len(q),n_subject=n,
          n_subject_hand=int(((strata.direction_category==g)).sum()),uid_mean=float(q[m].mean()),
          subject_hand_macro_mean=mean,ci_low=lo,ci_high=hi))
    pd.DataFrame(group_summary).to_csv(DEST/"group_summary.csv",index=False)
    contrasts=[]
    a=strata[strata.direction_category=="teacher_only"].set_index(["subject","true_label"])
    b=strata[strata.direction_category=="student_only"].set_index(["subject","true_label"])
    common=a.index.intersection(b.index)
    for m in METRICS:
      delta=(a.loc[common,m]-b.loc[common,m]).rename("delta").reset_index()
      for hand in ("both",0,1):
        z=delta if hand=="both" else delta[delta.true_label==hand]
        by=z.groupby("subject").delta.mean()
        n,mean,lo,hi=interval(by)
        contrasts.append(dict(metric=m,hand=hand,n_subject=n,n_subject_hand=len(z),
          teacher_minus_student=mean,ci_low=lo,ci_high=hi))
    c=pd.DataFrame(contrasts);c.to_csv(DEST/"paired_contrasts.csv",index=False)
    candidates=d[(d.direction_category=="both_directions") & (d.within_seed_reversal==1)]
    chosen=["mu_log_power_mean_c3_c4","beta_log_power_mean_c3_c4","reference_margin",
            "mu_window_sign_consistency","global_peak_to_peak_uv"]
    med=d[chosen].median();mad=(d[chosen]-med).abs().median().replace(0,1)
    distance=((candidates[chosen]-med)/mad).pow(2).mean(axis=1)
    uid=distance.sort_values(kind="stable").index[0];r=d.loc[uid]
    p=pairs[pairs.uid==r.uid]
    rev=[int(seed) for seed,q in p.groupby("seed") if {"teacher_only","student_only"}.issubset(set(q.group))]
    check(bool(rev),"No within-seed reversal")
    seed=min(rev);q=p[p.seed==seed].sort_values(["teacher","student"])
    check(len(q)==9,"Example pairs")
    trace=dict(uid=r.uid,subject=int(r.subject),seed=seed,true_label=int(r.true_label),
               selection="within-seed reversal nearest pooled UID median on five robust-scaled metrics")
    (DEST/"example_trace.json").write_text(json.dumps(trace,indent=2,ensure_ascii=False)+"\n")
    counts=pd.crosstab(d.direction_category,d.true_label).reindex(GROUPS,fill_value=0)
    lines=["# 物理试次分歧方向的分层补充分析","",
      "每个物理 UID 仅计一次。仅出现教师独对或仅出现学生独对表示在本次已观察到的组合中未出现相反独对，不能视为试次固定属性。","",
      "| 分组 | 左手 | 右手 | 合计 |","|---|---:|---:|---:|"]
    for g in GROUPS: lines.append(f"| {NAMES[g]} | {int(counts.loc[g,0])} | {int(counts.loc[g,1])} | {int(counts.loc[g].sum())} |")
    lines+=["","## 指标比较","",
      "模板由对应折 29 条训练试次拟合。每个 UID 的模板与真手别定向指标先在其验证种子间取均值。其他物理指标直接来自同一宽频波形。表中组均值先在被试内平均可用手别，再对被试等权。差值先在同一被试和手别内计算，再在被试内平均并跨被试等权。95% 区间使用被试均值的 t 区间。分组是事后形成，结果仅作描述。","",
      "| 指标 | 仅教师独对 | 仅学生独对 | 双向 | 无分歧 | 教师−学生 [95% CI] | 有效人/人×手 |",
      "|---|---:|---:|---:|---:|---:|---:|"]
    gs=pd.DataFrame(group_summary)
    for m in METRICS:
      g=gs[gs.metric==m].set_index("group")
      z=c[(c.metric==m)&(c.hand=="both")].iloc[0]
      vals=" | ".join(f"{g.loc[k,'subject_hand_macro_mean']:.3f}" for k in GROUPS)
      lines.append(f"| {CN[m]} | {vals} | {z.teacher_minus_student:.3f} [{z.ci_low:.3f}, {z.ci_high:.3f}] | {int(z.n_subject)}/{int(z.n_subject_hand)} |")
    lines+=["","各手别独立对比和区间见 paired_contrasts.csv。各组原始 UID 均值及有效人数见 group_summary.csv。被试与手别数量和分层均值见 subject_hand_counts.csv 与 subject_hand_group.csv。","",
      "## 同一随机种子的方向反转实例","",
      f"匿名实例 A，真实手别为{'左手' if r.true_label==0 else '右手'}，种子 {seed}。在同种子有双向分歧的 UID 中，按五项指标到总体中位数的稳健标准化距离选取。","",
      "| 教师 | 学生 | 教师预测 | 学生预测 | 结果 |","|---|---|---|---|---|"]
    gn={"teacher_only":"仅教师正确","student_only":"仅学生正确","both_correct":"均正确","both_wrong":"均错误"}
    for _,v in q.iterrows():
      hand=lambda x:"左手" if x==0 else "右手"
      lines.append(f"| {v.teacher} | {v.student} | {hand(v.teacher_pred)} | {hand(v.student_pred)} | {gn[v.group]} |")
    lines+=["","实例仅说明相同波形在不同模型配对下可出现相反方向。外部 example_trace.json 保存可复核 UID。","",
      "功率为自然对数，积分 PSD 单位为 μV²。窗统计基于四个连续 1 秒窗。真手别定向与模板真实类优势仅用于事后解释。全局幅值与频谱指标基于原始宽频的 4 秒裁剪。"]
    text="\n".join(lines)+"\n"
    (DEST/"report.md").write_text(text);(OUT/"report.md").write_text(text)
    for n in ("subject_hand_counts.csv","subject_hand_group.csv","group_summary.csv","paired_contrasts.csv"):
        shutil.copyfile(DEST/n,OUT/n)
    print("COMPLETE",len(d),len(common),"example seed",seed,flush=True)
if __name__=="__main__":main()
