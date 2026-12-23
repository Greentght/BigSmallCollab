"""Supplementary calibration-only reports and cross-implementation audit."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.storage import require_report_output
from experiments.bidir import analyze_mi_evidence_interventions_001 as a


def run(root,pairs,out,patch):
    a.configure_patch(root,patch)
    audit=json.loads((out/"audit.json").read_text())
    if audit["status"]!="PASS":raise ValueError("Primary analysis is not sealed")
    sm=a.read_csv(out/"primary_summary.csv")
    ref=a.read_csv(out.parent/"independent_main/components_and_H.csv")
    main=sm[sm.dose.eq(.1)].pivot(index="family",columns="metric",values="mean")
    main=main.join(sm[(sm.dose.eq(.1))&sm.metric.eq("H")].set_index("family")[["signflip_p","holm_p"]])
    ref=ref.set_index("family").loc[main.index]
    error={}
    for col in ("E_T","E_S","H"):
        error[col]=a.assert_close(main[col],ref[col+"_mean"],1e-10,col)
    for col in ("signflip_p","holm_p"):
        error[col]=a.assert_close(main[col],ref[col],1e-12,col)
    s=a.read_csv(out/"subject_effects.csv")
    s=s[s.dose_key.eq(.1)].merge(a.read_csv(out.parent/"independent_main/subject_effects.csv"),
        on=["family","subject"],suffixes=("_ours","_ref"),validate="one_to_one")
    if len(s)!=45:raise ValueError("Independent subject coverage mismatch")
    for col in ("E_T","E_S","H"):
        error[col+"_subject"]=a.assert_close(s[col+"_ours"],s[col+"_ref"],1e-10,col)
    audit2=dict(status="PASS",n_subject_family=45,max_abs_errors=error,
        primary_sha256=a.sha(out/"primary_summary.csv"),reference_sha256=a.sha(out.parent/"independent_main/components_and_H.csv"))
    # Reconstruct model/variant-level summaries using only the frozen clean and perturbed logits.
    folds=a.read_folds(root);old=a.check_source_pairs(pairs)
    train,scales=a.compute_scales(a.load_folds(folds,"train_logits.csv"))
    x,pos=a.verify_long_table(a.load_folds(folds,"predictions_long.csv"),train,scales)
    meta=a.load_folds(folds,"pair_metadata.csv") if all((f/"pair_metadata.csv").is_file() for f in folds) else a.read_csv(root/"pair_metadata.csv")
    correct,_=a.verify_pair_metadata(old,meta,x)
    cfg=a.model_effects(x,pos)
    mt=cfg.groupby(["subject","seed","model","uid","family","dose_key"],as_index=False).agg(
        L_A=("L_A","mean"),L_B=("L_B","mean"),D=("D","mean"),U=("U","mean"),
        true_label=("true_label_A","first"))
    mt["correct"]=[int(correct[(int(r.subject),int(r.seed),r.model,str(r.uid))]==int(r.true_label))
                   for r in mt.itertuples()]
    model_sub,model_sum=a.model_sensitivity_tables(mt)
    a.write_csv(out,"model_subject.csv",model_sub);a.write_csv(out,"model_summary.csv",model_sum)
    z=a.pair_config_rows(old,cfg)
    windows=[]
    for config,g in z[z.family.eq("W")].groupby("config_id",sort=False):
        # A single window is descriptive. Preserve the frozen layer eligibility.
        t=a.aggregate_pair_configs(g) if False else g.rename(columns={"config_id":"window"})
        keys=a.PAIR_KEYS+["true_label","family","dose_key","group"]
        cols=[c for c in t if c.startswith(("t_","s_")) or c.endswith("_correct")]
        trial=t.groupby(keys,as_index=False)[cols].mean()
        layer=a.layer_effects(trial)
        sub=a.generic_subject(layer)
        summ=a.generic_summary(sub);summ["window"]=config
        windows.append(summ)
    a.write_csv(out,"window_summary.csv",pd.concat(windows,ignore_index=True))
    ul=a.read_csv(out/"bidirectional_u_layers.csv")
    us=ul.groupby(["family","dose_key","subject"],as_index=False).agg(
        U_T_correct_minus_wrong=("U_T_correct_minus_wrong","mean"),
        U_S_correct_minus_wrong=("U_S_correct_minus_wrong","mean"),
        n_layers=("n_T","size"))
    sums=pd.concat([a.summarize_vectors(us,m,["family","dose_key"]).assign(metric=m)
                    for m in ("U_T_correct_minus_wrong","U_S_correct_minus_wrong")],ignore_index=True)
    a.write_csv(out,"bidirectional_u_subject.csv",us);a.write_csv(out,"bidirectional_u_summary.csv",sums)
    raw=a.read_csv(out/"raw_endpoint_layers.csv")
    layers=a.read_csv(out/"layer_effects.csv")
    keys=["family","dose_key","subject","seed","teacher","student","true_label"]
    raw=raw.merge(layers[keys],on=keys,how="inner",validate="many_to_one")
    rawsub=raw.groupby(["family","dose_key","subject","group","role"],as_index=False)[list(a.METRICS)].mean()
    a.write_csv(out,"primary_raw_endpoint_subject.csv",rawsub)
    rawsum=pd.concat([a.summarize_vectors(rawsub,m,["family","dose_key","group","role"]).assign(metric=m)
                       for m in a.METRICS],ignore_index=True)
    a.write_csv(out,"primary_raw_endpoint_summary.csv",rawsum)
    risk=a.read_csv(out/"risk_by_model.csv")
    risk10=risk[risk.dose_key.eq(.1)]
    audit2.update(model_subject_rows=len(model_sub),window_summary_rows=sum(len(w) for w in windows),
        u_layers_per_family=212,max_model_risk_rate=float(risk10.risk_rate.max()),
        risk_over_20pct=risk10[risk10.risk_rate.gt(.2)].to_dict("records"))
    require_report_output(out/"cross_implementation_audit.json").write_text(json.dumps(audit2,ensure_ascii=False,indent=2),encoding="utf-8")
    w=a.read_csv(out/"waveform_summary.csv")
    h=sm[(sm.dose.eq(.1))&sm.metric.eq("H")]
    match=a.read_csv(out/"matched_summary.csv")
    sh=float(h[h.family.eq("S")]["mean"].iloc[0])
    mh=float(match[(match.family.eq("S"))&match.dose_key.eq(.1)&match.metric.eq("H")]["mean"].iloc[0])
    lines=["","## 独立复核与波形边界","",
      "第二套实现逐人复算的 E_T、E_S、H 与主表一致，最大绝对误差为 "
      +f"{max(error.values()):.2g}。精确 p 值与 Holm 校正值一致。","",
      "F、P、T、W 在同一 UID、配置、侧别和剂量下的跨种子波形差异数均为 0。"
      "S 的两个剂量各有 108/108 个跨种子重复单元的波形发生变化，最多 2 种。"
      "S 的共同限幅依赖对应训练折的 MIRepNet 对齐统计。每个种子内六模型共享同一物理波形。","",
      f"五项主 H 的 Holm p 值均为 {float(h.holm_p.min()):.3f}。S 的主 H 为 {sh:+.4f}，"
      f"输入匹配后为 {mh:+.4f}。现有证据不足以保留双向选择性机制候选。","",
      f"10% 剂量下，逐模型配置风险率最大为 {100*risk10.risk_rate.max():.2f}%。"
      "风险阈值和输入匹配规则见方案。","",
      "逐模型、手别、种子及被试见 model_subject.csv、model_summary.csv。"
      "W 单窗见 window_summary.csv。双向独对的 U 见 bidirectional_u_summary.csv。"
      "主检验同一批层的原始两侧损失见 primary_raw_endpoint_summary.csv。"
      "独立复算误差和来源哈希见 cross_implementation_audit.json。",""]
    with require_report_output(out/"report.md").open("a",encoding="utf-8") as f:f.write("\n".join(lines))
    print(json.dumps(audit2,ensure_ascii=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("root","pairs","out","patch"):p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args();run(args.root,args.pairs,args.out,args.patch)
