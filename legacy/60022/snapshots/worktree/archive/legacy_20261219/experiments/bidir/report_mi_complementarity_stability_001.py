"""生成稳定性结果中文补充说明。"""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
import csv,json
from pathlib import Path
from experiments.storage import require_report_output
D=Path("results/mi_complementarity_stability_001_v1")
def read(n):
    with (D/n).open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))
def main():
    rows=read("main_and_directional.csv");cond=read("conditional_transition_summary.csv")
    ids=read("identifiability_summary.csv");loo=read("leave_one_subject_out.csv");sub=read("subject_effects.csv")
    get=lambda arr,**kw:next(r for r in arr if all(r[k]==v for k,v in kw.items()))
    fmt=lambda v:f"{float(v):.3f}"
    lines=["# 稳定性分析补充说明","",
      "仅使用历史校准内配对表。324 条物理试次中 54 条进入两次验证，每人 6 条。每条试次先对模型比较取均值，再对被试等权。单位是每 100 个比较机会的净同向次数。",
      "","## 两项主检验",""]
    for name,label in (("fixed_H","固定师生对"),("cross_H","更换两边架构")):
        r=get(rows,control="strict",metric=name);lo=[float(x["excess"]) for x in loo if x["control"]=="strict" and x["metric"]==name]
        person=[float(x["excess"]) for x in sub if x["control"]=="strict" and x["metric"]==name]
        ident=get(ids,control="strict",metric="fixed" if name=="fixed_H" else "cross")
        lines.append(f"- **{label}**：观察 {fmt(r['observed'])}，严格对照 {fmt(r['control_mean'])}，超额 {fmt(r['excess'])}。对照分位范围 {fmt(r['control_q025'])} 至 {fmt(r['control_q975'])}，单侧 p={float(r['p_upper']):.5f}，Holm p={float(r['holm_upper']):.5f}。可变得分 {ident['variable_uids']}/54 条，覆盖 {ident['variable_subjects']} 人。删一人超额范围 {min(lo):.3f} 至 {max(lo):.3f}，逐人超额为正 {sum(x>0 for x in person)}/9 人。")
    lines+=["","固定对结果提供有限的架构组合稳定性证据。跨架构未达到预设检验标准，不能推断大小模型类别具有稳定的双向样本偏好。严格对照只允许在相同被试、种子、手别和六模型正确数内交换整行正确性。54 条中仅 23 条能改变各项得分。对照分位范围描述随机基准，并非效应置信区间。",
      "","## 大小模型分别重复获胜",""]
    for name,label in (("fixed_large_repeat","固定对大模型"),("fixed_small_repeat","固定对小模型"),("cross_large_repeat","跨架构大模型"),("cross_small_repeat","跨架构小模型")):
        r=get(rows,control="strict",metric=name)
        lines.append(f"- {label}：观察 {fmt(r['observed'])}，对照 {fmt(r['control_mean'])}，超额 {fmt(r['excess'])} 次/100 比较机会。此项为描述性拆解。")
    lines+=["","## 条件比例",""]
    for name,label in (("both_disagree","两次均分歧"),("same_given_both_disagree","两次均分歧时同向"),("same_given_first_disagree","首次分歧后同向"),("reverse_given_first_disagree","首次分歧后反向"),("tie_given_first_disagree","首次分歧后双方同对或同错")):
        r=get(cond,control="strict",metric=name)
        suffix="" if r["unit"]=="配对键数" else "%"
        lines.append(f"- {label}：{r['observed_numerator']}"+(f"/{r['observed_denominator']}" if r["observed_denominator"] else "")+f"，观察 {float(r['observed']):.2f}{suffix}，对照均值 {float(r['control_mean']):.2f}{suffix}，分位 {float(r['control_q025']):.2f} 至 {float(r['control_q975']):.2f}{suffix}。")
    lines+=["","## 敏感性和边界",""]
    for name,label in (("fixed_H","固定对"),("cross_H","跨架构")):
        r=get(rows,control="relaxed",metric=name)
        lines.append(f"- 宽松对照{label}超额 {fmt(r['excess'])}，单侧 p={float(r['p_upper']):.5f}。宽松对照仅作敏感性分析。")
    lines+=["","训练样本和训练随机性随种子同时改变。现有结果无法区分两者的贡献，也不能证明蒸馏收益。条件比例使用事后分歧分母，主检验保留全部 54 条。每次置换的条件计数见外部原始表，来源与随机数设置见两个 provenance 文件。"]
    p=require_report_output(D/"interpretation.md");p.write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("INTERPRETATION_PASS",p,flush=True)
if __name__=="__main__":main()

