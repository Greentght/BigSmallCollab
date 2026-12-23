#!/usr/bin/env python3
"""Render a separate summary from completed, verified audit v2 CSVs."""
import csv,json
from pathlib import Path
from experiments.storage import require_report_output
def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def main():
    d=Path("results/wcc_csp_im_v1/audit_v2")
    st=json.loads((d/"im_audit_status.json").read_text())
    assert st["complete"] and st["observed_total"]==6345 and st["issues"]==0
    arm=read(d/"im_audit_arm_rollup.csv")
    roll={r["contrast"]:r for r in read(d/"im_audit_contrast_rollup.csv")}
    boot={(r["scope"],r["contrast"],r["metric"]):r for r in read(d/"im_audit_bootstrap.csv")}
    counts={r["contrast"]:r for r in read(d/"im_audit_45cell_outcomes.csv")}
    seeds=read(d/"im_audit_seed_rollup.csv")
    lines=["# I–M 外测审计摘要","","全部 6,345 条外测预测通过逐折重算和身份核验。","","|组|Accuracy (%)|BA (%)|","|---|---:|---:|"]
    for r in sorted(arm,key=lambda x:x["arm"]):lines.append(f'|{r["arm"]}|{float(r["acc_pct"]):.3f}|{float(r["ba_pct"]):.3f}|')
    lines+=["","|比较|Accuracy 差 (百分点)|95% 配对区间|BA 差|45组合 胜/平/负|","|---|---:|---:|---:|---:|"]
    for c in ("M-B","M-D","M-A","M-I","M-J","M-K","M-L","J-I","K-J","L-K","I-A","M-D_native","M-Bprime"):
        r=roll[c];b=boot[("five_tasks",c,"acc_pct")];q=counts[c]
        lines.append(f'|{c}|{float(r["acc_pct"]):+.3f}|[{float(b["ci_low"]):+.3f}, {float(b["ci_high"]):+.3f}]|{float(r["ba_pct"]):+.3f}|{q["acc_pct_wins"]}/{q["acc_pct_ties"]}/{q["acc_pct_losses"]}|')
    lines+=["","M−B 与 M−D 的分种子 Accuracy 差","","|比较|666|667|668|","|---|---:|---:|---:|"]
    for c in ("M-B","M-D"):
        z={int(r["seed"]):float(r["acc_pct"]) for r in seeds if r["contrast"]==c}
        lines.append("|"+c+"|"+"|".join(f"{z[i]:+.3f}" for i in (666,667,668))+"|")
    lines+=["","B 为 WCC-Final，D 为 CSP 双头。五任务等权，配对区间以被试重采样 20,000 次，001 两任务同步抽样。外测集已有开发曝光，区间未作多重比较校正。","",
            "教师窗口目标匹配结果见 ../host.csv 与 ../teacher_match_D_detail.csv。"]
    out=require_report_output(d/"im_audit_summary.md")
    with out.open("x",encoding="utf-8") as f:f.write("\n".join(lines)+"\n")
    print(out)
if __name__=="__main__":main()

