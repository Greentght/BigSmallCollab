"""Render paired pretrained structure control report."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
import csv,json
from pathlib import Path
from experiments.bidir.run_mi_pretrained_structure_20261216 import ROOT
R=Path("results/mi_pretrained_structure_20261216")
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def main():
    ds=read(R/"paired_contrasts.csv"); su=read(R/"summary.csv")
    def f(x):return f"{float(x):.3f}"
    def val(r):return f"{float(r['mean']):+.3f} [{float(r['ci_low']):+.3f}, {float(r['ci_high']):+.3f}]"
    lines=["# 001 预训练编码器与信号回归对照","",
      "BNCI2014001 校准内 9 人 × 3 种子，29/14。A 为原始预训练编码器，B 为分类 CE 适配后的相同编码器端点，C 为此前分类头输入，D 为只用 P/R/J 信号 MSE 适配后的编码器。学生沿用已核验缓存。未使用外测。","",
      "## 配对差异","",
      "先在每人内平均三个种子的差，再对九人等权。括号为未校正 95% 描述性 t 区间。方向为正、平、负人数。","",
      "| 教师 | 对比 | 目标 | 指标 | 均差 [区间] | 方向 |","|---|---|---|---|---:|---|"]
    for r in ds:
        if r["metric"] not in ("Q","teacher_BA"):continue
        if r["metric"]=="teacher_BA" and r["target"]!="class":continue
        lines.append(f"| {r['model']} | {r['contrast']} | {r['target']} | {r['metric']} | {val(r)} | {r['positive']}/{r['zero']}/{r['negative']} |")
    lines+=["","## 解释与限制","",
      "A/D 使用相同编码器端点。CBraMod 为 17600 维展平，NeuroGPT 为两段 27×40 编码器输出展平 2160 维，MIRepNet 为时间均值池化 256 维。C 对 NeuroGPT 使用分类投影后的 32 维。CBraMod 和 MIRepNet 的 B/C 端点一致。","",
      "D 从原始权重开始，用 29 条训练试次的逐维标准化目标，P/R/J 三组平均 MSE 等权更新编码器和线性头。没有类别 CE。原生批次、学习率、100 轮，线性头学习率 0.001。训练后丢弃头并提取 eval 特征。直接头指标另列。","",
      "离线探针使用固定岭系数 1，特征块按训练列中心化并用行 RMS 缩放。Q 对同类试次对做差分，R² 按训练尺度和验证逐维均值计算。错配 50 次，联合分类预测 J 的训练行采用留一读出并在子折内错配。D 的编码器已见过 29 条训练 J，留一仅适用于读出。","",
      "各模型各条件的 P/R/J、分类及错配指标见 summary.csv，逐折和逐人见对应 CSV。教师参与验证的联合分类不能视作学生独立部署收益。原有物理 J 增量 −1.85pp 和筛查结论保持不变。","",
      "每折外部 JSON 保存权重路径、SHA-256、编码器张量一致性核验、输入配置、损失轨迹和耗时。外部目录 /data1/llx/BigSmallcollab/results/bidir/mi_pretrained_structure_20261216/。",""]
    lines+=["## 各条件读出与独立分类","",
      "分类 BA 为统一线性探针的验证 BA。A 和 D 的分类头均未用作该分类探针。","",
      "| 教师 | 条件 | Q(P) | Q(R) | Q(J) | 分类 BA (%) |","|---|---|---:|---:|---:|---:|"]
    def metric(table,group,key):
        return next(r for r in su if r["table"]==table and json.loads(r["group"])==group and r["metric"]==key)
    for model in ("cbramod","neurogpt","mirepnet"):
      for condition in ("A","B","C","D"):
        q=[metric("readout",dict(model=model,condition=condition,target=t),"Q")["mean"] for t in ("P","R","J")]
        ba=metric("classification",dict(model=model,condition=condition,student="ifnet"),"teacher_BA")["mean"]
        lines.append(f"| {model} | {condition} | "+" | ".join(f(x) for x in q)+f" | {f(ba)} |")
    lines+=["","## D 的直接回归头","","直接头在验证集的指标按被试和种子等权汇总。","",
      "| 教师 | 目标 | R² | Q |","|---|---|---:|---:|"]
    for model in ("cbramod","neurogpt","mirepnet"):
      for target in ("P","R","J"):
        a=metric("direct",dict(model=model,target=target),"R2")["mean"]
        b=metric("direct",dict(model=model,target=target),"Q")["mean"]
        lines.append(f"| {model} | {target} | {f(a)} | {f(b)} |")
    audit=json.loads((ROOT/"gradient_audit_s1_seed666.json").read_text())
    lines+=["","## 梯度与状态审计","","首折 A 提取前后模型全状态哈希一致。D 使用信号损失的第一步梯度和更新如下。","",
      "| 教师 | 编码器梯度 L2 | 更新 L2 |","|---|---:|---:|"]
    for a in audit:lines.append(f"| {a['model']} | {f(a['encoder_gradient_l2'])} | {f(a['encoder_update_l2'])} |")
    lines+=["","完整权重 SHA-256、逐折优化参数和直接头指标保存在外部 JSON。C 的 R²、Q、Pearson 和联合分类 BA 已逐折对照上一轮修订结果。",""]
    (R/"report.md").write_text("\n".join(lines))
    print("REPORT_COMPLETE")
if __name__=="__main__":main()

