"""Render the frozen structure-screening and post-hoc reports."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
import csv
from pathlib import Path
R=Path("results/mi_structure_probes_20261216")
def read(n):
    with (R/n).open() as f:return list(csv.DictReader(f))
def main():
    rd=read("readout_summary.csv"); ps=read("pair_summary.csv"); sc=read("screening.csv"); ph=read("physical_summary.csv")
    post=read("posthoc_summary.csv")
    original={(r["subject"],r["seed"],r["teacher"],r["student"]):r for r in read("pair_classification_folds.csv")}
    postfold=read("posthoc_folds.csv")
    assert len(postfold)==len(original)==243
    for r in postfold:
        o=original[tuple(r[k] for k in ("subject","seed","teacher","student"))]
        assert abs(float(r["true_J"])-float(o["H_predJT"]))<1e-9
        assert abs(float(r["H"])-float(o["H"]))<1e-9
    print("POSTHOC_TRUE_PARITY_PASS")
    def find(rows,**kw):return next(r for r in rows if all(r[k]==v for k,v in kw.items()))
    def f(x):return f"{float(x):.3f}"
    def ci(r):return f"{f(r['mean'])} [{f(r['ci_low'])}, {f(r['ci_high'])}]"
    lines=["# 001 运动想象空间频谱结构筛查","",
      "校准集内部开发分析。9 人 × 3 种子，29 条训练、14 条验证。未使用外测，未新增网络训练。","",
      "## 结论","",
      "P+R+J 的平均平衡准确率低于 P+R，固定的物理增量门槛未通过。九组均未通过全部筛查，不启动结构蒸馏。MIRepNet 对学生分类探针有较大增量，需结合事后错配诊断解释。","",
      "## 物理分类","",
      "| 输入 | BA (%) | 95% 区间 |","|---|---:|---|"]
    for r in ph:lines.append(f"| {r['metric']} | {f(r['mean'])} | [{f(r['ci_low'])}, {f(r['ci_high'])}] |")
    lines+=["","J 增量的被试方向为 1 人提高、3 人持平、5 人下降。","",
     "## 六模型读出","",
     "| 模型 | 目标 | 维度 | R² | Q | Pearson r | Q−错配 |","|---|---|---:|---:|---:|---:|---:|"]
    for m in ("cbramod","neurogpt","mirepnet","ifnet","eegnet","adfcnn"):
      for target in ("P","R","J"):
        d={k:find(rd,model=m,target=target,metric=k)["mean"] for k in ("R2","Q","pearson","Q_minus_shuffle")}
        dim=find(rd,model=m,target=target,metric="Q")["feature_dim"]
        lines.append(f"| {m} | {target} | {dim} | {f(d['R2'])} | {f(d['Q'])} | {f(d['pearson'])} | {f(d['Q_minus_shuffle'])} |")
    lines+=["","R² 按训练目标尺度标准化后聚合 SSE/SST，SST 使用验证集逐维均值。Q 使用同类试次对差分，按训练尺度计算。逐维 Pearson 后平均，常量维单列于折表。类内错配 50 次。","",
      "## 九组分类增量","",
      "| 教师 | 学生 | H | H+J | H+预测J_S | H+预测J_T | 教师增量 pp | Q_T−Q_S 正向人数 | 通过读出门槛 |","|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for d in sc:
        t,s=d["teacher"],d["student"]
        vals=[find(ps,teacher=t,student=s,metric=k)["mean"] for k in ("H","H_J","H_predJS","H_predJT")]
        lines.append(f"| {t} | {s} | "+" | ".join(f(x) for x in vals)+f" | {f(d['teacher_BA_increment'])} | {d['Q_votes']}/9 | {d['readout_gate']} |")
    lines+=["","所有组合的物理门槛均失败。读出门槛同时要求教师 Q 为正、真实配对优于错配、至少 6/9 人及总体均差为正。分类门槛要求教师预测 J 提高 BA。筛查规则保持冻结。","",
      "## 事后诊断","",
      "| 教师 | 学生 | 真配对−错配 pp（95% 区间） | 错配−H pp | 教师类别分数−H pp |","|---|---|---:|---:|---:|"]
    for d in sc:
        t,s=d["teacher"],d["student"]
        get=lambda k:find(post,teacher=t,student=s,metric=k)
        lines.append(f"| {t} | {s} | {ci(get('true_minus_shuffle'))} | {f(get('shuffle_minus_H')['mean'])} | {f(get('class_minus_H')['mean'])} |")
    lines+=["","事后诊断中，每个训练行的留一读出先排除该行，再在剩余同类行内错配目标。验证读出只在 29 条训练行内错配。每折 50 次，先平均 BA。类别分数参照使用教师隐藏特征到类别标签的留一岭读出。该诊断不参与筛查。","",
      "## 方法与限制","",
      "物理参照来自宽频源 C3、Cz、C4，事件后 2–6 秒前 1000 点。去均值、Hann 窗、FFT，按频带累加后归一化互谱。P 为对数功率，R 为宽频相关，J 为窄带互谱实虚部。","",
      "所有线性核按训练列中心化并按行 RMS 范数缩放，岭系数 1。联合分类等权平均核，类别编码 −1/+1，训练标签中心化并加截距，阈值 0。预测 J 的训练行使用留一读出。教师已经接触内训练标签，故此处不能证明学生独立部署获益。","",
      "先在被试内平均三个种子的配对差，再对九人等权汇总。区间为未校正配对 t 区间，属于开发集描述。类别样本数不等时，Q 的中心化自检使用类别样本数加权。","",
      "验证通过 162 份特征的 UID 和标签顺序、源波形哈希、Q 成对差分与加权类内中心化等价性，以及旧学生分类探针 243 项逐条复核（最大误差 0）。MIRepNet 被试 2 种子 666 的原隐藏特征保留，修订重放的干净 logits 已通过原记录容差核验。","",
      "源与逐折数据见 audit.json、readout_folds.csv、physical_classification_folds.csv、pair_classification_folds.csv。逐人数据见 readout_subjects.csv、pair_subjects.csv、posthoc_subjects.csv。详细错配清单和重复读出分数保存在外部实验目录 /data1/llx/BigSmallcollab/results/bidir/mi_structure_probes_20261216/。",""]
    (R/"report.md").write_text("\n".join(lines))
    print("REPORT_COMPLETE")
if __name__=="__main__":main()

