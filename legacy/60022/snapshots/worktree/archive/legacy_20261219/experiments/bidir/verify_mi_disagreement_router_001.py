"""Independent CSV-level verification for calibration-internal routing."""
import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import t
from experiments.storage import require_report_output


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def close(a, b, label):
    if not math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-8):
        raise AssertionError(f"{label}: {a} != {b}")


def key(r):
    return tuple(r[k] for k in ("subject", "seed", "teacher", "student", "uid"))


def main():
    ap = argparse.ArgumentParser()
    for name in ("source", "reports", "details"):
        ap.add_argument("--" + name, type=Path, required=True)
    a = ap.parse_args()
    src = read(a.source / "pairs.csv")
    pred = read(a.details / "routing_predictions.csv")
    assert len(src) == len(pred) == 3402
    source = {key(r): r for r in src}
    assert len(source) == 3402 and len({key(r) for r in pred}) == 3402
    groups, uid_counts, dis_uid, groups_by_uid = Counter(), Counter(), Counter(), defaultdict(set)
    by_subject, by_group = defaultdict(list), defaultdict(list)
    for r in pred:
        s = source[key(r)]
        y, tp, sp = (int(s[k]) for k in ("true_label", "teacher_pred", "student_pred"))
        for field in ("true_label", "teacher_pred", "student_pred", "group"):
            assert r[field] == s[field]
        group = ("both_correct" if tp == y and sp == y else "teacher_only" if tp == y
                 else "student_only" if sp == y else "both_wrong")
        assert group == s["group"]
        groups[group] += 1
        u = (r["subject"], r["uid"])
        uid_counts[u] += 1
        groups_by_uid[u].add(group)
        if tp != sp:
            dis_uid[u] += 1
        logits = [float(s[k]) for k in ("t_logit_0", "t_logit_1", "s_logit_0", "s_logit_1")]
        probs = [1 / (1 + math.exp(-max(-700, min(700, logits[i+1]-logits[i])))) for i in (0, 2)]
        fp = int(sum(probs) > 1)
        assert fp == int(r["fusion_pred"])
        r["_y"], r["_tp"], r["_sp"], r["_fp"] = y, tp, sp, fp
        by_subject[r["subject"]].append(r)
        by_group[key(r)[:4]].append(r)
    assert groups == Counter(both_correct=1835, teacher_only=706, student_only=499, both_wrong=362)
    assert len(by_group) == 243 and all(len(g) == 14 for g in by_group.values())
    expected = {(r["method"], r["subject"]): r for r in read(a.reports / "subject_metrics.csv")}
    methods = ("identity", "eeg", "identity_eeg", "identity_eeg_signed", "identity_template")
    metrics = defaultdict(list)
    for subject, rows in by_subject.items():
        dis = [r for r in rows if r["_tp"] != r["_sp"]]
        weights = Counter(r["uid"] for r in dis)
        for method in methods:
            pos, neg, hit, total = [], [], 0., 0.
            for r in dis:
                prob = float(r[method + "_prob"])
                choose = prob >= .5
                target = r["_tp"] == r["_y"]
                assert int(r[method + "_pred"]) == (r["_tp"] if choose else r["_sp"])
                w = 1 / weights[r["uid"]]
                (pos if target else neg).append((prob, w))
                hit += w * (choose == target)
                total += w
            # Weighted pairwise AUC, with half credit for ties.
            auc = sum(w*v*(float(p > q) + .5 * (p == q)) for p,w in pos for q,v in neg)
            auc /= sum(w for _,w in pos) * sum(v for _,v in neg)
            bas = []
            for group in (g for k,g in by_group.items() if k[0] == subject):
                vals = []
                for field in (method + "_pred", "_tp", "_sp", "_fp"):
                    predvals = [int(r[field]) for r in group]
                    recalls = [sum(p == c and r["_y"] == c for p,r in zip(predvals,group))
                               / sum(r["_y"] == c for r in group) for c in (0,1)]
                    vals.append(50 * sum(recalls))
                bas.append(vals)
            ba, teacher, student, fusion = (statistics.mean(v) for v in zip(*bas))
            values = dict(auc=auc, disagreement_hit_pct=100*hit/total, ba_pct=ba,
                          teacher_ba_pct=teacher, student_ba_pct=student, fusion_ba_pct=fusion,
                          minus_teacher_pp=ba-teacher, minus_fusion_pp=ba-fusion)
            for m, v in values.items():
                close(v, expected[(method, subject)][m], (method,subject,m))
                metrics[method,m].append(v)
    for row in read(a.reports / "summary.csv"):
        vals = metrics[row["method"], row["metric"]]
        mean = statistics.mean(vals)
        half = t.ppf(.975, len(vals)-1) * statistics.stdev(vals) / math.sqrt(len(vals))
        for col, value in (("mean", mean), ("ci_low", mean-half), ("ci_high", mean+half)):
            close(row[col], value, (row["method"], row["metric"], col))
    by_metric_subject = {(m, k): [] for m,k in metrics}
    for m,k in metrics:
        by_metric_subject[m,k] = [
            float(expected[m,str(s)][k]) for s in sorted(map(int, by_subject))
        ]
    for row in read(a.reports / "paired_vs_identity.csv"):
        m, k = row["method"], row["metric"]
        d = [x-y for x,y in zip(by_metric_subject[m,k], by_metric_subject["identity",k])]
        mean = statistics.mean(d)
        half = t.ppf(.975, len(d)-1) * statistics.stdev(d) / math.sqrt(len(d))
        for col, value in (("mean", mean), ("ci_low", mean-half), ("ci_high", mean+half)):
            close(row[col], value, ("paired", m, k, col))
    out = dict(status="PASS", rows=len(src), four_cells=dict(groups), groups=len(by_group),
               unique_subject_uid=len(uid_counts), disagreement_unique_subject_uid=len(dis_uid),
               max_uid_repeats=max(uid_counts.values()), max_disagreement_uid_repeats=max(dis_uid.values()),
               uid_in_both_only_groups=sum({"teacher_only","student_only"} <= s for s in groups_by_uid.values()))
    (a.reports / "independent_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    write_report(a.reports, out)
    print(json.dumps(out))


def write_report(directory, audit):
    rows = {(r["method"],r["metric"]): r for r in read(directory / "summary.csv")}
    labels = {"identity":"身份与预测方向", "eeg":"仅无标签 EEG 指标",
              "identity_eeg":"身份方向 + EEG", "identity_eeg_signed":"身份方向 + EEG + 定向左右差",
              "identity_template":"身份方向 + 校准模板"}
    def display(m, k, ci=False):
        r = rows[m,k]
        return (f'{float(r["mean"]):.2f} [{float(r["ci_low"]):.2f}, {float(r["ci_high"]):.2f}]'
                if ci else f'{float(r["mean"]):.2f}')
    lines = [
        "# 校准内模型分歧识别诊断", "",
        "BNCI2014001 左右手运动想象。每次留出一名被试，用其余八人的分歧记录训练固定 L2 逻辑回归。"
        "留出人的验证标签仅用于计分。没有访问外层测试集。", "",
        "## 结果", "",
        "分歧 AUROC 和命中率仅针对双方预测不同的记录。全样本 BA 在每名被试的各师生对和种子内计算后平均。"
        "区间以九名被试为单位，均为探索性双侧 95% t 区间。", "",
        "| 输入 | 分歧 AUROC | 分歧命中率 % | 全样本 BA % | 减总选教师 pp | 减概率融合 pp |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m, label in labels.items():
        vals = [display(m,"auc",True),display(m,"disagreement_hit_pct"),display(m,"ba_pct"),
                display(m,"minus_teacher_pp",True),display(m,"minus_fusion_pp",True)]
        lines.append("| " + " | ".join([label,*vals]) + " |")
    base = "identity"
    lines += ["", f'总选教师 BA 为 {display(base,"teacher_ba_pct")}%，'
              f'总选学生为 {display(base,"student_ba_pct")}%，'
              f'等权概率融合为 {display(base,"fusion_ba_pct")}%。', "",
              "## 方法与限制", "",
              "- 身份方向仅含教师、学生及其预测方向，不含置信度。教师和学生预测一致时沿用其共同结果。",
              "- EEG 使用预先固定的无标签物理指标。定向左右差为 μ、β 的 C3−C4 差乘以教师预测方向的符号。",
              "- 模板使用该被试同种子 29 条校准训练试次估计的左右手模板。证据为距离差乘以教师预测方向的符号。"
              "该项含有监督校准信息。",
              "- 固定 C=1、L2、阈值 0.5。连续量只用八名训练被试加权标准化。分歧训练与条件指标按被试内源 UID 等权，"
              "避免重复模型对和种子使同一试次获得更高权重。",
              "- 留一折训练集相互重叠，区间仅作描述。不同特征组的比较未校正多重检验，不能作为独立外部验证或因果证据。",
              "", "## 追溯", "",
              f'原始配对共 {audit["rows"]} 行，独立源 UID 共 {audit["unique_subject_uid"]} 个，'
              f'分歧涉及 {audit["disagreement_unique_subject_uid"]} 个源 UID。'
              f'同一源 UID 在两种独对组均出现的有 {audit["uid_in_both_only_groups"]} 个。',
              "原始四格、重复 UID、路由预测、逐被试指标和区间已独立复核。"
              "详见 summary.csv、subject_metrics.csv、paired_vs_identity.csv 和 independent_audit.json。", ""]
    require_report_output(directory / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
