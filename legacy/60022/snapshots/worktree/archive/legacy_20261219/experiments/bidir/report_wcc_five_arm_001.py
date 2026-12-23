#!/usr/bin/env python3
"""Aggregate inner-validation WCC results by subject and model pair."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import statistics

ROOT = Path("/data1/llx/BigSmallcollab/results/bidir/wcc_five_arm_001_9pair_3seed_v1")
OUT = Path("/home/lixinli/BigSmallCollab/results/wcc_five_arm_001_9pair_3seed_v1")
TEACHERS = ("cbramod", "mirepnet", "neurogpt")
STUDENTS = ("ifnet", "eegnet", "adfcnn")
SUBJECTS = tuple(range(1, 10))
SEEDS = (666, 667, 668)
ARMS = ("A_native", "B_global", "C_shuffled", "D_temporal", "E_self")
METRICS = ("balanced_accuracy_percent", "accuracy_percent")
T95_DF8 = 2.3060041350333704
NAMES = {"cbramod": "CBraMod", "mirepnet": "MIRepNet", "neurogpt": "NeuroGPT",
         "ifnet": "IFNet", "eegnet": "EEGNet", "adfcnn": "ADFCNN"}
SHORT = dict(zip(ARMS, "ABCDE"))


def read(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def stats(values, delta=False):
    values = list(values)
    require(len(values) == 9, "Expected nine subject values")
    mean = statistics.mean(values)
    half = T95_DF8 * statistics.stdev(values) / math.sqrt(len(values))
    out = {"mean": mean, "ci_low": mean - half, "ci_high": mean + half, "n_subjects": len(values)}
    if delta:
        out.update(positive=sum(v > 1e-9 for v in values), tie=sum(abs(v) <= 1e-9 for v in values),
                   negative=sum(v < -1e-9 for v in values))
    return out


def main():
    payload, audit, manifest = (read(ROOT / f) for f in ("summary_input.json", "summary_audit.json", "manifest.json"))
    runs = payload["runs"]
    require(payload["meta"]["scope"] == "inner_validation" and len(runs) == 2511, "Unexpected summary scope")
    idx = {}
    for r in runs:
        key = (r["teacher"], r["student"], r["subject"], r["seed"], r["arm"], r["head"])
        require(key not in idx, f"Duplicate row: {key}")
        require(r["scope"] == "inner_validation" and r["train_n"] == 29 and r["val_n"] == 14, "Unexpected scope")
        idx[key] = r

    def row(t, s, u, z, arm, head):
        t = "shared" if arm in ("A_native", "E_self") else t
        if arm == "A_native":
            head = "main"
        return idx[(t, s, u, z, arm, head)]

    def subject_values(t, s, arm, head, metric):
        return {u: statistics.mean(row(t, s, u, z, arm, head)[metric] for z in SEEDS) for u in SUBJECTS}

    pairs = [(t, s) for t in TEACHERS for s in STUDENTS]
    modes = {"main": ARMS, "fused": ARMS, "aux": ARMS[1:]}
    means, differences, values = [], [], {}
    for mode, arms in modes.items():
        for metric in METRICS:
            for arm in arms:
                for t, s in pairs:
                    v = subject_values(t, s, arm, mode, metric)
                    values[(mode, metric, arm, t, s)] = v
                    means.append(dict(kind="pair_mean", teacher=t, student=s, metric=metric, head=mode, arm=arm, **stats(v.values())))
                pooled = [statistics.mean(values[(mode, metric, arm, t, s)][u] for t, s in pairs) for u in SUBJECTS]
                means.append(dict(kind="overall_mean", teacher="all", student="all", metric=metric, head=mode, arm=arm, **stats(pooled)))
            others = ("A_native", "B_global", "C_shuffled", "E_self") if mode != "aux" else ("B_global", "C_shuffled", "E_self")
            for other in others:
                for t, s in pairs:
                    d, b = values[(mode, metric, "D_temporal", t, s)], values[(mode, metric, other, t, s)]
                    differences.append(dict(kind="pair_delta", teacher=t, student=s, metric=metric, head=mode,
                                            contrast=f"D-{SHORT[other]}", **stats((d[u] - b[u] for u in SUBJECTS), True)))
                pooled = [statistics.mean(values[(mode, metric, "D_temporal", t, s)][u] -
                                          values[(mode, metric, other, t, s)][u] for t, s in pairs) for u in SUBJECTS]
                differences.append(dict(kind="overall_delta", teacher="all", student="all", metric=metric, head=mode,
                                        contrast=f"D-{SHORT[other]}", **stats(pooled, True)))

    trace = {"split_hash_patterns_by_subject": {}, "within_arm_trace_mismatches": 0,
             "across_teacher_trace_mismatches": 0, "teacher_target_mismatches": 0,
             "self_vs_native_initial_mismatches": 0, "self_vs_temporal_aux_init_mismatches": 0,
             "native_shared_runs": 0, "self_shared_runs": 0}
    for u in SUBJECTS:
        trace["split_hash_patterns_by_subject"][str(u)] = len({(r["uid_train_sha"], r["uid_val_sha"]) for r in runs if r["subject"] == u})
    keys = ("receiver_initial_model_sha256", "auxiliary_head_init_sha256", "receiver_stream_end_sha256",
            "train_tensor_sha256", "val_tensor_sha256", "batch_order_sha256", "updates", "optimizer")
    for u in SUBJECTS:
        for z in SEEDS:
            for s in STUDENTS:
                a = row(TEACHERS[0], s, u, z, "A_native", "main")
                e = row(TEACHERS[0], s, u, z, "E_self", "main")
                trace["native_shared_runs"] += 1
                trace["self_shared_runs"] += 1
                if a["trace_ids"]["native_initial_model_sha256"] != e["trace_ids"]["receiver_initial_model_sha256"]:
                    trace["self_vs_native_initial_mismatches"] += 1
                for t in TEACHERS:
                    d = row(t, s, u, z, "D_temporal", "main")["trace_ids"]
                    if e["trace_ids"]["auxiliary_head_init_sha256"] != d["auxiliary_head_init_sha256"]:
                        trace["self_vs_temporal_aux_init_mismatches"] += 1
                    for arm in ("B_global", "C_shuffled"):
                        v = row(t, s, u, z, arm, "main")["trace_ids"]
                        if any(v.get(k) != d.get(k) for k in keys):
                            trace["within_arm_trace_mismatches"] += 1
                for arm in ("B_global", "C_shuffled", "D_temporal"):
                    ts = [row(t, s, u, z, arm, "main")["trace_ids"] for t in TEACHERS]
                    if any(any(v.get(k) != ts[0].get(k) for k in keys) for v in ts[1:]):
                        trace["across_teacher_trace_mismatches"] += 1
            for t in TEACHERS:
                targets = {row(t, s, u, z, arm, "main")["trace_ids"]["teacher_target_sha256"]
                           for s in STUDENTS for arm in ("B_global", "C_shuffled", "D_temporal")}
                if len(targets) != 1:
                    trace["teacher_target_mismatches"] += 1

    params = manifest["parameters"]
    student_config, teacher_config, teacher_native_config = {}, {}, {}
    for s in STUDENTS:
        e = params[f"{TEACHERS[0]}_{s}"]
        c, m = e["student"], e["module"]
        student_config[s] = {k: c[k] for k in ("model_name", "epochs", "batch_size", "lr", "weight_decay",
                                              "optimizer_type", "optimizer_betas", "optimizer_eps",
                                              "clip_grad_norm", "label_smoothing", "lr_scheduler", "input_preprocessing")}
        student_config[s].update(dropout_stream=c["randomness"]["dropout_stream"],
                                 head_lr_mult=m["student_head_lr_mult"][s],
                                 effective_head_lr=c["lr"] * m["student_head_lr_mult"][s] * max(1, m["low_shot_lr_ref_trials"] / 29))
    for t in TEACHERS:
        e = params[f"{t}_{STUDENTS[0]}"]
        m, c = e["module"], e["teacher"]
        teacher_native_config[t] = {k: c[k] for k in ("model_name", "epochs", "batch_size", "lr", "weight_decay",
                                                       "optimizer_type", "optimizer_betas", "optimizer_eps",
                                                       "clip_grad_norm", "label_smoothing", "lr_scheduler", "input_preprocessing")}
        teacher_config[t] = {k: m[k] for k in ("teacher_probe_type", "probe_lr", "probe_wd", "probe_clip",
                                               "probe_scheduler", "probe_head_seed_offset", "target_steps",
                                               "temperature", "use_entropy_gate", "kd_weight", "alpha",
                                               "warmup_epochs", "ramp_epochs", "low_shot_lr_ref_trials")}
        teacher_config[t]["effective_probe_lr"] = m["probe_lr"] * max(1, m["low_shot_lr_ref_trials"] / 29)
    fold_patterns = sorted({json.dumps(r["class_counts"], sort_keys=True) for r in runs})
    result = {"scope": "inner_validation", "dataset": "BNCI2014001",
              "aggregation": "Mean of 3 seeds within subject; equal mean of 9 model pairs within subject; 95% Student t interval over 9 subjects (df=8).",
              "pair_means": [r for r in means if r["kind"] == "pair_mean"],
              "overall_means": [r for r in means if r["kind"] == "overall_mean"],
              "pair_differences": [r for r in differences if r["kind"] == "pair_delta"],
              "overall_differences": [r for r in differences if r["kind"] == "overall_delta"],
              "trace_audit": trace, "prediction_audit": audit, "student_config": student_config,
              "teacher_probe_config": teacher_config, "teacher_native_config": teacher_native_config,
              "class_count_patterns": [json.loads(x) for x in fold_patterns]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "aggregate_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    fields = ("kind", "teacher", "student", "metric", "head", "arm", "contrast", "mean", "ci_low", "ci_high",
              "n_subjects", "positive", "tie", "negative")
    with (OUT / "aggregate_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(means + differences)

    def ci(r, signs=False):
        text = f'{r["mean"]:.2f} [{r["ci_low"]:.2f}, {r["ci_high"]:.2f}]'
        return text + (f' ({r["positive"]}/{r["tie"]}/{r["negative"]})' if signs else "")

    def table(headers, body):
        return ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"] + [
            "| " + " | ".join(str(x) for x in line) + " |" for line in body]

    mi = {(r["kind"], r["teacher"], r["student"], r["metric"], r["head"], r["arm"]): r for r in means}
    di = {(r["kind"], r["teacher"], r["student"], r["metric"], r["head"], r["contrast"]): r for r in differences}
    md = [
        "# BNCI2014001 五组 WCC 校准内验证报告", "",
        "范围：二分类，9 名被试，3 个种子（666/667/668），3 个教师 × 3 个学生。每个被试和种子使用同一校准内 29/14 划分。"
        "各种子沿用各自冻结的校准 UID；每名被试有 3 组不同的训练/验证 UID 哈希。"
        "按每类校准 UID 顺序取末尾 floor(n/3) 作验证；所有结果来自内验证预测。", "",
        "## 统计口径", "",
        "指标为百分数，差值为百分点。先在每名被试内平均三个种子；总体再在该被试内等权平均九个师生组合，"
        "最后以九名被试为统计单位计算均值与双侧 95% Student t 区间（df=8）。"
        "差值按同一被试配对；括号为 D 优于/持平/低于对照的人数。A 和 E 每个学生×被试×种子只训练和存储一次，"
        "在九对统计中按对应学生共享。A 只有原生头；融合比较中 A 使用原生输出。", "",
        "## 五组定义", "",
        "- A：学生原生 CE。",
        "- B：教师四窗温度分布按熵门控聚合为试次分布，广播到四窗，保留试次门控总质量并均分。",
        "- C：按 UID 和种子固定生成无固定点窗置换，教师窗输出与对应门控一起移动。",
        "- D：原始逐窗对齐 WCC。",
        "- E：独立同结构学生 CE 副本训练供体；仅用训练折标签训练 detach 时间探针，原生图池化成四窗后按 D 蒸馏。", "",
        "## 总体等权均值", "",
    ]
    for mode, arms in modes.items():
        md += [f"### {mode}", ""]
        body = [[SHORT[a]] + [ci(mi[("overall_mean", "all", "all", m, mode, a)]) for m in METRICS] for a in arms]
        md += table(["组", "BA % [95% CI]", "Accuracy % [95% CI]"], body) + [""]
    md += ["## 总体配对差 D − 对照", ""]
    body = []
    for mode in modes:
        cs = ("D-A", "D-B", "D-C", "D-E") if mode != "aux" else ("D-B", "D-C", "D-E")
        for c in cs:
            body.append([mode, c] + [ci(di[("overall_delta", "all", "all", m, mode, c)], True) for m in METRICS])
    md += table(["头", "对比", "BA Δ [95% CI] (+/=/−)", "Accuracy Δ [95% CI] (+/=/−)"], body) + [""]
    md += ["## 每个师生组合的五组均值", "", "每格为 BA% / Accuracy%，先平均种子，再平均九人。区间及完整细项见 CSV 和 JSON。", ""]
    for mode, arms in modes.items():
        md += [f"### {mode}", ""]
        body = []
        for t, s in pairs:
            line = [NAMES[t], NAMES[s]]
            for a in arms:
                v = [mi[("pair_mean", t, s, m, mode, a)]["mean"] for m in METRICS]
                line.append(f"{v[0]:.2f} / {v[1]:.2f}")
            body.append(line)
        md += table(["教师", "学生"] + [SHORT[a] for a in arms], body) + [""]
    md += ["## 每个师生组合的配对差", "", "每格为均差 [95% CI] (+/=/−)，统计单位为九名被试。", ""]
    for mode in modes:
        cs = ("D-A", "D-B", "D-C", "D-E") if mode != "aux" else ("D-B", "D-C", "D-E")
        for m in METRICS:
            label = "BA" if m == METRICS[0] else "Accuracy"
            md += [f"### {mode} · {label}", ""]
            body = [[NAMES[t], NAMES[s]] + [ci(di[("pair_delta", t, s, m, mode, c)], True) for c in cs] for t, s in pairs]
            md += table(["教师", "学生"] + list(cs), body) + [""]
    md += ["## 教师与学生概况", "", "以下先在被试内平均种子及同组的三个模型，再平均九人。", ""]
    body = []
    for role, names in (("教师", TEACHERS), ("学生", STUDENTS)):
        for name in names:
            for mode in ("main", "fused"):
                vv = []
                for m in METRICS:
                    v = [statistics.mean(values[(mode, m, "D_temporal", t, s)][u] for t, s in pairs
                                         if (t if role == "教师" else s) == name) for u in SUBJECTS]
                    vv.append(f"{statistics.mean(v):.2f}")
                body.append([role, NAMES[name], mode] + vv)
    md += table(["分组", "模型", "D 头", "BA %", "Accuracy %"], body) + [""]
    md += ["## 配方与实现", "",
           "校准窗为 4 秒，250 Hz；学生沿用原生模型与输入适配。训练 100 轮，AdamW、epoch cosine、梯度裁剪 1、标签平滑 0。"
           "MI 的 CE 无类别权重。B/C/D/E 使用 T=4、熵门控的 T² KL，权重 0.5，warmup/ramp 各 5 轮；"
           "主头保留原生 CE，辅助时间头负责 KD，融合 alpha=0.5。ADFCNN 使用双分支区间对齐折叠。"
           "所有条件关闭 TF32，CPU 线程 1、数据加载 worker 0。", ""]
    body = []
    for s, c in student_config.items():
        body.append([NAMES[s], c["batch_size"], c["lr"], c["weight_decay"], c["head_lr_mult"],
                     f'{c["effective_head_lr"]:.9g}', c["dropout_stream"]])
    md += table(["学生", "Batch", "LR", "WD", "头 LR 倍率", "实际头 LR", "Dropout 随机流"], body) + [""]
    body = [[NAMES[t], c["batch_size"], c["lr"], c["weight_decay"], c["optimizer_type"], c["lr_scheduler"]]
            for t, c in teacher_native_config.items()]
    md += table(["教师主体", "Batch", "CE LR", "WD", "优化器", "调度"], body) + [""]
    body = [[NAMES[t], c["teacher_probe_type"], c["probe_lr"], f'{c["effective_probe_lr"]:.9g}', c["probe_wd"], c["probe_scheduler"]]
            for t, c in teacher_config.items()]
    md += table(["教师", "探针", "基础 LR", "实际 LR", "WD", "调度"], body) + [""]
    md += ["教师主体按原生 CE 训练 100 轮，四窗共享线性探针另用内训练标签更新；逐轮记录训练折目标供 B/C/D 共用。"
           "探针和辅助头 LR 采用原配方的低样本补偿：基础 LR × 倍率 × max(1, 40/29)。"
           "E 的供体与接收者独立初始化，探针输入 detach，"
           "不向供体骨干传梯度。学生的批序、初始状态、辅助头初始化和随机流在配对条件间核验。", "",
           "## 覆盖、折叠与复用审计", "",
           "BCD 队列 81/81，E 队列 81/81，均无失败。A 为 81 个共享训练，E 为 81 个共享训练；"
           "B/C/D 各 243 个师生×被试×种子条件。2,511 条逐头指标由内验证 NPZ 重算并与运行记录核对。"
           f'810 次辅助头折叠检查最大绝对误差 {audit["max_fold_error"]:.3g}。'
           "逐组核验 UID、训练/验证输入哈希、初始化、批序、辅助头初始化、随机流末态和优化器。", "",
           f'补充摘要审计：组内 B/C/D trace 不一致 {trace["within_arm_trace_mismatches"]}，'
           f'跨教师 trace 不一致 {trace["across_teacher_trace_mismatches"]}，'
           f'教师目标哈希不一致 {trace["teacher_target_mismatches"]}，'
           f'E 与 A 初始化不一致 {trace["self_vs_native_initial_mismatches"]}，'
           f'E 与 D 辅助头初始化不一致 {trace["self_vs_temporal_aux_init_mismatches"]}。', "",
           "历史 WCC 内验证候选按完整源清单核验后未复用：77 个登记路径中 9 个存在哈希差异或缺失。"
           "此前只核对 7 个关键路径时发现 1 个差异，两次比较范围不同。IFNet 的旧/新输入张量哈希不同，"
           "尚未确定具体变换原因；EEGNet 和 ADFCNN 的抽查初始化、输入、更新数及随机流相同，"
           "但完整源清单仍不匹配。因此本轮 A/D 按统一代码重新训练，未混入历史预测。", "",
           "差异路径：", "",
           "- collab/temporal_cam.py",
           "- experiments/bidir/all45_nocam_vs_kd_protocol.py",
           "- experiments/bidir/fixed_fewshot.py",
           "- experiments/bidir/queue_wcc_final.py",
           "- experiments/bidir/report_wcc_final.py",
           "- experiments/bidir/run_mirepnet_fewshot_8_30.py（缺失）",
           "- experiments/bidir/wcc_final_preprocessing.py",
           "- experiments/bidir/wcc_final_protocol.py",
           "- models/__init__.py", "",
           "详细逐头记录与预测位于 /data1/llx/BigSmallcollab/results/bidir/wcc_five_arm_001_9pair_3seed_v1/；"
           "同目录的 summary_input.json 和 summary_audit.json 保留来源与核验信息。"
           "本目录的 aggregate_summary.csv、aggregate_summary.json 提供可机读汇总。", ""]
    (OUT / "report.md").write_text("\n".join(md))
    print(json.dumps({"report": str(OUT / "report.md"), "json": str(OUT / "aggregate_summary.json"),
                      "csv": str(OUT / "aggregate_summary.csv"), "trace_audit": trace,
                      "overall_means": [r for r in means if r["kind"] == "overall_mean"],
                      "overall_differences": [r for r in differences if r["kind"] == "overall_delta"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
