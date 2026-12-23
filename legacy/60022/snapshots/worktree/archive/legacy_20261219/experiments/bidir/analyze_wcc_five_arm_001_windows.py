#!/usr/bin/env python3
"""Read-only calibration target audit for the five-arm WCC run."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import numpy as np
import torch
from experiments.storage import REPORTS_ROOT, require_report_output

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
BASE = Path("/data1/llx/BigSmallcollab/results/bidir/wcc_five_arm_001_9pair_3seed_v1")
TARGETS = BASE / "teacher_targets" / "BNCI2014001"
RUNS = BASE / "runs" / "BNCI2014001"
OUT = require_report_output(REPORTS_ROOT / "wcc_five_arm_001_window_audit_v1/report.md").parent
TEACHERS = ("cbramod", "mirepnet", "neurogpt")
STUDENTS = ("ifnet", "eegnet", "adfcnn")
SUBJECTS, SEEDS = range(1, 10), (666, 667, 668)
PAIRS = list(itertools.combinations(range(4), 2))
PERMS = [p for p in itertools.permutations(range(4)) if all(p[i] != i for i in range(4))]
EPOCH = np.arange(1, 101)
LAMBDA = .5 * np.clip((EPOCH - 5) / 5, 0, 1)
PERIODS = {"active_6_100": ((EPOCH >= 6), None), "active_weighted": ((EPOCH >= 6), LAMBDA),
           "early_6_20": ((EPOCH >= 6) & (EPOCH <= 20), None),
           "middle_41_60": ((EPOCH >= 41) & (EPOCH <= 60), None),
           "late_81_100": (EPOCH >= 81, None)}
TCRIT = 2.3060041350333704


def require(ok, msg):
    if not ok:
        raise AssertionError(msg)


def read(p):
    return json.loads(p.read_text())


def file_sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def array_sha(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def uid_sha(uids):
    return hashlib.sha256(json.dumps(list(uids), ensure_ascii=False).encode()).hexdigest()


def prob(logits, temperature):
    d = (logits[:, :, 1, :].astype(np.float64) - logits[:, :, 0, :].astype(np.float64)) / temperature
    return 1 / (1 + np.exp(-np.clip(d, -700, 700)))


def entropy(p):
    p = np.clip(p, 1e-300, 1 - 1e-16)
    return -(p * np.log(p) + (1 - p) * np.log1p(-p))


def period_mean(v, mask, weights):
    w = np.ones(100) if weights is None else weights
    return float(np.average(np.asarray(v)[mask], weights=w[mask]))


def corr(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 1e-15 else 0.0


def permutation(uids, seed):
    out = []
    for uid in uids:
        digest = hashlib.sha256((str(seed) + "\0" + uid + "\0C_shuffled").encode()).digest()
        out.append(PERMS[int.from_bytes(digest[:8], "big") % len(PERMS)])
    return np.asarray(out, dtype=np.int64)


def batch_orders(seed, expected):
    generator = torch.Generator(device="cpu").manual_seed(seed + 100003)
    orders = torch.stack([torch.randperm(29, generator=generator) for _ in range(100)]).numpy()
    require(array_sha(orders) == expected, f"Batch-order hash mismatch seed {seed}")
    return orders


def target_metrics(logits, y, uids, seed, orders, batch_sizes):
    gate = np.clip(1 - entropy(prob(logits, 1)) / math.log(2), 0, 1)
    p4 = prob(logits, 4)
    out = {}
    tri = np.triu_indices(29, 1)
    same_class = y[tri[0]] == y[tri[1]]
    for temp in (1, 4):
        p = prob(logits, temp)
        a = np.stack([p[:, :, i] for i, j in PAIRS], -1)
        b = np.stack([p[:, :, j] for i, j in PAIRS], -1)
        diff = abs(a - b)
        js = entropy((a + b) / 2) - (entropy(a) + entropy(b)) / 2
        pairw = np.stack([(gate[:, :, i] + gate[:, :, j]) / 2 for i, j in PAIRS], -1)
        denom = pairw.sum((1, 2))
        between = abs(p[:, tri[0], :] - p[:, tri[1], :])
        mass = gate.sum(-1)
        neff = np.divide(mass ** 2, (gate ** 2).sum(-1), out=np.zeros_like(mass), where=(gate ** 2).sum(-1) > 1e-20)
        centered = p - p.mean(-1, keepdims=True)
        correct = np.where(y[None, :, None] == 1, p, 1 - p)
        ep = {
            "pair_abs_pp": diff.mean((1, 2)) * 100,
            "pair_js_nats": js.mean((1, 2)),
            "four_same_pct": ((p > .5) == (p[:, :, :1] > .5)).all(-1).mean(1) * 100,
            "pair_same_pct": (((a > .5) == (b > .5)).mean((1, 2))) * 100,
            "gate_pair_abs_pp": np.divide((pairw * diff).sum((1, 2)), denom, out=np.zeros(100), where=denom > 1e-20) * 100,
            "center_abs_pp": abs(centered).mean((1, 2)) * 100,
            "between_all_abs_pp": between.mean((1, 2)) * 100,
            "between_same_abs_pp": between[:, same_class, :].mean((1, 2)) * 100,
            "between_diff_abs_pp": between[:, ~same_class, :].mean((1, 2)) * 100,
            "gate_mean": gate.mean((1, 2)),
            "gate_mass_per_trial": mass.mean(1),
            "effective_windows": neff.mean(1),
        }
        for w in range(4):
            ep[f"gate_w{w+1}"] = gate[:, :, w].mean(1)
            ep[f"correct_p_w{w+1}_pct"] = correct[:, :, w].mean(1) * 100
        for period, (mask, weights) in PERIODS.items():
            out[(str(temp), period)] = {k: period_mean(v, mask, weights) for k, v in ep.items()}
        if temp == 4:
            late = centered[80:]
            stability = {"odd_even_center_corr": corr(late[::2].mean(0), late[1::2].mean(0)),
                         "first_last_center_corr": corr(late[:10].mean(0), late[10:].mean(0)),
                         "late_center_abs_pp": float(abs(late).mean() * 100)}
    perm = permutation(uids, seed)
    pc = np.take_along_axis(p4, perm[None, :, :], axis=2)
    gc = np.take_along_axis(gate, perm[None, :, :], axis=2)
    mass = gate.sum(-1, keepdims=True)
    q = np.divide((gate * p4).sum(-1, keepdims=True), mass,
                  out=np.full_like(mass, .5), where=mass > 1e-8)
    pb = np.broadcast_to(q, p4.shape)
    gb = np.broadcast_to(mass / 4, gate.shape)
    invariant = {
        "c_mass_max": float(abs(gc.sum(-1, keepdims=True) - mass).max()),
        "b_mass_max": float(abs(gb.sum(-1, keepdims=True) - mass).max()),
        "c_weighted_p_max": float(abs((gc * pc).sum(-1) - (gate * p4).sum(-1)).max()),
        "b_weighted_p_max": float(abs((gb * pb).sum(-1) - (gate * p4).sum(-1)).max()),
        "c_unweighted_p_max": float(abs(pc.mean(-1) - p4.mean(-1)).max()),
        "b_unweighted_p_change_max": float(abs(pb.mean(-1) - p4.mean(-1)).max()),
    }
    for name, px, gx in (("dc", pc, gc), ("db", pb, gb)):
        joint = .5 * (abs(gate*p4 - gx*px) + abs(gate*(1-p4) - gx*(1-px)))
        den = gate.sum((1, 2))
        ep = {f"{name}_abs_pp": abs(p4-px).mean((1, 2))*100,
              f"{name}_joint_gate_tv": np.divide(joint.sum((1, 2)), den, out=np.zeros(100), where=den > 1e-20)}
        for period, (mask, weights) in PERIODS.items():
            out.setdefault(("4", period), {}).update({k: period_mean(v, mask, weights) for k, v in ep.items()})
    coeff = {}
    for bs in sorted(batch_sizes):
        ep_values = []
        for e in range(100):
            bv = []
            for start in range(0, 29, bs):
                ix = orders[e, start:start+bs]
                g, p = gate[e, ix], p4[e, ix]
                den = g.sum() + 1e-8
                row = {}
                for name, px, gx in (("dc", pc[e, ix], gc[e, ix]), ("db", pb[e, ix], gb[e, ix])):
                    tv = .5 * (abs(g*p-gx*px) + abs(g*(1-p)-gx*(1-px))).sum() / den
                    row[name+"_batch_joint_tv"] = float(tv)
                    row[name+"_loss_coefficient_half_l1"] = float(LAMBDA[e] * 16 * tv)
                bv.append(row)
            ep_values.append({k: statistics.mean(x[k] for x in bv) for k in bv[0]})
        coeff[str(bs)] = {period: {k: period_mean([v[k] for v in ep_values], mask,
                                                  None if k.endswith("loss_coefficient_half_l1") else weights)
                                   for k in ep_values[0]} for period, (mask, weights) in PERIODS.items()}
    return out, stability, invariant, coeff


def summarize(rows, group_keys, metric_keys):
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in group_keys)
        groups.setdefault(key, {}).setdefault(r["subject"], {}).setdefault(r["seed"], []).append(r)
    result = []
    for key, subjects in groups.items():
        require(set(subjects) == set(SUBJECTS), f"Missing subject in {key}")
        metrics = {}
        for m in metric_keys:
            v = []
            for s in SUBJECTS:
                require(set(subjects[s]) == set(SEEDS), f"Missing seed in {key}/{s}")
                v.append(statistics.mean(statistics.mean(r[m] for r in subjects[s][z]) for z in SEEDS))
            mean = statistics.mean(v)
            half = TCRIT * statistics.stdev(v) / 3
            metrics[m] = {"mean": mean, "ci_low": mean-half, "ci_high": mean+half}
        result.append(dict(zip(group_keys, key), metrics=metrics))
    return result


def main():
    target_rows, stability_rows, coeff_rows, prediction_rows, sources = [], [], [], [], []
    maxinv = {}
    order_cache = {}
    for subject in SUBJECTS:
        for seed in SEEDS:
            for teacher in TEACHERS:
                sub = f"s{subject}_seed{seed}"
                tf, rf = TARGETS/sub/teacher, RUNS/sub/teacher
                te, re = read(tf/"evaluation.json"), read(rf/"evaluation.json")
                require(te["scope"] == "inner_train_targets_only" and re["scope"] == "inner_validation", "Scope mismatch")
                require((te["subject"], te["seed"], te["teacher"]) == (subject, seed, teacher), "Target identity mismatch")
                require((re["subject"], re["seed"], re["teacher"]) == (subject, seed, teacher), "Run identity mismatch")
                uids, vuids = re["train_uids"], re["val_uids"]
                require(len(uids) == 29 and len(vuids) == 14 and set(uids).isdisjoint(vuids), "Fold mismatch")
                require(uid_sha(uids) == te["train_uid_sha256"] == re["train_uid_sha256"], "Training UID SHA mismatch")
                require(uid_sha(vuids) == te["val_uid_sha256"] == re["val_uid_sha256"], "Validation UID SHA mismatch")
                require(te["order_sha256"] == re["order_sha256"], "Order identity mismatch")
                order_key = (seed, te["order_sha256"])
                if order_key not in order_cache:
                    order_cache[order_key] = batch_orders(seed, te["order_sha256"])
                for folder, name in ((tf, "targets.npz"), (rf, "predictions.npz")):
                    expected = read(folder/"completion.json")
                    require(expected == {n: file_sha(folder/n) for n in ("evaluation.json", name)}, "Completion SHA mismatch")
                require(te["artifact_sha256"] == file_sha(tf/"targets.npz"), "Target file SHA mismatch")
                require(re["artifact_sha256"] == file_sha(rf/"predictions.npz"), "Prediction file SHA mismatch")
                with np.load(rf/"predictions.npz", allow_pickle=False) as z:
                    vy = z["y"].astype(int)
                    require(z["uids"].astype(str).tolist() == vuids and vy.shape == (14,), "Validation UID mismatch")
                    mapping = {}
                    for uid, label in zip(vuids, vy):
                        suffix = uid.rsplit("|class-", 1)[-1]
                        require(suffix in ("left_hand", "right_hand"), "Unexpected UID class")
                        require(suffix not in mapping or mapping[suffix] == int(label), "Inconsistent UID labels")
                        mapping[suffix] = int(label)
                    require(len(mapping) == 2 and set(mapping.values()) == {0, 1}, "Incomplete class mapping")
                    y = np.asarray([mapping[u.rsplit("|class-", 1)[-1]] for u in uids])
                    for student in STUDENTS:
                        for head in ("main", "fused"):
                            d = z[f"{student}_D_temporal_{head}"].argmax(1)
                            for other, arm in (("B", "B_global"), ("C", "C_shuffled")):
                                o = z[f"{student}_{arm}_{head}"].argmax(1)
                                prediction_rows.append(dict(subject=subject, seed=seed, teacher=teacher, student=student,
                                    head=head, contrast="D-"+other, same_pct=float((d == o).mean()*100),
                                    d_right_other_wrong_pct=float(((d == vy) & (o != vy)).mean()*100),
                                    d_wrong_other_right_pct=float(((d != vy) & (o == vy)).mean()*100)))
                with np.load(tf/"targets.npz", allow_pickle=False) as z:
                    logits = z["targets"]
                require(logits.shape == (100, 29, 2, 4) and array_sha(logits) == te["trace"]["target_sha256"]
                        == re["teacher_targets_sha256"], "Target array mismatch")
                sizes = {int(re["students"][s]["arms"]["D_temporal"]["optimizer"]["batch_size"]) for s in STUDENTS}
                metrics, stable, inv, coeff = target_metrics(logits, y, uids, seed, order_cache[order_key], sizes)
                for k, v in inv.items():
                    maxinv[k] = max(maxinv.get(k, 0), v)
                for (temp, period), vals in metrics.items():
                    target_rows.append(dict(subject=subject, seed=seed, teacher=teacher, temperature=temp, period=period, **vals))
                stability_rows.append(dict(subject=subject, seed=seed, teacher=teacher, **stable))
                for bs, periods in coeff.items():
                    for period, vals in periods.items():
                        coeff_rows.append(dict(subject=subject, seed=seed, teacher=teacher, batch_size=bs, period=period, **vals))
                sources.append(dict(subject=subject, seed=seed, teacher=teacher,
                    target_path=str(tf/"targets.npz"), target_sha256=te["artifact_sha256"],
                    target_evaluation_sha256=file_sha(tf/"evaluation.json"), train_uid_sha256=te["train_uid_sha256"],
                    val_uid_sha256=te["val_uid_sha256"], order_sha256=te["order_sha256"],
                    run_path=str(rf/"predictions.npz"), run_sha256=re["artifact_sha256"],
                    run_evaluation_sha256=file_sha(rf/"evaluation.json")))
                print("checked", sub, teacher, flush=True)
    def metric_names(rows, keys):
        return sorted(set(rows[0]) - set(keys))
    tk = ("subject", "seed", "teacher", "temperature", "period")
    sk = ("subject", "seed", "teacher")
    ck = ("subject", "seed", "teacher", "batch_size", "period")
    pk = ("subject", "seed", "teacher", "student", "head", "contrast")
    tm = metric_names(target_rows, tk)
    sm = metric_names(stability_rows, sk)
    cm = metric_names(coeff_rows, ck)
    pm = metric_names(prediction_rows, pk)
    # Some metrics exist only at T=4, so summarize each temperature separately.
    target_summary = []
    for temp in ("1", "4"):
        rr = [r for r in target_rows if r["temperature"] == temp]
        target_summary += summarize(rr, ("teacher", "temperature", "period"), metric_names(rr, tk))
    stable_summary = summarize(stability_rows, ("teacher",), sm)
    coeff_summary = summarize(coeff_rows, ("teacher", "batch_size", "period"), cm)
    pred_summary = summarize(prediction_rows, ("teacher", "student", "head", "contrast"), pm)
    pred_overall = summarize(prediction_rows, ("head", "contrast"), pm)
    output = dict(scope="calibration inner train targets; inner validation predictions only",
                  aggregation="Mean seeds within subject, equal mean over pairs when pooled, 95% Student t interval over 9 subjects (df=8)",
                  gate="clip(1-H(softmax(logits,T=1))/ln(2),0,1)",
                  active_weight="0.5*clip((epoch-5)/5,0,1); target active_weight uses this relative epoch weight",
                  invariance_max=maxinv, targets=target_summary, stability=stable_summary, coefficients=coeff_summary,
                  prediction_agreement=pred_summary, prediction_agreement_overall=pred_overall)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"summary.json").write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    (OUT/"sources.json").write_text(json.dumps(sources, indent=2, ensure_ascii=False) + "\n")
    code = ("experiments/bidir/wcc_five_arm_001.py", "collab/window_class_cam_kd.py",
            "collab/direct_fc_kd.py", "collab/all45_nocam_vs_kd.py",
            "experiments/bidir/analyze_wcc_five_arm_001_windows.py")
    (OUT/"code_sources.json").write_text(json.dumps(
        {p: file_sha(Path(p)) for p in code}, indent=2, ensure_ascii=False) + "\n")
    for name, rows in (("target_subject_seed.csv", target_rows), ("prediction_subject_seed.csv", prediction_rows)):
        fields = sorted(set().union(*(r.keys() for r in rows)))
        with (OUT/name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    write_report(output)
    print("complete", OUT, flush=True)


def write_report(o):
    names = {"cbramod": "CBraMod", "mirepnet": "MIRepNet", "neurogpt": "NeuroGPT"}
    def table(head, rows):
        return ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"] + [
            "| " + " | ".join(map(str, r)) + " |" for r in rows] + [""]
    def f(v, n=2):
        return f"{v:.{n}f}"
    lines = ["# 教师时间窗目标审计", "",
             "仅使用本轮 81 份校准内训练目标和匹配的 14 条内验证预测。每个教师有 9 名被试 × 3 种子。"
             "先在被试内平均种子，再对 9 名被试计算均值和 95% t 区间。预测总体另在被试内等权平均 9 个师生组合。", "",
             "目标是 100 轮 × 29 训练试次 × 2 类 × 4 窗的 logits。T=1 用于门控，T=4 是实际蒸馏温度。"
             "二分类概率绝对差等于 TV，单位为百分点。JS 使用自然对数，单位为 nats。", "",
             "## 活跃轮次的时间窗差异", "",
             "第 6 至 100 轮等权。门控加权窗差使用两窗门控的算术平均作为描述性权重。"
             "同类与异类试次参照使用同轮同窗全部不同试次对。", ""]
    rows = []
    for x in o["targets"]:
        if x["period"] != "active_6_100":
            continue
        m=x["metrics"]
        rows.append([names[x["teacher"]], x["temperature"]] + [f(m[k]["mean"], 4 if k=="pair_js_nats" else 2)
                    for k in ("pair_abs_pp","pair_js_nats","four_same_pct","pair_same_pct","gate_pair_abs_pp",
                              "between_same_abs_pp","between_diff_abs_pp","effective_windows")])
    lines += table(["教师","T","窗差 pp","JS nats","四窗同判 %","两窗同判 %","门控窗差 pp",
                    "同类跨试次 pp","异类跨试次 pp","有效窗数"], rows)
    lines += ["## 实际目标与门控", "",
              "D 保留各窗目标及门控。C 按 UID 与种子固定置换两者。B 将 T=4 概率按门控聚合为试次目标，"
              "广播四窗并均分该试次门控总质量。联合 TV 比较归一化的窗×类别目标系数，包含门控位置变化。", ""]
    rows=[]
    for x in o["targets"]:
        if x["temperature"]!="4" or x["period"] not in ("active_6_100","active_weighted","late_81_100"):
            continue
        m=x["metrics"]
        rows.append([names[x["teacher"]],x["period"]]+[f(m[k]["mean"],4) for k in
                    ("dc_abs_pp","db_abs_pp","dc_joint_gate_tv","db_joint_gate_tv","gate_mean","gate_mass_per_trial")])
    lines += table(["教师","轮次","D-C 窗差 pp","D-B 窗差 pp","D-C 联合TV","D-B 联合TV","平均门控","每试次门控质量"],rows)
    lines += ["批次系数分析按核验过的实际随机顺序和各学生 batch 大小重新归一化，报告在 summary.json。"
              "系数变化为目标系数的半 L1，包含当轮 λ 和 T²。未测量参数梯度。", "",
              "## 正确类概率与时间趋势", ""]
    rows=[]
    for x in o["targets"]:
        if x["temperature"]!="4" or x["period"] not in ("early_6_20","middle_41_60","late_81_100"):
            continue
        m=x["metrics"]
        rows.append([names[x["teacher"]],x["period"],f(m["pair_abs_pp"]["mean"]),f(m["pair_js_nats"]["mean"],5)]
                    +[f(m[f"correct_p_w{i}_pct"]["mean"]) for i in range(1,5)])
    lines += table(["教师","轮次","窗差 pp","JS nats","窗1正确类 %","窗2","窗3","窗4"],rows)
    lines += ["末 20 轮先逐试次去四窗均值，再比较奇偶轮及前后十轮平均残差的余弦相关。", ""]
    lines += table(["教师","奇偶相关","前后相关","残差绝对值 pp"],
                   [[names[x["teacher"]]]+[f(x["metrics"][k]["mean"],4) for k in
                     ("odd_even_center_corr","first_last_center_corr","late_center_abs_pp")] for x in o["stability"]])
    lines += ["## 内验证逐试次分类一致性", "",
              "每个模型对先平均种子，再在被试内等权平均九对。D 对/对照错和反向比例的分母均为 14 条验证试次。", ""]
    lines += table(["头","对比","同判 %","D对对照错 %","D错对照对 %"],
        [[x["head"],x["contrast"]]+[f(x["metrics"][k]["mean"]) for k in
          ("same_pct","d_right_other_wrong_pct","d_wrong_other_right_pct")] for x in o["prediction_agreement_overall"]])
    lines += ["## 公式与核验", "",
              "Global KD 使用 q=Σ(g·p_T)/Σg，零质量回退均匀分布。每窗权重为 Σg/4，"
              "批内损失为 Σw·T² KL(q||s_T)/(Σw+1e-8)。D 使用原始逐窗 p_T 和 g。"
              "C 使用固定 UID 置换后的 p_T 和 g。学生主头保留原生 CE，辅助头接受 KD，融合为主辅 logits 各 0.5。",
              "", "每份目标的文件和数组哈希、训练 UID 哈希、批序哈希、内验证范围均核对。"
              "训练标签由 UID 类别后缀得到，类别映射逐份用内验证 y/UID 核对。"]
    lines += ["", "最大差值核对（B 未加权均值允许变化）", ""]
    lines += table(["项目","最大绝对误差"], [[k,f(v,12)] for k,v in o["invariance_max"].items()])
    lines += ["C 保留每试次未加权窗均值与门控加权目标；B 保留门控质量及加权目标均值。"
              "B 的未加权均值一般可以变化。报告只描述已保存的目标和预测，不能据此推断训练梯度相同。", "",
              "逐被试种子数据、区间与来源见 target_subject_seed.csv、prediction_subject_seed.csv、summary.json、sources.json。", ""]
    (OUT/"report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
