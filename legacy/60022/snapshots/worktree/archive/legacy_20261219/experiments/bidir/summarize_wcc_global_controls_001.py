"""Build the eight-arm calibration-only summary from verified prediction artifacts."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[k] = "1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
import numpy as np
from experiments.storage import REPORTS_ROOT, require_report_output

BASE = Path("/data1/llx/BigSmallcollab/results/bidir")
ROOT = BASE / "wcc_global_controls_001_9pair_3seed_v1"
OLD = BASE / "wcc_five_arm_001_9pair_3seed_v1"
OUT = require_report_output(REPORTS_ROOT / "wcc_global_controls_001_9pair_3seed_v1/report.md").parent
TEACHERS = ("cbramod", "mirepnet", "neurogpt")
STUDENTS = ("ifnet", "eegnet", "adfcnn")
SUBJECTS, SEEDS = range(1, 10), (666, 667, 668)
NEW = ("F_pooled", "G_global_fc", "H_direct_fc")
ALL = ("A_native", "B_global", "C_shuffled", "D_temporal", "E_self") + NEW
SHORT = dict(zip(ALL, "ABCDEFGH"))
NAMES = {"cbramod":"CBraMod", "mirepnet":"MIRepNet", "neurogpt":"NeuroGPT",
         "ifnet":"IFNet", "eegnet":"EEGNet", "adfcnn":"ADFCNN"}
METRICS = ("balanced_accuracy_percent", "accuracy_percent")
CONTRASTS = (("F","B"), ("G","F"), ("G","H"), ("G","A"), ("H","A"), ("F","A"))
ARM = {v:k for k,v in SHORT.items()}
T95 = 2.3060041350333704

def check(ok, msg):
    if not ok:
        raise AssertionError(msg)

def read(p):
    return json.loads(p.read_text())

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()

def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()

def array_sha(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()

def write(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temp.replace(p)

def metric(y, logits):
    p = logits.argmax(1)
    recalls = [float((p[y == c] == c).mean()*100) for c in (0,1)]
    return dict(accuracy_percent=float((p == y).mean()*100),
                balanced_accuracy_percent=float(np.mean(recalls)), per_class_recall_percent=recalls)

def stats(v, delta=False):
    v = list(v); check(len(v) == 9, "Expected 9 subjects")
    m = statistics.mean(v); h = T95 * statistics.stdev(v) / 3
    r = dict(mean=m, ci_low=m-h, ci_high=m+h, n_subjects=9)
    if delta:
        r.update(positive=sum(x>1e-9 for x in v), tie=sum(abs(x)<=1e-9 for x in v), negative=sum(x< -1e-9 for x in v))
    return r

def wait():
    while True:
        p = ROOT/"queue.json"
        if p.exists():
            q = read(p)
            if q.get("failures"):
                raise RuntimeError("Queue failed, summary not produced")
            if q.get("complete") == q.get("total") == 81 and not q.get("active"):
                return
        time.sleep(30)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    if args.wait:
        wait()
    q = read(ROOT/"queue.json")
    check(q["complete"] == q["total"] == 81 and not q["failures"], "Incomplete queue")
    manifest_sha = sha(ROOT/"manifest.json")
    old_audit = read(OLD/"summary_audit.json")
    check(sha(OLD/"summary_input.json") == old_audit["summary_input_sha256"], "Original summary SHA mismatch")
    base = read(OLD/"summary_input.json")
    check(base["meta"]["scope"] == "inner_validation" and len(base["runs"]) == 2511, "Original summary scope")
    rows = list(base["runs"])
    old_b = {(r["teacher"],r["student"],r["subject"],r["seed"]):r for r in rows
             if r["arm"] == "B_global" and r["head"] == "main"}
    check(len(old_b) == 243, "Original B coverage")
    audit = dict(groups=0, prediction_heads=0, exact_teacher_window_hashes=0, max_window_abs_error=0.,
                 max_window_mean_error=0., max_fold_error=0., max_fc_initial_error=0.,
                 max_initial_pooled_difference_by_student={s:0. for s in STUDENTS},
                 max_initial_native_mean_error_by_student={s:0. for s in STUDENTS},
                 head_lr_by_student={s:[] for s in STUDENTS},
                 b_receiver_identity_checks=0, fc_initial_pair_checks=0)
    for subject in SUBJECTS:
        for seed in SEEDS:
            for teacher in TEACHERS:
                combo = f"s{subject}_seed{seed}"
                p = ROOT/"runs"/"BNCI2014001"/combo/teacher
                oldp = OLD/"runs"/"BNCI2014001"/combo/teacher
                ev = read(p/"evaluation.json")
                ref = read(oldp/"evaluation.json")
                check(ev["scope"] == ref["scope"] == "inner_validation" and ev["manifest_sha256"] == manifest_sha
                      and (ev["teacher"], ev["subject"], ev["seed"]) == (teacher, subject, seed), "Group identity")
                check(read(p/"completion.json") == {n:sha(p/n) for n in ("evaluation.json","predictions.npz")},
                      "Group completion SHA")
                check(ev["artifact_sha256"] == sha(p/"predictions.npz") and
                      ev["original_run_evaluation_sha256"] == sha(oldp/"evaluation.json"), "Artifact SHA")
                check(ev["train_uid_sha256"] == ref["train_uid_sha256"] and
                      ev["val_uid_sha256"] == ref["val_uid_sha256"] and
                      ev["order_sha256"] == ref["order_sha256"], "Fold/order identity")
                tr = ev["teacher_replay"]
                check(tr["original_target_sha256"] == ref["teacher_targets_sha256"] and
                      tr["max_window_abs_error"] <= 1e-4 and tr["mean_window_abs_error"] <= 1e-6,
                      "Teacher replay mismatch")
                nativep = ROOT/"teacher_native_targets"/"BNCI2014001"/combo/teacher
                check(read(nativep/"completion.json") == {n:sha(nativep/n) for n in ("evaluation.json","native_logits.npz")},
                      "Native target completion SHA")
                with np.load(nativep/"native_logits.npz", allow_pickle=False) as nz:
                    check(array_sha(nz["native_logits"]) == tr["native_array_sha256"], "Native target array SHA")
                audit["exact_teacher_window_hashes"] += int(tr["exact_window_hash"])
                audit["max_window_abs_error"] = max(audit["max_window_abs_error"], tr["max_window_abs_error"])
                audit["max_window_mean_error"] = max(audit["max_window_mean_error"], tr["mean_window_abs_error"])
                with np.load(p/"predictions.npz", allow_pickle=False) as z, np.load(oldp/"predictions.npz", allow_pickle=False) as oz:
                    y = z["y"].astype(int)
                    check(y.shape == (14,) and np.array_equal(y, oz["y"]) and
                          np.array_equal(z["uids"], oz["uids"]) and z["uids"].astype(str).tolist() == ref["val_uids"],
                          "Prediction validation rows differ")
                    for student in STUDENTS:
                        b = ref["students"][student]["arms"]["B_global"]
                        arms = ev["students"][student]
                        check(arms["G_global_fc"]["trace"]["head_init"] == arms["H_direct_fc"]["trace"]["head_init"],
                              "G/H initial FC mismatch")
                        audit["fc_initial_pair_checks"] += 1
                        for arm in NEW:
                            a, t = arms[arm], arms[arm]["trace"]
                            for key in ("initial_model_sha256","train_sha","val_sha","stream_end","updates","optimizer","head_lr"):
                                check(t[key] == b[key], "B trace mismatch: " + key)
                            check(t["temporal_init_sha256"] == b["head_init"], "Temporal head initialization mismatch")
                            audit["b_receiver_identity_checks"] += 1
                            audit["max_fold_error"] = max(audit["max_fold_error"], t["max_abs_fold_error"])
                            if arm != "F_pooled":
                                audit["max_fc_initial_error"] = max(audit["max_fc_initial_error"], t["initial_native_mean_max_error"])
                                d = audit["max_initial_native_mean_error_by_student"]
                                d[student] = max(d[student], t["initial_native_mean_max_error"])
                                d = audit["max_initial_pooled_difference_by_student"]
                                d[student] = max(d[student], t["initial_four_pooled_mean_max_difference"])
                            if arm == "F_pooled" and t["head_lr"] not in audit["head_lr_by_student"][student]:
                                audit["head_lr_by_student"][student].append(t["head_lr"])
                            template = old_b[(teacher,student,subject,seed)]
                            for head in ("main","aux","fused"):
                                key = f"{student}_{arm}_{head}"
                                m = metric(y, z[key])
                                for k in METRICS:
                                    check(abs(m[k]-a["metrics"][head][k]) < 1e-5, "Metric mismatch")
                                identity = digest(dict(manifest=manifest_sha, teacher=teacher, student=student,
                                    subject=subject, seed=seed, arm=arm, head=head))
                                trace_ids = {k:t[k] for k in ("initial_model_sha256","train_sha","val_sha","head_init",
                                    "head_lr","stream_end","updates","optimizer","temporal_init_sha256","max_abs_fold_error")}
                                for k in ("initial_native_mean_max_error","initial_four_pooled_mean_max_difference",
                                          "folded_fc_init_sha256"):
                                    if k in t: trace_ids[k] = t[k]
                                trace_ids["teacher_replay"] = {k:tr[k] for k in ("original_target_sha256",
                                    "replay_target_sha256","exact_window_hash","max_window_abs_error",
                                    "mean_window_abs_error","native_array_sha256","source_target_file_sha256")}
                                rows.append(dict(dataset="BNCI2014001", scope="inner_validation", teacher=teacher,
                                    student=student, subject=subject, seed=seed, arm=arm, head=head, shared=False,
                                    **m, prediction_key=key, prediction_path=str(p/"predictions.npz"),
                                    prediction_sha256=ev["artifact_sha256"], uid_train_sha=template["uid_train_sha"],
                                    uid_val_sha=template["uid_val_sha"], train_n=29, val_n=14,
                                    class_counts=template["class_counts"], run_identity=identity, record_identity=identity,
                                    recipe_sha=manifest_sha, trace_ids=trace_ids, source_kind="trained_here", reuse=None))
                                audit["prediction_heads"] += 1
                audit["groups"] += 1
    check(len(rows) == 4698 and audit["groups"] == 81 and audit["prediction_heads"] == 2187, "Coverage")
    meta = dict(base["meta"])
    meta.update(schema_version="wcc_global_controls_summary_input_v1", artifact_root=str(ROOT),
                source_root="/home/lixinli/BigSmallCollab", original_summary_sha256=sha(OLD/"summary_input.json"),
                recipe_sha256=manifest_sha, summary_row_count=len(rows),
                aggregation="Seed mean within subject, equal nine teacher/student pairs within subject, Student t CI across nine subjects.")
    meta["arms"] = dict(meta["arms"], F_pooled="Global pooled logits KD", G_global_fc="Global target full-width FC KD",
                        H_direct_fc="Matched-gate native teacher logits full-width FC KD")
    coverage = dict(meta["coverage_by_arm_head"])
    for arm in NEW:
        for head in ("main","aux","fused"): coverage[f"{arm}:{head}"] = 243
    meta["coverage_by_arm_head"] = coverage
    write(ROOT/"summary_input.json", dict(meta=meta, runs=rows))
    audit.update(summary_input_sha256=sha(ROOT/"summary_input.json"), rows=len(rows), coverage_by_arm_head=coverage)
    write(ROOT/"summary_audit.json", audit)
    aggregate(rows, audit)
    print("summary complete", ROOT/"summary_input.json", "sha", audit["summary_input_sha256"], flush=True)

def aggregate(rows, audit):
    idx = {(r["teacher"],r["student"],r["subject"],r["seed"],r["arm"],r["head"]):r for r in rows}
    check(len(idx) == len(rows), "Duplicate summary rows")
    pairs = [(t,s) for t in TEACHERS for s in STUDENTS]
    def values(t,s,a,h,m):
        if a == "A_native": h = "main"
        t = "shared" if a in ("A_native","E_self") else t
        return [statistics.mean(idx[(t,s,u,z,a,h)][m] for z in SEEDS) for u in SUBJECTS]
    modes = {"main":ALL, "fused":ALL, "aux":ALL[1:]}
    means, deltas, vals = [], [], {}
    for head, arms in modes.items():
        for metric_name in METRICS:
            for arm in arms:
                for t,s in pairs:
                    v=values(t,s,arm,head,metric_name); vals[(head,metric_name,arm,t,s)] = v
                    means.append(dict(kind="pair_mean",teacher=t,student=s,head=head,metric=metric_name,arm=arm,**stats(v)))
                pooled=[statistics.mean(vals[(head,metric_name,arm,t,s)][i] for t,s in pairs) for i in range(9)]
                means.append(dict(kind="overall_mean",teacher="all",student="all",head=head,metric=metric_name,arm=arm,**stats(pooled)))
            for a,b in CONTRASTS:
                aa,bb=ARM[a],ARM[b]
                if head == "aux" and (aa=="A_native" or bb=="A_native"): continue
                ds=[]
                for t,s in pairs:
                    av,bv=vals[(head,metric_name,aa,t,s)],vals[(head,metric_name,bb,t,s)]
                    d=[x-y for x,y in zip(av,bv)]; ds.append(d)
                    deltas.append(dict(kind="pair_delta",teacher=t,student=s,head=head,metric=metric_name,
                                       contrast=f"{a}-{b}",**stats(d,True)))
                pooled=[statistics.mean(v[i] for v in ds) for i in range(9)]
                deltas.append(dict(kind="overall_delta",teacher="all",student="all",head=head,metric=metric_name,
                                   contrast=f"{a}-{b}",**stats(pooled,True)))
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT/"aggregate_summary.json", dict(scope="inner_validation", aggregation=
        "Mean seeds within subject and equal mean of nine pairs within subject; 95% Student t CI across nine subjects.",
        means=means, differences=deltas, audit=audit))
    fields=("kind","teacher","student","head","metric","arm","contrast","mean","ci_low","ci_high","n_subjects",
            "positive","tie","negative")
    with (OUT/"aggregate_summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(means+deltas)
    mi={(r["kind"],r["teacher"],r["student"],r["head"],r["metric"],r["arm"]):r for r in means}
    di={(r["kind"],r["teacher"],r["student"],r["head"],r["metric"],r["contrast"]):r for r in deltas}
    def ci(r, signs=False):
        s=f'{r["mean"]:.2f} [{r["ci_low"]:.2f}, {r["ci_high"]:.2f}]'
        return s+(f' ({r["positive"]}/{r["tie"]}/{r["negative"]})' if signs else "")
    def table(h,body):
        return ["| "+" | ".join(h)+" |","| "+" | ".join("---" for _ in h)+" |"]+[
            "| "+" | ".join(map(str,r))+" |" for r in body]+[""]
    md=["# BNCI2014001 全局蒸馏对照报告","",
        "校准内二分类，9名被试、3种子、3教师×3学生。各条件使用同一29/14划分。"
        "A/E按学生共享，B/C/D和F/G/H按师生组合训练。","",
        "## 统计口径","",
        "BA与Accuracy均为百分数，差值为百分点。先在被试内平均种子，再等权平均九个师生组合，"
        "最后对九名被试计算均值与双侧95% Student t区间（df=8）。括号为前者胜/平/负人数。"
        "A只有原生头，融合对照中使用原生输出。","",
        "## 方法","",
        "A 原生CE；B 全局目标逐窗KL；C 固定UID窗置换；D 对齐逐窗WCC；E 独立同结构供体WCC。"
        "F 使用B的门控加权目标，先平均学生四窗logits再计算一次KL。"
        "G 使用相同目标与试次门控质量，辅助头为原生分类器输入上的独立全宽FC。"
        "H 与G共享FC初始化和门控，仅将目标换成同期教师原生分类logits的T4分布。"
        "H的门控仍来自教师四窗。所有新臂保留主头CE，融合为主辅各0.5。","",
        "F的训练KD使用四窗池化logits均值，推理辅助分数沿用B的原长度时间均值。"
        "G/H的初始FC由原时间头折叠，等价对象是原长度均值；两种均值可能不同。"
        "教师按原训练轨迹重放，逐轮记录更新前原生输出，核对四窗缓存。","",
        "## 总体均值",""]
    for head,arms in modes.items():
        md += [f"### {head}",""]
        md += table(["组","BA % [95% CI]","Accuracy % [95% CI]"],
            [[SHORT[a]]+[ci(mi[("overall_mean","all","all",head,m,a)]) for m in METRICS] for a in arms])
    md += ["## 总体配对差",""]
    body=[]
    for head in modes:
        for a,b in CONTRASTS:
            if head=="aux" and "A" in (a,b): continue
            c=f"{a}-{b}"
            body.append([head,c]+[ci(di[("overall_delta","all","all",head,m,c)],True) for m in METRICS])
    md += table(["头","对比","BA Δ [95% CI] (+/=/−)","Accuracy Δ [95% CI] (+/=/−)"],body)
    md += ["## 各师生组合均值","","每格为 BA% / Accuracy%。完整区间见聚合CSV和JSON。",""]
    for head,arms in modes.items():
        md += [f"### {head}",""]
        body=[]
        for t,s in pairs:
            row=[NAMES[t],NAMES[s]]
            for a in arms:
                v=[mi[("pair_mean",t,s,head,m,a)]["mean"] for m in METRICS]
                row.append(f"{v[0]:.2f} / {v[1]:.2f}")
            body.append(row)
        md += table(["教师","学生"]+[SHORT[a] for a in arms],body)
    md += ["## 各师生组合配对差","","每格为均差 [95% CI]（胜/平/负）。",""]
    for head in modes:
        cs=[(a,b) for a,b in CONTRASTS if not (head=="aux" and "A" in (a,b))]
        for m in METRICS:
            md += [f"### {head} · {'BA' if m==METRICS[0] else 'Accuracy'}",""]
            body=[[NAMES[t],NAMES[s]]+[ci(di[("pair_delta",t,s,head,m,f"{a}-{b}")],True) for a,b in cs] for t,s in pairs]
            md += table(["教师","学生"]+[f"{a}-{b}" for a,b in cs],body)
    md += ["## 核验","",
        f"81组均完成，{audit['prediction_heads']}条新逐头指标由内验证NPZ复算。"
        f"教师四窗完全相同哈希 {audit['exact_teacher_window_hashes']}/81，"
        f"最大绝对误差 {audit['max_window_abs_error']:.4g}，最大均绝对误差 {audit['max_window_mean_error']:.4g}。"
        f"B接收者身份核验 {audit['b_receiver_identity_checks']} 次，G/H初始FC相同 "
        f"{audit['fc_initial_pair_checks']} 次。折叠最大误差 {audit['max_fold_error']:.4g}，"
        f"FC初始原长度均值等价误差最大 {audit['max_fc_initial_error']:.4g}。","",
        "FC与四窗池化均值的初始最大差异按学生分别为 " +
        "，".join(f"{NAMES[s]} {v:.4g}" for s,v in audit["max_initial_pooled_difference_by_student"].items()) + "。","",
        "FC与原长度均值的初始最大误差按学生分别为 " +
        "，".join(f"{NAMES[s]} {v:.4g}" for s,v in audit["max_initial_native_mean_error_by_student"].items()) + "。"
        "G−F同时改变辅助头容量与时间读出，尤其非整除时间长度的四窗池化可改变初始输出，因此不能将差异单独归于容量。"
        "各臂使用与B相同的头学习率，按学生记录于审计JSON。","",
        "逐头输入和来源位于 "+str(ROOT/"summary_input.json")+"，审计位于同目录 summary_audit.json。"
        "本报告仅使用校准内训练目标与14条内验证预测。",""]
    (OUT/"report.md").write_text("\n".join(md))

if __name__ == "__main__":
    main()
