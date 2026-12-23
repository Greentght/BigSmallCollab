"""Analyze PerWin tuning on calibration-only predictions, with subject-held-out selection."""
from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev
import numpy as np
from scipy.stats import t
from experiments.storage import RESULTS_ROOT, REPORTS_ROOT, require_report_output

ROOT = RESULTS_ROOT / "bidir/wcc_perwin_tune_inner_v1"
REPORT = REPORTS_ROOT / "wcc_perwin_tune_inner_v1"
COUNTS = {"BNCI2014001": 9, "BNCI2014008": 8, "BNCI2014009": 10}
SEEDS = (666, 667, 668)
FACTORS = (0.25, 1.0, 5.0)
KDS = (0.25, 0.5)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
BASE = (1.0, 0.5, 0.5)
GRID = [(f, k, a) for f in FACTORS for k in KDS for a in ALPHAS]
MODES = {
    "original": [BASE],
    "fusion_only": [c for c in GRID if c[:2] == BASE[:2]],
    "training_only": [c for c in GRID if c[2] == BASE[2]],
    "joint": GRID,
    "fusion_nonzero": [c for c in GRID if c[:2] == BASE[:2] and c[2] > 0],
    "joint_nonzero": [c for c in GRID if c[2] > 0],
}

def tag_num(x):
    return f"{x:g}".replace(".", "p")

def tag(c):
    return f"f{tag_num(c[0])}_kd{tag_num(c[1])}"

def priority(c):
    # Prefer the exact original, then fewer changed parameters, then smaller
    # total standardized displacement, then a fixed lexicographic order.
    f, k, a = c
    return (sum(x != y for x, y in zip(c, BASE)),
            abs(math.log(f)) + abs(math.log(k / .5)) + abs(a - .5),
            abs(math.log(f)), abs(math.log(k / .5)), abs(a - .5), f, k, a)

def choose(candidates, scores):
    best = max(scores[c] for c in candidates)
    # Scores differing only by floating point summation are tied.
    return min((c for c in candidates if abs(scores[c] - best) <= 1e-10), key=priority)

def ba(y, logits):
    if logits.ndim != 2 or len(logits) != len(y) or not np.isfinite(logits).all():
        raise ValueError("invalid logits")
    pred = logits.argmax(axis=1)
    return 100.0 * mean(float(np.mean(pred[y == k] == k)) for k in np.unique(y))

def interval(v):
    m = mean(v)
    if len(v) < 2:
        return m, None, None
    h = float(t.ppf(.975, len(v)-1) * stdev(v) / math.sqrt(len(v)))
    return m, m-h, m+h

def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def read_json(path):
    return json.loads(path.read_text())

def load(only=None):
    manifest = read_json(ROOT / "manifest.json")
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    expected_jobs = [[d, s, z] for d, n in COUNTS.items() for s in range(1, n+1) for z in SEEDS]
    if manifest["jobs"] != expected_jobs or manifest["scope"] != "calibration_inner_only":
        raise ValueError("unexpected manifest scope or jobs")
    if manifest["grid"] != [[f, k] for f in FACTORS for k in KDS] or manifest["alpha"] != list(ALPHAS):
        raise ValueError("grid differs from prespecified plan")
    if manifest["code_sha"] != hashlib.sha256(Path("experiments/bidir/wcc_perwin_tune.py").read_bytes()).hexdigest():
        raise ValueError("training code changed since freezing")
    values, references, audit = {}, {}, []
    for ds, count in COUNTS.items():
        values[ds], references[ds] = {}, {}
        for sub in range(1, count+1):
            for seed in SEEDS:
                if only is not None and (ds, sub, seed) not in only:
                    continue
                d = ROOT / "runs" / ds / f"s{sub}_seed{seed}"
                for filename in ("predictions.npz", "evaluation.json", "completion.json"):
                    if not (d / filename).is_file():
                        raise ValueError(f"missing {d / filename}")
                ev, done = read_json(d / "evaluation.json"), read_json(d / "completion.json")
                if ev.get("job") != [ds, sub, seed] or ev.get("manifest") != digest:
                    raise ValueError(f"job or manifest mismatch {d}")
                hashes = {k: hashlib.sha256((d / k).read_bytes()).hexdigest()
                          for k in ("evaluation.json", "predictions.npz")}
                if hashes != done:
                    raise ValueError(f"completion hash mismatch {d}")
                if (ev["cpu_threads"], ev["interop_threads"], ev["loader_workers"]) != (1, 1, 0):
                    raise ValueError(f"resource protocol mismatch {d}")
                if ev["base_head_mult"] != manifest["base"][ds]:
                    raise ValueError(f"head multiplier mismatch {d}")
                native = ev["student"]["native"]
                traces = ev["student"]["candidates"]
                expected_tags = {tag((f,k,0)) for f in FACTORS for k in KDS}
                if set(traces) != expected_tags:
                    raise ValueError(f"missing candidate traces {d}")
                if len({v["head_init"] for v in traces.values()}) != 1:
                    raise ValueError(f"head initialization mismatch {d}")
                for f in FACTORS:
                    for k in KDS:
                        tr = traces[tag((f,k,0))]
                        expected_lr = ev["entry"]["student"]["lr"] * ev["base_head_mult"] * f
                        if (tr["stream_end"] != native["stream_end"] or tr["updates"] != native["updates"]
                            or not math.isclose(tr["head_lr"], expected_lr, rel_tol=1e-10)
                            or not 0 <= tr["max_abs_fold_error"] < 1e-4):
                            raise ValueError(f"candidate protocol mismatch {d} {f} {k}")
                with np.load(d / "predictions.npz", allow_pickle=False) as z:
                    y, uids = np.asarray(z["y"], dtype=np.int64), z["uids"].astype(str)
                    if y.ndim != 1 or len(y) != len(uids) or len(set(uids)) != len(uids) or len(np.unique(y)) < 2:
                        raise ValueError(f"invalid labels/uids {d}")
                    if ev.get("val") != uids.tolist():
                        raise ValueError(f"validation UID mismatch {d}")
                    if set(ev.get("train", [])) & set(uids.tolist()):
                        raise ValueError(f"train/validation overlap {d}")
                    refs = {k: ba(y, np.asarray(z[k])) for k in ("teacher", "native")}
                    scores = {}
                    for c in GRID:
                        main, aux = (np.asarray(z[f"{tag(c)}_{part}"]) for part in ("main", "aux"))
                        if main.shape != aux.shape:
                            raise ValueError(f"head shape mismatch {d} {c}")
                        scores[c] = ba(y, (1-c[2])*main + c[2]*aux)
                values[ds][sub, seed] = scores
                references[ds][sub, seed] = refs
                audit.append(dict(dataset=ds, subject=sub, seed=seed, n_val=len(y),
                                  manifest=digest, source=ev["source"], orders_sha=ev["orders_sha"],
                                  evaluation_sha256=hashes["evaluation.json"],
                                  prediction_sha256=hashes["predictions.npz"],
                                  max_fold_error=max(t["max_abs_fold_error"] for t in traces.values())))
    return manifest, values, references, audit

def select_folds(avg, subjects, grid):
    return {s: choose(grid, {c: mean(avg[j][c] for j in subjects if j != s) for c in grid})
            for s in subjects}

def run(dataset=None):
    active = {dataset: COUNTS[dataset]} if dataset else COUNTS
    only = {(ds, sub, seed) for ds, n in active.items() for sub in range(1, n+1) for seed in SEEDS}
    manifest, values, refs, audit = load(only=only)
    output = REPORT / ("partial_" + dataset) if dataset else REPORT
    output.mkdir(parents=True, exist_ok=True)
    require_report_output(output / "report.md")
    seed_rows, subject_rows, contrasts, final_rows, fold_rows, grid_rows = [], [], [], [], [], []
    lines = ["# NeuroGPT → IFNet 独立四窗 W 校准内选参", "",
             "每个被试的三个种子先平均平衡准确率（各类别召回率均值），再等权平均被试。每折仅用其他被试的校准内验证分数选参。模型各自在本被试训练子集训练，外测未使用。alpha 为独立四窗辅助头的 logits 权重，融合为 (1−alpha)×主头 + alpha×辅助头。原版 alpha=0.5。", "",
             "平手依次优先原始参数、改动项更少、距原值的标准化距离更小，最后按固定数值顺序。区间为被试配对差的描述性双侧 95% t 区间，未校正多重比较。留一折共享选参数据，区间不代表独立外测置信区间。", "",
             "## 留一被试结果", "",
             "| 数据集 | 方法 | BA (%) | 相对原版 Δ pp [95%区间] | 正/平/负 |",
             "|---|---|---:|---:|---:|"]
    if dataset:
        lines.insert(2, f"本报告仅覆盖 {dataset} 的完整三种子结果，其余数据集尚未纳入。")
    for ds, n in active.items():
        ss = range(1, n+1)
        avg = {s: {c: mean(values[ds][s, z][c] for z in SEEDS) for c in GRID} for s in ss}
        selected = {}
        for mode, grid in MODES.items():
            selected[mode] = select_folds(avg, ss, grid)
            for s in ss:
                train_scores = {c: mean(avg[j][c] for j in ss if j != s) for c in grid}
                c = selected[mode][s]
                fold_rows.append(dict(dataset=ds, heldout_subject=s, method=mode,
                                      factor=c[0], kd=c[1], alpha=c[2], selection_ba=train_scores[c],
                                      heldout_ba=avg[s][c]))
        method_scores = {mode: {s: avg[s][selected[mode][s]] for s in ss} for mode in MODES}
        for mode in ("joint", "joint_nonzero", "fusion_only", "training_only"):
            method_scores[mode + "_main"] = {
                s: avg[s][(selected[mode][s][0], selected[mode][s][1], 0.0)] for s in ss
            }
        method_scores["matched_native_ce"] = {s: mean(refs[ds][s,z]["native"] for z in SEEDS) for s in ss}
        method_scores["teacher"] = {s: mean(refs[ds][s,z]["teacher"] for z in SEEDS) for s in ss}
        for mode, bysub in method_scores.items():
            delta = [bysub[s]-method_scores["original"][s] for s in ss]
            m, lo, hi = interval(delta)
            pos = sum(x > 1e-10 for x in delta)
            neg = sum(x < -1e-10 for x in delta)
            lines.append(f"| {ds} | {mode} | {mean(bysub.values()):.2f} | {m:.2f} [{lo:.2f}, {hi:.2f}] | {pos}/{n-pos-neg}/{neg} |")
            contrasts.append(dict(dataset=ds, method=mode, reference="original", n=n,
                                  ba=mean(bysub.values()), delta=m, ci_low=lo, ci_high=hi,
                                  positive=pos, flat=n-pos-neg, negative=neg))
            for s in ss:
                subject_rows.append(dict(dataset=ds, subject=s, method=mode, ba=bysub[s],
                                         delta_original=bysub[s]-method_scores["original"][s]))
                for z in SEEDS:
                    if mode in MODES:
                        c = selected[mode][s]
                        score = values[ds][s,z][c]
                    elif mode.endswith("_main"):
                        picked = selected[mode[:-5]][s]
                        c = (picked[0], picked[1], 0.0)
                        score = values[ds][s,z][c]
                    else:
                        c = ("", "", "")
                        score = refs[ds][s,z]["native" if mode == "matched_native_ce" else mode]
                    seed_rows.append(dict(dataset=ds, subject=s, seed=z, method=mode,
                                          factor=c[0], kd=c[1], alpha=c[2], ba=score,
                                          delta_original=score-values[ds][s,z][BASE]))
        for s in ss:
            for z in SEEDS:
                for c in GRID:
                    grid_rows.append(dict(dataset=ds, subject=s, seed=z, factor=c[0],
                                          kd=c[1], alpha=c[2], ba=values[ds][s,z][c]))
        for first, second in (("joint", "joint_main"), ("joint_nonzero", "joint_nonzero_main"),
                              ("fusion_only", "fusion_only_main"), ("training_only", "training_only_main"),
                              ("joint_nonzero", "joint"), ("joint_nonzero", "matched_native_ce"),
                              ("joint_nonzero", "training_only"), ("joint", "matched_native_ce")):
            delta = [method_scores[first][s]-method_scores[second][s] for s in ss]
            m, lo, hi = interval(delta)
            pos = sum(x > 1e-10 for x in delta); neg = sum(x < -1e-10 for x in delta)
            contrasts.append(dict(dataset=ds, method=first, reference=second, n=n,
                                  ba=mean(method_scores[first].values()), delta=m, ci_low=lo, ci_high=hi,
                                  positive=pos, flat=n-pos-neg, negative=neg))
        all_scores = {c: mean(avg[s][c] for s in ss) for c in GRID}
        for mode, grid in MODES.items():
            c = choose(grid, all_scores)
            final_rows.append(dict(dataset=ds, method=mode, factor=c[0],
                                   head_lr_multiplier=c[0]*{"BNCI2014001":1,"BNCI2014008":1,"BNCI2014009":5}[ds],
                                   kd=c[1], alpha=c[2], fitted_ba=all_scores[c]))
    lines += ["", "## 配对对照", "",
              "main 对照使用该折所选训练参数的主头，排除推理时辅助头的贡献。", "",
              "| 数据集 | 方法 − 对照 | Δ pp [95%区间] | 正/平/负 |",
              "|---|---|---:|---:|"]
    for r in contrasts:
        if r["reference"] != "original":
            lines.append(f"| {r['dataset']} | {r['method']} − {r['reference']} | {r['delta']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}] | {r['positive']}/{r['flat']}/{r['negative']} |")
    lines += ["", "## 全部校准内验证被试拟合的候选", "",
              "以下为部署候选的拟合分数，不能作为独立验证性能。factor 相对原头学习率倍率。", "",
              "| 数据集 | 方法 | factor | 相对骨干头学习率倍率 | KD | alpha | 拟合 BA (%) |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for r in final_rows:
        lines.append(f"| {r['dataset']} | {r['method']} | {r['factor']:g} | {r['head_lr_multiplier']:g} | {r['kd']:g} | {r['alpha']:g} | {r['fitted_ba']:.2f} |")
    lines += ["", "## 解释与限制", "",
              "joint_nonzero 排除 alpha=0，用于评估独立 W 参与推理的候选；alpha=0 只保留主头。即使联合选参有收益，也不能据此认定独立 W 有推理收益。matched_native_ce 为同一初始化、批次顺序、随机流和优化器配置下的原生 CE 对照，已核验随机流终态与更新次数。teacher 为本轮教师。历史 CE 未混入。逐被试、逐种子、配对对照与每折选参见同目录 CSV。"]
    lookup = {(r["dataset"], r["subject"], r["seed"], r["method"]): r["ba"] for r in seed_rows}
    paired_subjects, paired_seeds, frequencies = [], [], []
    for r in contrasts:
        ds, first, second = r["dataset"], r["method"], r["reference"]
        for sub in range(1, active[ds]+1):
            d = mean(lookup[ds,sub,z,first]-lookup[ds,sub,z,second] for z in SEEDS)
            paired_subjects.append(dict(dataset=ds, subject=sub, method=first, reference=second, delta_pp=d))
        for z in SEEDS:
            d = mean(lookup[ds,sub,z,first]-lookup[ds,sub,z,second] for sub in range(1,active[ds]+1))
            paired_seeds.append(dict(dataset=ds, seed=z, method=first, reference=second, delta_pp=d))
    seed_summary = []
    for ds, n in active.items():
        methods = sorted({r["method"] for r in seed_rows if r["dataset"] == ds})
        for z in SEEDS:
            for mode in methods:
                v = mean(lookup[ds,sub,z,mode] for sub in range(1,n+1))
                ce = mean(lookup[ds,sub,z,"matched_native_ce"] for sub in range(1,n+1))
                seed_summary.append(dict(dataset=ds, seed=z, method=mode, ba=v, delta_matched_ce=v-ce))
    for ds in active:
        for mode in MODES:
            rows = [r for r in fold_rows if r["dataset"] == ds and r["method"] == mode]
            for c in GRID:
                count = sum((r["factor"],r["kd"],r["alpha"]) == c for r in rows)
                if count:
                    frequencies.append(dict(dataset=ds, method=mode, factor=c[0], kd=c[1],
                                            alpha=c[2], folds=count))
    lines += ["", "## 留一选参频数", "",
              "各折选中的参数频数见 selection_frequencies.csv。alpha=0 时只使用主头，alpha=1 时只使用独立四窗辅助头。逐被试配对差见 paired_subjects.csv，各种子等权被试平均差见 paired_seeds.csv。"]
    lines += ["", "## 联合选参各种子结果", "",
              "| 数据集 | 种子 | 方法 | BA (%) | 相对匹配 CE Δ pp |",
              "|---|---:|---|---:|---:|"]
    for r in seed_summary:
        if r["method"] in ("joint", "joint_nonzero"):
            lines.append(f"| {r['dataset']} | {r['seed']} | {r['method']} | {r['ba']:.2f} | {r['delta_matched_ce']:.2f} |")
    lines += ["", "## 联合选参各折参数频数", "",
              "| 数据集 | 方法 | factor | KD | alpha | 折数 |",
              "|---|---|---:|---:|---:|---:|"]
    for r in frequencies:
        if r["method"] in ("joint", "joint_nonzero"):
            lines.append(f"| {r['dataset']} | {r['method']} | {r['factor']:g} | {r['kd']:g} | {r['alpha']:g} | {r['folds']} |")
    for name, rows in (("seed_summary.csv", seed_summary), ("paired_subjects.csv", paired_subjects), ("paired_seeds.csv", paired_seeds),
                       ("selection_frequencies.csv", frequencies), ("seed_metrics.csv", seed_rows), ("subject_metrics.csv", subject_rows),
                       ("paired_contrasts.csv", contrasts), ("selection_folds.csv", fold_rows),
                       ("final_candidates.csv", final_rows), ("grid_seed_metrics.csv", grid_rows), ("source_audit.csv", audit)):
        write_csv(output / name, rows)
    (output / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(f"Wrote {output} with {len(audit)} verified jobs", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-completed", action="store_true")
    parser.add_argument("--dataset", choices=COUNTS)
    args = parser.parse_args()
    if args.audit_completed:
        jobs = {(ds, sub, seed) for ds, n in COUNTS.items() for sub in range(1, n+1) for seed in SEEDS
                if (ROOT / "runs" / ds / f"s{sub}_seed{seed}" / "completion.json").exists()}
        print(f"Verified {len(load(only=jobs)[-1])} completed jobs", flush=True)
    else:
        run(args.dataset)

