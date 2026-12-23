"""Matched outer-test report for P300 single-window WCC."""
from experiments.bidir import p300_wcc_balanced_protocol as p
from experiments.bidir import p300_ssvep_wcc_v4_protocol as old
from experiments.storage import REPORTS_ROOT, require_report_output
import argparse
import csv
import numpy as np
from scipy.stats import t

def extra(y, z):
    result=p.metrics(y,z)
    pred=z.argmax(1)
    result["target_recall"]=float(100*np.mean(pred[y==0]==0))
    result["nontarget_recall"]=float(100*np.mean(pred[y==1]==1))
    return result

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-complete", action="store_true")
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()
    frozen = p.read(p.ROOT / "frozen.json")
    ref = old.read(old.ROOT / "frozen.json")
    rows = []
    for spec in ([dict(dataset="BNCI2014008", subject=1, seed=666)] if args.preflight_only else p.groups()):
        ds, subject, seed = (spec[k] for k in ("dataset", "subject", "seed"))
        if frozen["sources"][ds]["manifest_sha256"] != ref["sources"][ds]["manifest_sha256"]:
            raise ValueError("Source mismatch")
        key = f"{ds}:{subject}"
        if frozen["splits"][key] != ref["splits"][key]:
            raise ValueError("Split mismatch")
        for teacher in p.TEACHERS:
            for student in p.STUDENTS:
                paths = [
                    old.run_folder(spec, student, "student_ce"),
                    p.run_folder(spec, student, p.ARMS[0], teacher),
                    p.run_folder(spec, student, p.ARMS[1], teacher),
                ]
                results = [
                    old.validate_run(paths[0], ref, spec, student, "student_ce"),
                    p.validate_run(paths[1], frozen, spec, student, p.ARMS[0], teacher),
                    p.validate_run(paths[2], frozen, spec, student, p.ARMS[1], teacher),
                ]
                if not all(results):
                    if args.require_complete:
                        raise ValueError(f"Incomplete {spec} {teacher} {student}")
                    continue
                from experiments.bidir.p300_wcc_balanced_audit import verify_pair
                verify_pair(p, spec, frozen, teacher, student, results[2]["teacher_target_cache_sha256"])
                if len({r["initial_model_sha256"] for r in results}) != 1:
                    raise ValueError("Student initialization mismatch")
                with np.load(paths[0] / "predictions.npz") as a, np.load(paths[1] / "predictions.npz") as b, np.load(paths[2] / "predictions.npz") as c:
                    if not all(np.array_equal(a[k], v[k]) for v in (b,c) for k in ("uids","y")):
                        raise ValueError("Trial or label mismatch")
                    head_metrics = {}
                    for label,z in (("unweighted",b),("balanced",c)):
                        head_metrics[label+"_main"]=extra(z["y"],z["native_logits"])
                        head_metrics[label+"_aux"]=extra(z["y"],z["aux_logits"])
                    results[0]["metrics"]=extra(a["y"],a["logits"])
                    results[1]["metrics"]=extra(b["y"],b["logits"])
                    results[2]["metrics"]=extra(c["y"],c["logits"])
                    weights=results[2]["kd_class_weights"]
                for metric in ("balanced_accuracy", "accuracy", "auroc", "target_recall", "nontarget_recall"):
                    ce, four, one = (r["metrics"][metric] for r in results)
                    rows.append(dict(dataset=ds, teacher=teacher, student=student, subject=subject, seed=seed,
                                     metric=metric, ce=ce, unweighted=four, balanced=one,
                                     delta_vs_ce=one-ce, delta_vs_unweighted=one-four,
                                     class_weight_0=weights[0],class_weight_1=weights[1],
                                     **{k:v[metric] for k,v in head_metrics.items()}))
    if args.preflight_only and len(rows) != 20:
        raise ValueError("Preflight requires four verified pairs and five metrics")
    out = require_report_output(REPORTS_ROOT / ("p300_wcc_balanced_v1/preflight/report.md" if args.preflight_only else "p300_wcc_balanced_v1/report.md")).parent
    out.mkdir(parents=True, exist_ok=True)
    if rows:
        with (out / "folds.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    summary = []
    for ds in p.DATASETS:
        for teacher in p.TEACHERS:
            for student in p.STUDENTS:
                for metric in ("balanced_accuracy","accuracy","auroc","target_recall","nontarget_recall"):
                    group = [r for r in rows if (r["dataset"],r["teacher"],r["student"],r["metric"]) == (ds,teacher,student,metric)]
                    if len(group) != p.DATASETS[ds]*len(p.SEEDS):
                        continue
                    entry = dict(dataset=ds, teacher=teacher, student=student, metric=metric)
                    for field in ("ce","unweighted","balanced","delta_vs_ce","delta_vs_unweighted","unweighted_main","unweighted_aux","balanced_main","balanced_aux","class_weight_0","class_weight_1"):
                        subject_means = np.array([np.mean([r[field] for r in group if r["subject"] == s])
                                                  for s in range(1,p.DATASETS[ds]+1)])
                        entry[field] = float(subject_means.mean())
                        if field.startswith("delta"):
                            half = float(t.ppf(.975,len(subject_means)-1)*subject_means.std(ddof=1)/np.sqrt(len(subject_means)))
                            entry[field+"_ci95"] = [entry[field]-half,entry[field]+half]
                            entry[field+"_wins"] = int(np.sum(subject_means > 1e-10))
                            entry[field+"_ties"] = int(np.sum(np.abs(subject_means) <= 1e-10))
                            entry[field+"_losses"] = int(np.sum(subject_means < -1e-10))
                            entry[field+"_seed_means"] = [float(np.mean([r[field] for r in group if r["seed"] == z])) for z in p.SEEDS]
                    summary.append(entry)
    p.write(out / "summary.json", dict(complete_cells=len(summary)//5, expected_cells=8, metrics=summary))
    lines = ["# P300 类别平衡单窗 WCC 外测", "", "单位为百分比，差值为百分点。按被试与种子等权，配对区间先在被试内平均种子，使用双侧未校正 t 区间。", "",
             "| 数据集 | 教师 | 学生 | 指标 | 独训 | 同源未加权单窗 | 加权单窗 | 加权−未加权 | 加权−独训 |",
             "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for r in summary:
        lines.append(f"| {r['dataset']} | {r['teacher']} | {r['student']} | {r['metric']} | {r['ce']:.2f} | {r['unweighted']:.2f} | {r['balanced']:.2f} | {r['delta_vs_unweighted']:+.2f} | {r['delta_vs_ce']:+.2f} |")
    lines += ["", f"已完成 {len(summary)//5}/8 组。置信区间及各种子差值见 summary.json。", "两种单窗使用本轮同一教师轨迹。历史单窗保留在原目录，单独复核，不计入本表差值。校准训练与外测分离，未使用外测选择参数。"]
    print(f"Verified {len(rows)} metric folds and {len(summary)//5} complete cells", flush=True)
    (out / "report.md").write_text("\n".join(lines)+"\n")

if __name__ == "__main__":
    main()
