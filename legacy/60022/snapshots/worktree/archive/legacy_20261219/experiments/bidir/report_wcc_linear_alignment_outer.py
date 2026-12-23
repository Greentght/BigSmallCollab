"""Audit and aggregate the frozen outer-test WCC Linear predictions."""
import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from experiments.bidir import wcc_linear_alignment_outer as outer

DISPLAY = outer.METHODS
METHOD_ORDER = {DISPLAY["teacher"]: 0, DISPLAY["only_student_ce"]: 1,
                DISPLAY["A"]: 2, DISPLAY["B"]: 3, DISPLAY["C"]: 4}
NUMERIC = (
    "main_ba_pct", "aux_ba_pct", "fusion_loo_ba_pct", "fusion_0p5_ba_pct",
    "accuracy_main_pct", "accuracy_fusion_loo_pct", "accuracy_fusion_0p5_pct",
    "delta_main_vs_only_student_ce_pp",
    "delta_fusion_loo_vs_only_student_ce_pp",
    "delta_fusion_0p5_vs_only_student_ce_pp",
)


def pct_metrics(y, logits):
    prediction = np.asarray(logits).argmax(axis=1)
    return (100.0 * float(balanced_accuracy_score(y, prediction)),
            100.0 * float(accuracy_score(y, prediction)))


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def t_interval(values):
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    mean = float(values.mean()) if n else float("nan")
    if n < 2:
        return mean, float("nan"), float("nan")
    critical = float(student_t.ppf(0.975, n - 1))
    half = critical * float(values.std(ddof=1) / math.sqrt(n))
    return mean, mean - half, mean + half


def alpha_counts(rows, key):
    counts = Counter(float(row[key]) for row in rows if row.get(key) not in (None, ""))
    return ", ".join(f"{value:g}×{counts[value]}" for value in sorted(counts))


def metric_rows(dataset_filter=None):
    manifest = outer.inner.read(outer.ROOT / "manifest.json")
    identity = outer.inner.f.digest(manifest)
    rows = []
    for job in outer.jobs():
        if dataset_filter and job[0] != dataset_filter:
            continue
        if not outer.valid(job, identity):
            continue
        record = outer.inner.read(outer.folder(job) / "evaluation.json")
        with np.load(outer.folder(job) / "predictions.npz", allow_pickle=False) as data:
            y = data["y"].copy()
            uids = data["uids"].astype(str).copy()
            if outer.inner.f.digest(uids.tolist()) != record["test_uid_sha"]:
                raise ValueError(f"Test UID provenance mismatch in {job}")
            if y.shape != (record["n_test"],):
                raise ValueError(f"Test label count mismatch in {job}")
            base_logits = data["only_student_ce_main"].copy()
            base_ba, base_acc = pct_metrics(y, base_logits)
            common = dict(dataset=job[0], subject=job[1], seed=job[2],
                          n_calibration=record["n_calibration"], n_test=record["n_test"])
            teacher_ba, teacher_acc = pct_metrics(y, data["teacher_main"])
            rows.append(dict(
                **common, method=DISPLAY["teacher"], alpha_loo=None, alpha_uniform_0p5=None,
                main_ba_pct=teacher_ba, aux_ba_pct=None, fusion_loo_ba_pct=None,
                fusion_0p5_ba_pct=None, accuracy_main_pct=teacher_acc,
                accuracy_fusion_loo_pct=None, accuracy_fusion_0p5_pct=None,
                delta_main_vs_only_student_ce_pp=None,
                delta_fusion_loo_vs_only_student_ce_pp=None,
                delta_fusion_0p5_vs_only_student_ce_pp=None,
            ))
            rows.append(dict(
                **common, method=DISPLAY["only_student_ce"], alpha_loo=None,
                alpha_uniform_0p5=None, main_ba_pct=base_ba, aux_ba_pct=None,
                fusion_loo_ba_pct=None, fusion_0p5_ba_pct=None,
                accuracy_main_pct=base_acc, accuracy_fusion_loo_pct=None,
                accuracy_fusion_0p5_pct=None, delta_main_vs_only_student_ce_pp=0.0,
                delta_fusion_loo_vs_only_student_ce_pp=None,
                delta_fusion_0p5_vs_only_student_ce_pp=None,
            ))
            for arm in outer.ARMS:
                main = data[arm + "_main"].copy()
                aux = data[arm + "_aux"].copy()
                alpha = outer.alpha_for(job[0], job[1], arm)
                fused_loo = (1.0 - alpha) * main + alpha * aux
                fused_half = 0.5 * main + 0.5 * aux
                main_ba, main_acc = pct_metrics(y, main)
                aux_ba, _ = pct_metrics(y, aux)
                loo_ba, loo_acc = pct_metrics(y, fused_loo)
                half_ba, half_acc = pct_metrics(y, fused_half)
                rows.append(dict(
                    **common, method=DISPLAY[arm], alpha_loo=alpha,
                    alpha_uniform_0p5=0.5, main_ba_pct=main_ba, aux_ba_pct=aux_ba,
                    fusion_loo_ba_pct=loo_ba, fusion_0p5_ba_pct=half_ba,
                    accuracy_main_pct=main_acc, accuracy_fusion_loo_pct=loo_acc,
                    accuracy_fusion_0p5_pct=half_acc,
                    delta_main_vs_only_student_ce_pp=main_ba - base_ba,
                    delta_fusion_loo_vs_only_student_ce_pp=loo_ba - base_ba,
                    delta_fusion_0p5_vs_only_student_ce_pp=half_ba - base_ba,
                ))
    rows.sort(key=lambda r: (outer.DATASETS.index(r["dataset"]), r["subject"], r["seed"],
                             METHOD_ORDER[r["method"]]))
    return rows


def aggregate(rows):
    by_subject = defaultdict(list)
    for row in rows:
        by_subject[(row["dataset"], row["subject"], row["method"])].append(row)
    subject_rows = []
    for (dataset, subject, method), group in sorted(
            by_subject.items(), key=lambda item: (outer.DATASETS.index(item[0][0]),
                                                   item[0][1], METHOD_ORDER[item[0][2]])):
        seeds = {int(row["seed"]) for row in group}
        result = dict(dataset=dataset, subject=subject, method=method,
                      n_seeds=len(group), seeds=",".join(map(str, sorted(seeds))),
                      alpha_loo=group[0].get("alpha_loo"),
                      alpha_uniform_0p5=group[0].get("alpha_uniform_0p5"))
        for field in NUMERIC:
            values = [float(row[field]) for row in group if row.get(field) not in (None, "")]
            result[field] = float(np.mean(values)) if values else None
        subject_rows.append(result)

    by_dataset_method = defaultdict(list)
    for row in subject_rows:
        by_dataset_method[(row["dataset"], row["method"])].append(row)
    summary = []
    for (dataset, method), group in sorted(
            by_dataset_method.items(), key=lambda item: (outer.DATASETS.index(item[0][0]),
                                                          METHOD_ORDER[item[0][1]])):
        result = dict(dataset=dataset, method=method,
                      expected_subjects=outer.COUNTS[dataset],
                      observed_subjects=len(group), seeds=",".join(map(str, outer.SEEDS)),
                      alpha_loo_distribution=alpha_counts(group, "alpha_loo"))
        for field in NUMERIC:
            values = [float(row[field]) for row in group if row.get(field) not in (None, "")]
            result[field] = float(np.mean(values)) if values else None
        summary.append(result)

    by_seed = defaultdict(list)
    for row in rows:
        by_seed[(row["dataset"], row["method"], int(row["seed"]))].append(row)
    seed_summary = []
    for (dataset, method, seed), group in sorted(
            by_seed.items(), key=lambda item: (outer.DATASETS.index(item[0][0]),
                                                item[0][2], METHOD_ORDER[item[0][1]])):
        result = dict(dataset=dataset, method=method, seed=seed,
                      observed_subjects=len({int(row["subject"]) for row in group}))
        for field in NUMERIC:
            values = [float(row[field]) for row in group if row.get(field) not in (None, "")]
            result[field] = float(np.mean(values)) if values else None
        seed_summary.append(result)

    baseline = {(row["dataset"], int(row["subject"])): row for row in subject_rows
                if row["method"] == DISPLAY["only_student_ce"]}
    paired = []
    for dataset in outer.DATASETS:
        for arm in ("A", "B", "C"):
            method = DISPLAY[arm]
            arm_rows = {(int(row["subject"])): row for row in subject_rows
                        if row["dataset"] == dataset and row["method"] == method}
            for metric in ("main_ba_pct", "fusion_loo_ba_pct", "fusion_0p5_ba_pct"):
                diffs = []
                for subject in range(1, outer.COUNTS[dataset] + 1):
                    left = arm_rows.get(subject)
                    right = baseline.get((dataset, subject))
                    if left and right and left.get(metric) is not None:
                        diffs.append(float(left[metric]) - float(right["main_ba_pct"]))
                mean, low, high = t_interval(diffs)
                by_seed_diff = {}
                for seed in outer.SEEDS:
                    seed_diffs = []
                    for subject in range(1, outer.COUNTS[dataset] + 1):
                        method_row = next((row for row in rows if row["dataset"] == dataset
                                           and int(row["subject"]) == subject and int(row["seed"]) == seed
                                           and row["method"] == method), None)
                        baseline_row = next((row for row in rows if row["dataset"] == dataset
                                             and int(row["subject"]) == subject and int(row["seed"]) == seed
                                             and row["method"] == DISPLAY["only_student_ce"]), None)
                        if method_row and baseline_row and method_row.get(metric) is not None:
                            seed_diffs.append(float(method_row[metric]) -
                                              float(baseline_row["main_ba_pct"]))
                    by_seed_diff[seed] = float(np.mean(seed_diffs)) if seed_diffs else None
                paired.append(dict(
                    dataset=dataset, method=method, metric=metric,
                    comparison="vs IFNet Only Student CE main-head BA",
                    n_subjects=len(diffs), mean_difference_pp=mean,
                    ci95_low_pp=low, ci95_high_pp=high,
                    win_count=sum(value > 0 for value in diffs),
                    tie_count=sum(value == 0 for value in diffs),
                    loss_count=sum(value < 0 for value in diffs),
                    seed666_mean_difference_pp=by_seed_diff[666],
                    seed667_mean_difference_pp=by_seed_diff[667],
                    seed668_mean_difference_pp=by_seed_diff[668],
                ))
    return subject_rows, summary, seed_summary, paired


def main(dataset_filter=None):
    rows = metric_rows(dataset_filter)
    subject_rows, summary, seed_rows, paired_rows = aggregate(rows)
    outer.REPORT.mkdir(parents=True, exist_ok=True)
    fold_fields = [
        "dataset", "subject", "seed", "method", "n_calibration", "n_test",
        "alpha_loo", "alpha_uniform_0p5", "main_ba_pct", "aux_ba_pct",
        "fusion_loo_ba_pct", "fusion_0p5_ba_pct", "accuracy_main_pct",
        "accuracy_fusion_loo_pct", "accuracy_fusion_0p5_pct",
        "delta_main_vs_only_student_ce_pp", "delta_fusion_loo_vs_only_student_ce_pp",
        "delta_fusion_0p5_vs_only_student_ce_pp",
    ]
    subject_fields = [
        "dataset", "subject", "method", "n_seeds", "seeds", "alpha_loo",
        "alpha_uniform_0p5", *NUMERIC,
    ]
    summary_fields = [
        "dataset", "method", "expected_subjects", "observed_subjects", "seeds",
        "alpha_loo_distribution", *NUMERIC,
    ]
    seed_fields = ["dataset", "method", "seed", "observed_subjects", *NUMERIC]
    paired_fields = [
        "dataset", "method", "metric", "comparison", "n_subjects",
        "mean_difference_pp", "ci95_low_pp", "ci95_high_pp", "win_count",
        "tie_count", "loss_count", "seed666_mean_difference_pp",
        "seed667_mean_difference_pp", "seed668_mean_difference_pp",
    ]
    suffix = "_" + dataset_filter if dataset_filter else ""
    write_csv(outer.REPORT / f"outer_fold_metrics{suffix}.csv", rows, fold_fields)
    write_csv(outer.REPORT / f"subject_metrics{suffix}.csv", subject_rows, subject_fields)
    write_csv(outer.REPORT / f"summary{suffix}.csv", summary, summary_fields)
    write_csv(outer.REPORT / f"seed_summary{suffix}.csv", seed_rows, seed_fields)
    write_csv(outer.REPORT / f"paired_comparisons{suffix}.csv", paired_rows, paired_fields)
    manifest = outer.inner.read(outer.ROOT / "manifest.json")
    identity = outer.inner.f.digest(manifest)
    complete = sum(outer.valid(job, identity) for job in outer.jobs()
                   if dataset_filter is None or job[0] == dataset_filter)
    expected = sum(1 for job in outer.jobs()
                   if dataset_filter is None or job[0] == dataset_filter)
    outer.inner.f.write_json(outer.REPORT / f"report_metadata{suffix}.json", dict(
        experiment_manifest_sha256=identity, complete_jobs=complete,
        expected_jobs=expected, dataset_filter=dataset_filter,
        primary_metric="Balanced Accuracy (%)",
        aggregation="mean across seeds within subject, then equal-weight mean across subjects",
        paired_uncertainty="two-sided paired Student t 95% CI over subject means, no multiplicity correction",
        primary_fusion="frozen calibration-inner leave-one-subject-out alpha",
        secondary_fusion="fixed alpha 0.5 on saved outer-test logits",
        outer_test_used_for_selection=False,
        warning="If complete_jobs is smaller than expected_jobs, results are interim only.",
    ))
    md = [
        "# WCC Linear alignment outer test", "",
        f"Completed jobs {complete}/{expected}.", "",
        "Primary comparison uses the frozen calibration-inner leave-one-subject-out alpha for A/B/C and IFNet native single-head Only Student CE. Fixed alpha 0.5 is secondary. No outer-test prediction was used for model or alpha selection.", "",
        "A is dual-head CE without a teacher, B is pre-window K×T distillation, and C is post-segment distillation. The earlier user table's A corresponds to B in this naming.", "",
        "BA is averaged over seeds within each subject, then equally across subjects. Paired 95% intervals use subject-level differences after seed averaging and are descriptive, without multiplicity correction. The teacher is reported separately.", "",
        "See outer_fold_metrics.csv, subject_metrics.csv, summary.csv, seed_summary.csv, and paired_comparisons.csv for traceable scores.", "",
    ]
    if summary:
        md += [
            "|Dataset|Method|Subjects|Main BA (%)|Aux BA (%)|LOO-α fusion BA (%)|α=0.5 fusion BA (%)|",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for row in summary:
            if row["observed_subjects"] != row["expected_subjects"]:
                continue
            vals = [row.get(key) for key in (
                "main_ba_pct", "aux_ba_pct", "fusion_loo_ba_pct", "fusion_0p5_ba_pct")]
            display_values = ["—" if value is None else f"{value:.2f}" for value in vals]
            md.append(f'|{row["dataset"]}|{row["method"]}|{row["observed_subjects"]}|'
                      + "|".join(display_values) + "|")
    md += [
        "", "## Paired differences versus Only Student CE main-head BA", "",
        "The primary comparison is each A/B/C LOO-alpha fusion BA minus Only Student CE main-head BA. Main-head and fixed-0.5 secondary differences are also shown.", "",
        "|Dataset|Method|Metric|Difference (pp)|95% CI|Win/tie/loss|",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in paired_rows:
        if row["n_subjects"] == outer.COUNTS[row["dataset"]]:
            md.append(f'|{row["dataset"]}|{row["method"]}|{row["metric"]}|'
                      f'{row["mean_difference_pp"]:.2f}|'
                      f'[{row["ci95_low_pp"]:.2f}, {row["ci95_high_pp"]:.2f}]|'
                      f'{row["win_count"]}/{row["tie_count"]}/{row["loss_count"]}|')
    (outer.REPORT / f"report{suffix}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("reported", outer.REPORT, f"{complete}/{expected}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=outer.DATASETS)
    main(parser.parse_args().dataset)
