"""Summarize validated WCC head-control predictions without reading outer-test data."""
from __future__ import annotations
import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_key] = "1"
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import statistics
import numpy as np
import torch
from scipy.stats import t as student_t
from collab.all45_nocam_vs_kd import ensemble_scores
from experiments.bidir.wcc_head_controls import COUNTS, REPORT, ROOT, SEEDS, STUDENTS, context, directory, f, jobs, read, valid
from experiments.storage import require_report_output

ARMS = ("native", "temporal", "temporal_wcc_lr", "single", "dual_main", "dual_aux", "dual", "kd_copy", "two_copies")
CELLS = ("native", "single", "dual", "two_copies")
CONTRASTS = (
    ("native", "temporal", "Native CE − Temporal CE"),
    ("temporal_wcc_lr", "temporal", "Temporal CE, WCC LR − base LR"),
    ("single", "temporal", "Single-head WCC − Temporal CE (base LR)"),
    ("single", "temporal_wcc_lr", "Single-head WCC − Temporal CE (WCC LR)"),
    ("dual", "single", "Dual fused − Single-head WCC"),
    ("dual", "two_copies", "Dual fused − equal Native/KD-copy fusion"),
    ("dual", "dual_main", "Dual fused − Dual main"),
    ("dual_main", "native", "Dual main − Native CE"),
    ("dual_aux", "native", "Dual auxiliary − Native CE"),
    ("dual", "native", "Dual fused − Native CE"),
    ("kd_copy", "native", "KD-only copy − Native CE"),
    ("two_copies", "native", "Equal Native/KD-copy fusion − Native CE"),
)

def require(ok, message):
    if not ok:
        raise ValueError(message)

def metric(logits, y):
    logits = np.asarray(logits)
    require(logits.ndim == 2 and logits.shape[0] == len(y), "prediction shape mismatch")
    pred = logits.argmax(1)
    classes = np.unique(y)
    return {"ba": 100 * float(np.mean([np.mean(pred[y == c] == y[y == c]) for c in classes])),
            "acc": 100 * float(np.mean(pred == y))}

def interval(values):
    require(values, "no complete subjects")
    center = statistics.mean(values)
    if len(values) < 2:
        return center, float("-inf"), float("inf")
    half = float(student_t.ppf(.975, len(values)-1) * statistics.stdev(values) / np.sqrt(len(values)))
    return center, center-half, center+half

def ci(values):
    center, low, high = interval(values)
    return f"{center:.2f}" if len(values) < 2 else f"{center:.2f} [{low:.2f}, {high:.2f}]"

def collect(selected, allow_partial):
    _, _, _, manifest = context()
    require(read(ROOT / "manifest.json") == manifest, "frozen manifest differs from current code/config")
    identity = f.digest(manifest)
    expected = [job for job in jobs() if job[0] in selected]
    records, missing, values = [], [], defaultdict(lambda: defaultdict(dict))
    for job in expected:
        out = directory(job)
        if not valid(job, identity):
            missing.append(job)
            continue
        evaluation = read(out / "evaluation.json")
        require(evaluation["job"] == list(job) and evaluation["manifest"] == identity, f"identity mismatch: {job}")
        require(evaluation["cudnn_tf32"] is False, f"TF32 unexpectedly enabled: {job}")
        require(evaluation["cpu_threads"] == 1 and evaluation["interop_threads"] == 1 and evaluation["loader_workers"] == 0,
                f"resource budget mismatch: {job}")
        with np.load(out / "predictions.npz", allow_pickle=False) as z:
            y, uids = np.asarray(z["y"], dtype=np.int64), z["uids"].astype(str)
            scores = {key: np.asarray(z[key]) for key in z.files if key not in ("y", "uids")}
        require(len(y) == len(uids) and len(set(uids.tolist())) == len(uids), f"bad UIDs: {job}")
        require(uids.tolist() == evaluation["val"], f"UID mismatch: {job}")
        require("teacher" in scores, f"missing teacher logits: {job}")
        ds, subject, seed = job
        for model in STUDENTS:
            for arm in ARMS:
                require(f"{model}_{arm}" in scores, f"missing {model}/{arm}: {job}")
        fold_errors, costs = {}, {}
        for model in STUDENTS:
            trace = evaluation["students"][model]["arms"]["dual"]
            recorded = float(trace["max_abs_fold_error"])
            alpha = manifest["parameters"]["tasks"][ds][model]["dual"]["module"]["alpha"]
            expected_fold = ensemble_scores(
                torch.from_numpy(scores[f"{model}_dual_main"]),
                torch.from_numpy(scores[f"{model}_dual_aux"]), model, alpha,
            )
            observed_fold = torch.from_numpy(scores[f"{model}_dual"])
            recomputed = float((expected_fold - observed_fold).abs().max().item())
            same_class = torch.equal(expected_fold.argmax(1), observed_fold.argmax(1))
            require(recorded < 1e-4 and recomputed < 1e-4 and same_class,
                    f"dual-fold mismatch: {job} {model} recorded={recorded} recomputed={recomputed}")
            fold_errors[model] = max(recorded, recomputed)
            arms = evaluation["students"][model]["arms"]
            def trace_cost(arm):
                trace = arms[arm]
                return dict(seconds=float(trace["train_seconds"]), parameters=int(trace["active_parameters"]))
            native_cost, kd_cost = trace_cost("native"), trace_cost("kd_copy")
            costs[model] = {"native": native_cost, "single": trace_cost("single"), "dual": trace_cost("dual"),
                            "two_copy_pair": dict(seconds=native_cost["seconds"]+kd_cost["seconds"],
                                                   parameters=native_cost["parameters"]+kd_cost["parameters"])}
        for key, logits in scores.items():
            values[ds][key][(subject, seed)] = metric(logits, y)
        records.append(dict(dataset=ds, subject=subject, seed=seed, y=y, scores=scores,
                            fold_errors=fold_errors, costs=costs))
    if missing and not allow_partial:
        raise ValueError(f"incomplete selection: {len(missing)}/{len(expected)}; first={missing[:5]}")
    return records, missing, len(expected), identity, manifest, values

def subjects(values, ds, key, measure):
    result = {}
    for sub in sorted({s for s, _ in values.get(ds, {}).get(key, {})}):
        runs = values[ds][key]
        if all((sub, seed) in runs for seed in SEEDS):
            result[sub] = statistics.mean(runs[(sub, seed)][measure] for seed in SEEDS)
    return result

def cell_rate(mask, y):
    per_class = [float(np.mean(mask[y == c])) for c in np.unique(y) if np.any(y == c)]
    return float(np.mean(per_class)) if per_class else float("nan")

def build_report(records, missing, expected, identity, manifest, selected, values):
    lines = ["# WCC NeuroGPT head controls", "",
             f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
             f"Manifest SHA256: `{identity}`", f"Artifacts: `{ROOT}`",
             f"Scope: `{manifest.get('scope', 'unspecified')}`; tasks: {', '.join(sorted(selected))}",
             f"Verified groups: {len(records)}/{expected}; pending: {len(missing)}.", "",
             "## Teacher and student performance", "",
             "Balanced accuracy is mean class recall. Each subject's three seeds are averaged first, then subjects are equally weighted. Brackets are uncorrected two-sided 95% t intervals across subjects; accuracy is included. Only subjects with all three verified seeds enter these tables.", "",
             "| Task | Model | Condition | Subjects | Balanced accuracy (%) [95% CI] | Accuracy (%) [95% CI] |",
             "|---|---|---|---:|---:|---:|"]
    for ds in sorted(selected):
        for label, key in [("NeuroGPT", "teacher")]:
            ba, acc = subjects(values, ds, key, "ba"), subjects(values, ds, key, "acc")
            lines.append(f"| {ds} | {label} | native teacher | {len(ba)} | {ci(list(ba.values()))} | {ci(list(acc.values()))} |")
        for model in STUDENTS:
            for arm in ARMS:
                key = f"{model}_{arm}"
                ba, acc = subjects(values, ds, key, "ba"), subjects(values, ds, key, "acc")
                lines.append(f"| {ds} | {model.upper()} | {arm} | {len(ba)} | {ci(list(ba.values()))} | {ci(list(acc.values()))} |")
    lines += ["", "## Paired balanced-accuracy contrasts", "",
              "Differences are per subject after averaging its three seeds; positive values favor the first condition. Intervals are uncorrected for multiple contrasts.", "",
              "| Task | Student | Contrast, percentage points | Subjects | Mean difference [95% CI] | Positive / flat / negative |",
              "|---|---|---|---:|---:|---:|"]
    for ds in sorted(selected):
        for model in STUDENTS:
            for first, second, label in CONTRASTS:
                a = subjects(values, ds, f"{model}_{first}", "ba")
                b = subjects(values, ds, f"{model}_{second}", "ba")
                common = sorted(set(a) & set(b))
                diffs = [a[s] - b[s] for s in common]
                if not diffs:
                    continue
                pos = sum(x > 1e-12 for x in diffs)
                neg = sum(x < -1e-12 for x in diffs)
                flat = len(diffs) - pos - neg
                lines.append(f"| {ds} | {model.upper()} | {label} | {len(diffs)} | {ci(diffs)} | {pos} / {flat} / {neg} |")
    lines += ["", "## Direction across the 24 task/student combinations", "",
              f"The combinations are {len(selected)} tasks × three students ({len(selected)*len(STUDENTS)} total). Each task/student contrast averages paired differences over subjects after averaging its three seeds within subject; the interval is over subjects. Counts are descriptive and do not pool subjects across tasks.", "",
              "| Contrast | Equal-weight mean Δ across combinations (pp) | Mean favors first / tie / second | CI excludes zero: first / second / crosses |",
              "|---|---:|---:|---:|"]
    for first, second, label in CONTRASTS:
        means, excludes_first, excludes_second, crosses = [], 0, 0, 0
        for ds in sorted(selected):
            for model in STUDENTS:
                a = subjects(values, ds, f"{model}_{first}", "ba")
                b = subjects(values, ds, f"{model}_{second}", "ba")
                common = sorted(set(a) & set(b))
                diffs = [a[s] - b[s] for s in common]
                if not diffs:
                    continue
                center, low, high = interval(diffs)
                means.append(center)
                if low > 0:
                    excludes_first += 1
                elif high < 0:
                    excludes_second += 1
                else:
                    crosses += 1
        pos = sum(x > 1e-12 for x in means)
        neg = sum(x < -1e-12 for x in means)
        tie = len(means) - pos - neg
        equal_mean = statistics.mean(means) if means else float("nan")
        lines.append(f"| {label} | {equal_mean:.2f} | {pos} / {tie} / {neg} of {len(means)} | {excludes_first} / {excludes_second} / {crosses} of {len(means)} |")
    lines += ["", "### Equal-task mean by student", "",
              "Descriptive mean of task-level paired differences, weighting selected tasks equally within each student; tasks can share subjects.", "",
              "| Contrast | Student | Equal-task mean Δ (pp) | Favor first / tie / favor second tasks |",
              "|---|---|---:|---:|"]
    for first, second, label in CONTRASTS:
        for model in STUDENTS:
            task_means = []
            for ds in sorted(selected):
                a = subjects(values, ds, f"{model}_{first}", "ba")
                b = subjects(values, ds, f"{model}_{second}", "ba")
                common = sorted(set(a) & set(b))
                if common:
                    task_means.append(statistics.mean(a[sub] - b[sub] for sub in common))
            if task_means:
                pos = sum(x > 1e-12 for x in task_means)
                neg = sum(x < -1e-12 for x in task_means)
                tie = len(task_means) - pos - neg
                lines.append(f"| {label} | {model.upper()} | {statistics.mean(task_means):.2f} | {pos} / {tie} / {neg} of {len(task_means)} |")
    lines += ["", "### Seed-specific descriptive differences", "",
              "Within each seed, paired BA differences are averaged over subjects within task, then tasks are equally weighted. These values are supplemental; primary intervals use the three-seed average within each subject.", "",
              "| Contrast | Student | Seed 666 Δ (pp) | Seed 667 Δ (pp) | Seed 668 Δ (pp) |",
              "|---|---|---:|---:|---:|"]
    for first, second, label in CONTRASTS:
        for model in STUDENTS:
            seed_means = []
            for seed in SEEDS:
                task_means = []
                for ds in sorted(selected):
                    a = values.get(ds, {}).get(f"{model}_{first}", {})
                    b = values.get(ds, {}).get(f"{model}_{second}", {})
                    common = sorted(sub for sub, z in a if z == seed and (sub, seed) in b)
                    if common:
                        task_means.append(statistics.mean(a[(sub, seed)]["ba"]-b[(sub, seed)]["ba"] for sub in common))
                seed_means.append(statistics.mean(task_means) if task_means else float("nan"))
            lines.append(f"| {label} | {model.upper()} | " + " | ".join(f"{x:.2f}" for x in seed_means) + " |")
    lines += ["", "## Training time and optimized-parameter cost", "",
              "Times cover the student training loop. The independent-copy pair sums Native CE and a separately trained KD-only copy. Means are computed within each task, then tasks are equally weighted.", "",
              "| Student | Native sec/group | Single sec/group | Dual sec/group | Two-copy pair sec/group | Dual / Native time | Two copies / Native time | Native optimized params | Dual optimized params | Two-copy optimized params |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for model in STUDENTS:
        task_values = defaultdict(list)
        for ds in sorted(selected):
            subset = [r for r in records if r["dataset"] == ds]
            if subset:
                for field in ("native", "single", "dual", "two_copy_pair"):
                    task_values[field].append(statistics.mean(r["costs"][model][field]["seconds"] for r in subset))
                for field in ("native", "dual", "two_copy_pair"):
                    task_values[field+"_params"].append(statistics.mean(r["costs"][model][field]["parameters"] for r in subset))
        means = {k: statistics.mean(v) for k, v in task_values.items()}
        lines.append(f"| {model.upper()} | {means['native']:.2f} | {means['single']:.2f} | {means['dual']:.2f} | {means['two_copy_pair']:.2f} | {means['dual']/means['native']:.2f}× | {means['two_copy_pair']/means['native']:.2f}× | {means['native_params']:.0f} | {means['dual_params']:.0f} | {means['two_copy_pair_params']:.0f} |")
    lines += ["", "## Teacher/student error cells", "",
              "Each cell compares teacher native predictions with a student condition on the same held-out calibration trials. Rates are class-balanced within each subject/seed run, then averaged over runs. Raw counts are mean counts per run; seeds share task splits, so these are not unique-trial totals.", "",
              "| Task | Student | Condition | Both right / teacher only / student only / both wrong | Mean trials per run, same order |",
              "|---|---|---|---:|---:|"]
    names = ("both right", "teacher only", "student only", "both wrong")
    for ds in sorted(selected):
        task_records = [r for r in records if r["dataset"] == ds]
        for model in STUDENTS:
            for arm in CELLS:
                rates = [[] for _ in names]
                counts = [[] for _ in names]
                for rec in task_records:
                    y = rec["y"]
                    t_ok = rec["scores"]["teacher"].argmax(1) == y
                    s_ok = rec["scores"][f"{model}_{arm}"].argmax(1) == y
                    masks = (t_ok & s_ok, t_ok & ~s_ok, ~t_ok & s_ok, ~t_ok & ~s_ok)
                    for i, mask in enumerate(masks):
                        rates[i].append(cell_rate(mask, y) * 100)
                        counts[i].append(float(mask.sum()))
                rate_text = " / ".join(f"{statistics.mean(v):.2f}" for v in rates)
                count_text = " / ".join(f"{statistics.mean(v):.2f}" for v in counts)
                lines.append(f"| {ds} | {model.upper()} | {arm} | {rate_text} | {count_text} |")
    lines += ["", "## Branch-fold verification", "",
              "For every completed task/subject/seed and student, the saved dual-head prediction was independently recomputed from its native and auxiliary logits using the frozen fusion coefficient. Both the recomputed and saved maximum absolute errors must be below 1e-4, with identical argmax predictions.", "",
              "| Task | Student | Verified groups | Maximum absolute fold error |",
              "|---|---|---:|---:|"]
    for ds in sorted(selected):
        for model in STUDENTS:
            errors = [r["fold_errors"][model] for r in records if r["dataset"] == ds]
            lines.append(f"| {ds} | {model.upper()} | {len(errors)} | {max(errors):.8g} |")
    lines += ["", "## Runtime and outer-test boundary", "",
              "The report verified task/manifest identity, one PyTorch intra-op and inter-op thread, zero data-loader workers, and `cudnn_tf32=False` for every group. The frozen training source explicitly disables CUDA matmul TF32. The manifest declares `inner_validation`; predictions use the predeclared holdout inside calibration, without outer-test scores for selection or tuning. No trained weights or outer-test predictions were saved, so this report makes no external-test performance claim.", "",
              "Subjects are the paired units after seed averaging. Seeds, trials, and related tasks that share subjects are not independent replications. Confidence intervals are descriptive, unadjusted intervals.", ""]
    return "\n".join(lines)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", choices=sorted(COUNTS), help="summarize a task; repeat to select several")
    parser.add_argument("--allow-partial", action="store_true", help="skip incomplete jobs; only complete three-seed subjects are summarized")
    parser.add_argument("--output", help="report filename or absolute path")
    args = parser.parse_args()
    selected = set(args.dataset or COUNTS.keys())
    records, missing, expected, identity, manifest, values = collect(selected, args.allow_partial)
    if not records:
        raise ValueError("no verified completed jobs to summarize")
    if args.output:
        output = Path(args.output)
        if not output.is_absolute():
            output = REPORT / output
    elif args.dataset and len(selected) == 1:
        output = REPORT / f"phase_{next(iter(selected)).lower()}.md"
    else:
        output = REPORT / "report.md"
    output = require_report_output(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(build_report(records, missing, expected, identity, manifest, selected, values), encoding="utf-8")
    print(f"report={output}")
    print(f"verified={len(records)}/{expected} pending={len(missing)}")

if __name__ == "__main__":
    main()
