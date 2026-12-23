"""Report paired internal-validation results for WCC linear readouts."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import json
import hashlib
from pathlib import Path
from collections import defaultdict
from statistics import mean, stdev
import numpy as np
from scipy.stats import t
from experiments.storage import RESULTS_ROOT, REPORTS_ROOT, require_report_output

NAME = "wcc_linear_aggregate_inner_v1"
COUNTS = {"BNCI2014001": 9, "BNCI2014008": 8, "Nakanishi2015": 10}
SEEDS = (666, 667, 668)
KEYS = ("teacher",) + tuple("ifnet_" + arm + "_" + head for arm in ("mean", "learned", "frozen") for head in ("main", "aux", "fusion"))
CONTRASTS = (
    ("ifnet_learned_fusion", "ifnet_frozen_fusion"),
    ("ifnet_learned_fusion", "ifnet_mean_fusion"),
    ("ifnet_frozen_fusion", "ifnet_mean_fusion"),
    ("ifnet_learned_aux", "ifnet_frozen_aux"),
    ("ifnet_learned_fusion", "ifnet_learned_main"),
    ("ifnet_frozen_fusion", "ifnet_frozen_main"),
    ("ifnet_mean_fusion", "ifnet_mean_main"),
    ("ifnet_learned_main", "ifnet_mean_main"),
    ("ifnet_frozen_main", "ifnet_mean_main"),
)

def require(condition, message):
    if not condition:
        raise ValueError(message)

def measures(logits, y):
    require(logits.ndim == 2 and len(logits) == len(y) and np.isfinite(logits).all(), "invalid scores")
    require(y.ndim == 1 and len(y) > 0 and np.all((y >= 0) & (y < logits.shape[1])), "invalid labels")
    pred = logits.argmax(1)
    return (100 * mean(float(np.mean(pred[y == c] == c)) for c in np.unique(y)),
            100 * float(np.mean(pred == y)))

def interval(xs):
    center = mean(xs)
    if len(xs) < 2:
        return center, None, None
    half = float(t.ppf(.975, len(xs)-1) * stdev(xs) / np.sqrt(len(xs)))
    return center, center-half, center+half

def fmt(xs):
    m, lo, hi = interval(xs)
    return f"{m:.2f}" if lo is None else f"{m:.2f} [{lo:.2f}, {hi:.2f}]"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    root = RESULTS_ROOT / "bidir" / NAME
    values = defaultdict(dict)
    missing = []
    identities = set()
    diagnostics = []
    for ds, n in COUNTS.items():
        for sub in range(1, n+1):
            for seed in SEEDS:
                job = (ds, sub, seed)
                folder = root / "runs" / ds / f"s{sub}_seed{seed}"
                if not all((folder / f).is_file() for f in ("evaluation.json", "predictions.npz", "completion.json")):
                    missing.append(job)
                    continue
                completion = json.loads((folder / "completion.json").read_text())
                for name in ("evaluation.json", "predictions.npz"):
                    require(completion.get(name) == hashlib.sha256((folder / name).read_bytes()).hexdigest(), f"checksum mismatch {job} {name}")
                ev = json.loads((folder / "evaluation.json").read_text())
                require(ev["job"] == list(job), f"job mismatch {job}")
                identities.add(str(ev["manifest"]))
                traces = ev["students"]["ifnet"]["arms"]
                require(traces["frozen"]["initial_aggregate_sha"] == ev["teacher"]["aggregate_sha"] == traces["frozen"]["final_aggregate_sha"], f"frozen aggregate changed {job}")
                weight = np.asarray(ev["teacher"]["aggregate_weight"], dtype=float)
                bias = np.asarray(ev["teacher"]["aggregate_bias"], dtype=float)
                k = len(bias)
                initial = np.tile(np.eye(k), (1, 4)) / 4
                require(weight.shape == initial.shape, f"teacher weight shape {job}")
                require(traces["learned"]["initial_aggregate_sha"] == traces["mean"]["initial_aggregate_sha"], f"learned initialization {job}")
                diagnostics.append((float(np.linalg.norm(weight-initial) / np.linalg.norm(initial)), float(np.linalg.norm(bias)), traces["learned"]["final_aggregate_sha"] != traces["learned"]["initial_aggregate_sha"]))
                for arm in ("mean", "learned", "frozen"):
                    require(traces[arm]["aggregate_trainable"] == (arm == "learned"), f"trainability mismatch {job} {arm}")
                require(traces["mean"]["initial_aggregate_sha"] == traces["mean"]["final_aggregate_sha"], f"mean aggregate changed {job}")
                with np.load(folder / "predictions.npz", allow_pickle=False) as z:
                    y = np.asarray(z["y"], dtype=np.int64)
                    uids = z["uids"].astype(str)
                    require(len(y) == len(uids) and len(set(uids.tolist())) == len(y), f"invalid UIDs {job}")
                    require(uids.tolist() == ev["val"], f"validation UID mismatch {job}")
                    values[ds][sub, seed] = {k: measures(np.asarray(z[k]), y) for k in KEYS}
                    for arm in ("mean", "learned", "frozen"):
                        a, b, fusion = (np.asarray(z[f"ifnet_{arm}_{h}"]) for h in ("main", "aux", "fusion"))
                        require(np.allclose(fusion, (a+b)/2, rtol=1e-5, atol=1e-5), f"fusion mismatch {job} {arm}")
    require(len(identities) <= 1, "mixed manifest identities")
    require(args.allow_partial or not missing, f"incomplete: {len(missing)} missing")
    lines = ["# WCC linear readout internal validation", "",
             f"Verified groups {sum(map(len, values.values()))}/{sum(COUNTS.values())*len(SEEDS)}. Missing {len(missing)}.",
             "Manifest " + ", ".join(sorted(identities)), "",
             "BA is mean class recall. Accuracy and BA are percentages. Each subject is averaged over seeds 666, 667, 668, then subjects are weighted equally. Only complete three-seed subjects enter tables. Intervals are uncorrected two-sided t 95% intervals across subjects.", "",
             "## Performance", "", "| Dataset | Head | Subjects | BA (%) [95% CI] | Accuracy (%) [95% CI] |",
             "|---|---|---:|---:|---:|"]
    pairs = []
    for ds in COUNTS:
        runs = values[ds]
        subs = [s for s in range(1, COUNTS[ds]+1) if all((s,z) in runs for z in SEEDS)]
        pairs.append((ds, subs, runs))
        for k in KEYS:
            if not subs:
                continue
            scores = [[mean(runs[s,z][k][m] for z in SEEDS) for s in subs] for m in (0,1)]
            lines.append(f"| {ds} | {k} | {len(subs)} | {fmt(scores[0])} | {fmt(scores[1])} |")
    if diagnostics:
        ratios, biases, changed = zip(*diagnostics)
        lines += ["", "## Parameter checks", "",
                  f"Frozen student aggregate hashes match the teacher before and after training in all {len(diagnostics)} verified groups.",
                  f"Teacher aggregate weight relative L2 change from the initialized four-window mean: mean {mean(ratios):.4f}, range [{min(ratios):.4f}, {max(ratios):.4f}]. Bias L2 norm: mean {mean(biases):.4f}.",
                  f"Student learned aggregate final hash differs from initialization in {sum(changed)}/{len(changed)} groups. Student weights were not recorded, so the magnitude of their change cannot be determined."]
    if args.allow_partial:
        lines += ["", "## Individual verified runs", "", "Diagnostic only. These runs do not constitute a three-seed subject estimate.", "", "| Dataset | Subject | Seed | Head | BA (%) | Accuracy (%) |", "|---|---:|---:|---|---:|---:|"]
        for ds, runs in values.items():
            for (sub, seed), metrics in sorted(runs.items()):
                for key in KEYS:
                    ba, acc = metrics[key]
                    lines.append(f"| {ds} | {sub} | {seed} | {key} | {ba:.2f} | {acc:.2f} |")
    lines += ["", "## Paired BA differences", "",
              "Positive favors the first condition. Differences are paired within subject after averaging three seeds. Seed differences are descriptive means over the same subjects.", "",
              "| Dataset | Contrast | Subjects | Δ pp [95% CI] | Positive / flat / negative | 666 | 667 | 668 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for ds, subs, runs in pairs:
        for a, b in CONTRASTS:
            if not subs:
                continue
            delta = lambda s,z: runs[s,z][a][0] - runs[s,z][b][0]
            diffs = [mean(delta(s,z) for z in SEEDS) for s in subs]
            pos = sum(x > 1e-10 for x in diffs)
            neg = sum(x < -1e-10 for x in diffs)
            seeds = " | ".join(f"{mean(delta(s,z) for s in subs):.2f}" for z in SEEDS)
            lines.append(f"| {ds} | {a} − {b} | {len(subs)} | {fmt(diffs)} | {pos} / {len(diffs)-pos-neg} / {neg} | {seeds} |")
    lines += ["", "The mean arm is the four-window average. Learned and frozen arms use a student-trained or teacher-reused linear readout respectively. Fusion is the equal-weight mean of main and auxiliary logits. These are internal validation results. No outer-test results are included."]
    if missing:
        lines += ["", "Missing groups " + ", ".join(f"{d}/s{s}/seed{z}" for d,s,z in missing)]
    historical = REPORTS_ROOT / "wcc_neurogpt_head_controls_inner_v1" / "report.md"
    if historical.is_file():
        lines += ["", "## Historical native references", "",
                  "Source: ../wcc_neurogpt_head_controls_inner_v1/report.md. These are historical native-head results. Protocol identity with the current run has not been established, so no paired differences are calculated.",
                  "", "| Dataset | Model | Subjects | BA (%) [95% CI] | Accuracy (%) [95% CI] |",
                  "|---|---|---:|---:|---:|"]
        for line in historical.read_text().splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) == 6 and cells[0] in COUNTS and (cells[1], cells[2]) in (("NeuroGPT", "native teacher"), ("IFNET", "native")):
                lines.append(f"| {cells[0]} | {cells[1]} | {cells[3]} | {cells[4]} | {cells[5]} |")
    out = require_report_output(REPORTS_ROOT / NAME / "report.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(out, "verified", sum(map(len, values.values())), "missing", len(missing))

if __name__ == "__main__":
    main()

