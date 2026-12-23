"""Independent full audit and 15-cell (+ 4-teacher 60-cell) benchmark report for Universal Brain."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from experiments.bidir import wcc_unified_pack4_universal_brain_protocol as p

DATASET_SHORT = {
    "BNCI2014004": "004",
    "BNCI2014001": "001",
    "BNCI2014001-4": "001-4",
    "AlexMI": "alexmi",
    "BNCI2015001": "15001",
}
DATASET_ORDER = ("BNCI2014004", "BNCI2014001", "BNCI2014001-4", "AlexMI", "BNCI2015001")


def paired_t_ci95(deltas: list[float]) -> dict:
    arr = np.asarray(deltas, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    lo, hi = mean - t_crit * se, mean + t_crit * se
    return dict(
        subjects=n,
        mean=mean,
        ci95=[lo, hi],
        positive=int(np.sum(arr > 1e-12)),
        zero=int(np.sum(np.abs(arr) <= 1e-12)),
        negative=int(np.sum(arr < -1e-12)),
        subject_deltas=[float(x) for x in arr],
    )


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    frozen = p.freeze()
    frozen_hash = p.verify_frozen(frozen)

    # 1. Audit all 141 Stage 1 teacher targets.
    targets_audited = 0
    teacher_scores: dict[tuple[str, int, int], dict] = {}
    for g in p.groups():
        ds, s, sd = g["dataset"], g["subject"], g["seed"]
        m = p.validate_target(frozen, ds, s, sd)
        if m is None:
            raise ValueError(f"Missing or invalid Stage 1 target: {ds} s{s} seed{sd}")
        with np.load(p.target_npz(ds, s, sd), allow_pickle=False) as z:
            recomp = p.metrics(z["y_test"], z["test_pred"])
            if abs(recomp["accuracy"] - m["teacher_metrics"]["accuracy"]) > 1e-9:
                raise ValueError(f"Teacher metric mismatch on {ds} s{s} seed{sd}")
        teacher_scores[(ds, s, sd)] = recomp
        targets_audited += 1

    # 2. Audit all 15 zero-KD parity runs.
    parity_audited = 0
    for ds in DATASET_ORDER:
        for st in p.STUDENTS:
            ev = p.validate_job(frozen, st, ds, "wcc_unified_pack4_v4_folded", 0, 666, parity=True)
            if ev is None:
                raise ValueError(f"Missing zero-KD parity run: {st} {ds}")
            if ev["verification"]["native_differing_predictions_vs_ce"] != 0:
                raise ValueError(f"Zero-KD parity nonzero diff: {st} {ds}")
            parity_audited += 1

    # 3. Audit all 1,692 student runs (15 pairings x 4 arms x subjects x 3 seeds) and recompute from predictions.npz.
    jobs_audited = 0
    max_folding_diff = 0.0
    cells = []
    per_subject_rows = []
    paired_delta_rows = []

    for st in p.STUDENTS:
        for ds in DATASET_ORDER:
            n_sub = p.DATASETS[ds]
            subj_metrics: dict[str, dict[int, dict[str, float]]] = {
                k: {} for k in ("teacher_ce", "student_ce", *p.ARMS, "wcc_v4_main", "wcc_v4_aux")
            }
            for s in range(n_sub):
                seed_acc = {k: [] for k in subj_metrics}
                seed_ba = {k: [] for k in subj_metrics}
                for sd in p.SEEDS:
                    # Teacher CE
                    tm = teacher_scores[(ds, s, sd)]
                    seed_acc["teacher_ce"].append(tm["accuracy"])
                    seed_ba["teacher_ce"].append(tm["balanced_accuracy"])

                    # Frozen Student CE
                    ref = frozen["student_ce_refs"][p.ref_key(st, ds, s, sd)]
                    _, ce_y, ce_pred = p.student_ce_prediction(ref["path"], st)
                    cm = p.metrics(ce_y, ce_pred)
                    seed_acc["student_ce"].append(cm["accuracy"])
                    seed_ba["student_ce"].append(cm["balanced_accuracy"])

                    # 4 Distillation arms
                    for arm in p.ARMS:
                        ev = p.validate_job(frozen, st, ds, arm, s, sd, parity=False)
                        if ev is None:
                            raise ValueError(f"Missing/invalid job: {st} {ds} {arm} s{s} seed{sd}")
                        out = p.job_dir(st, ds, arm, s, sd, parity=False)
                        with np.load(out / "predictions.npz", allow_pickle=False) as z:
                            pred_key = f"{st}_folded" if arm != "direct_fc_kd_gated" else st
                            recomp = p.metrics(z["y"], z[pred_key])
                            if abs(recomp["accuracy"] - ev["effective_metrics"]["accuracy"]) > 1e-9:
                                raise ValueError(f"Recomputed metric mismatch: {out}")
                            if arm == "wcc_unified_pack4_v4_folded":
                                main_m = p.metrics(z["y"], z[st])
                                aux_m = p.metrics(z["y"], z[f"{st}_aux"])
                                seed_acc["wcc_v4_main"].append(main_m["accuracy"])
                                seed_ba["wcc_v4_main"].append(main_m["balanced_accuracy"])
                                seed_acc["wcc_v4_aux"].append(aux_m["accuracy"])
                                seed_ba["wcc_v4_aux"].append(aux_m["balanced_accuracy"])
                        if arm != "direct_fc_kd_gated":
                            rep = ev["reparameterization"]
                            if (
                                rep["extra_parameters"] != 0
                                or rep["extra_inference_flops"] != 0
                                or rep["hooks"] != 0
                                or rep["differing_predictions"] != 0
                                or rep["max_abs_logit_diff"] >= 1e-4
                            ):
                                raise ValueError(f"Folding gate violated: {out}: {rep}")
                            max_folding_diff = max(max_folding_diff, float(rep["max_abs_logit_diff"]))
                        seed_acc[arm].append(recomp["accuracy"])
                        seed_ba[arm].append(recomp["balanced_accuracy"])
                        jobs_audited += 1

                for k in subj_metrics:
                    subj_metrics[k][s] = dict(
                        accuracy=float(np.mean(seed_acc[k])),
                        balanced_accuracy=float(np.mean(seed_ba[k])),
                    )
                per_subject_rows.append(
                    dict(
                        teacher=p.TEACHER,
                        student=st,
                        dataset=ds,
                        subject=s + 1,
                        teacher_ce=subj_metrics["teacher_ce"][s]["accuracy"],
                        student_ce=subj_metrics["student_ce"][s]["accuracy"],
                        direct_fc_kd_gated=subj_metrics["direct_fc_kd_gated"][s]["accuracy"],
                        aux_fc_kd_folded=subj_metrics["aux_fc_kd_folded"][s]["accuracy"],
                        wcc_default_folded=subj_metrics["wcc_default_folded"][s]["accuracy"],
                        wcc_unified_pack4_v4_folded=subj_metrics["wcc_unified_pack4_v4_folded"][s]["accuracy"],
                    )
                )

            scores = {}
            for k in subj_metrics:
                scores[k] = dict(
                    accuracy=float(np.mean([subj_metrics[k][s]["accuracy"] for s in range(n_sub)])),
                    balanced_accuracy=float(np.mean([subj_metrics[k][s]["balanced_accuracy"] for s in range(n_sub)])),
                )

            v4_key = "wcc_unified_pack4_v4_folded"
            paired = {}
            for metric in ("accuracy", "balanced_accuracy"):
                paired[metric] = {}
                for ctrl_name, ctrl_key in (
                    ("vs_student_ce", "student_ce"),
                    ("vs_direct_fc_kd", "direct_fc_kd_gated"),
                    ("vs_aux_fc_folded", "aux_fc_kd_folded"),
                    ("vs_wcc_default", "wcc_default_folded"),
                    ("vs_teacher_ce", "teacher_ce"),
                ):
                    deltas = [subj_metrics[v4_key][s][metric] - subj_metrics[ctrl_key][s][metric] for s in range(n_sub)]
                    ci = paired_t_ci95(deltas)
                    paired[metric][ctrl_name] = ci
                    if metric == "accuracy":
                        paired_delta_rows.append(
                            dict(
                                teacher=p.TEACHER,
                                student=st,
                                dataset=ds,
                                control=ctrl_name,
                                mean_delta=ci["mean"],
                                ci95_low=ci["ci95"][0],
                                ci95_high=ci["ci95"][1],
                                positive=ci["positive"],
                                zero=ci["zero"],
                                negative=ci["negative"],
                            )
                        )

            cells.append(
                dict(
                    pair=f"{p.TEACHER}_{st}",
                    teacher=p.TEACHER,
                    student=st,
                    dataset=ds,
                    scores=scores,
                    paired_subject_deltas=paired,
                )
            )

    # 4. Compute rollups & load existing 45-cell benchmark for 4-teacher 60-cell comparison.
    def rollup_from_cells(subset: list[dict], v4_field: str = "wcc_unified_pack4_v4_folded") -> dict:
        keys = ("teacher_ce", "student_ce", "direct_fc_kd_gated", "aux_fc_kd_folded", "wcc_default_folded", v4_field)
        out = {}
        for k in keys:
            out[k] = float(np.mean([c["scores"][k]["accuracy"] for c in subset]))
        out["wcc_v4"] = out.pop(v4_field)
        out["delta_vs_default"] = out["wcc_v4"] - out["wcc_default_folded"]
        out["delta_vs_aux"] = out["wcc_v4"] - out["aux_fc_kd_folded"]
        out["delta_vs_kd"] = out["wcc_v4"] - out["direct_fc_kd_gated"]
        out["delta_vs_student"] = out["wcc_v4"] - out["student_ce"]
        return out

    ubm_rollups = {
        "All 15 Pairings (UniversalBrain)": rollup_from_cells(cells),
        "Student: IFNet": rollup_from_cells([c for c in cells if c["student"] == "ifnet"]),
        "Student: EEGNet": rollup_from_cells([c for c in cells if c["student"] == "eegnet"]),
        "Student: ADFCNN": rollup_from_cells([c for c in cells if c["student"] == "adfcnn"]),
    }
    for ds in DATASET_ORDER:
        ubm_rollups[f"Dataset: {DATASET_SHORT[ds]} ({ds})"] = rollup_from_cells([c for c in cells if c["dataset"] == ds])

    existing_45 = p.read(p.V4_45_SUMMARY)["cells"]
    teacher_rollups = {}
    for t_name, label in (("mirepnet", "MIRepNet"), ("cbramod", "CBraMod"), ("neurogpt", "NeuroGPT")):
        teacher_rollups[label] = rollup_from_cells(
            [c for c in existing_45 if c["teacher"] == t_name], v4_field="wcc_tuned_folded"
        )
    teacher_rollups["UniversalBrain"] = ubm_rollups["All 15 Pairings (UniversalBrain)"]

    # Combined 60-cell rollup (45 existing + 15 UniversalBrain)
    normalized_60 = []
    for c in existing_45:
        normalized_60.append(
            dict(
                scores={
                    k: c["scores"][k]
                    for k in ("teacher_ce", "student_ce", "direct_fc_kd_gated", "aux_fc_kd_folded", "wcc_default_folded")
                }
                | {"wcc_unified_pack4_v4_folded": c["scores"]["wcc_tuned_folded"]}
            )
        )
    normalized_60.extend(cells)
    combined_60 = rollup_from_cells(normalized_60)

    # Check zero leftover .pt/.tmp in new trees.
    leftover = [
        str(x)
        for base in (p.ROOT, p.CACHE)
        for x in base.rglob("*")
        if x.is_file() and x.suffix in (".pt", ".tmp")
    ]
    if leftover:
        raise ValueError(f"Unexpected temporary files remain: {leftover[:5]}")

    summary = dict(
        tag=p.TAG,
        frozen_sha256=frozen_hash,
        audit=dict(
            teacher_targets_verified=targets_audited,
            student_jobs_verified=jobs_audited,
            zero_kd_parity_verified=parity_audited,
            max_abs_folding_logit_diff=max_folding_diff,
            leftover_tmp_or_pt=0,
        ),
        ubm_rollups=ubm_rollups,
        teacher_comparison_60cell=teacher_rollups,
        combined_60cell_rollup=combined_60,
        cells=cells,
    )

    p.REPORT.mkdir(parents=True, exist_ok=True)
    p.write_json(p.REPORT / "summary.json", summary)

    csv_rows = []
    for c in cells:
        sc = c["scores"]
        pd = c["paired_subject_deltas"]["accuracy"]
        csv_rows.append(
            dict(
                pair=c["pair"],
                teacher=c["teacher"],
                student=c["student"],
                dataset=c["dataset"],
                teacher_ce=sc["teacher_ce"]["accuracy"],
                student_ce=sc["student_ce"]["accuracy"],
                direct_fc_kd=sc["direct_fc_kd_gated"]["accuracy"],
                aux_fc_folded=sc["aux_fc_kd_folded"]["accuracy"],
                wcc_default=sc["wcc_default_folded"]["accuracy"],
                wcc_v4_folded=sc["wcc_unified_pack4_v4_folded"]["accuracy"],
                delta_vs_student=pd["vs_student_ce"]["mean"],
                delta_vs_kd=pd["vs_direct_fc_kd"]["mean"],
                delta_vs_aux=pd["vs_aux_fc_folded"]["mean"],
                delta_vs_default=pd["vs_wcc_default"]["mean"],
            )
        )
    write_csv(p.REPORT / "summary.csv", csv_rows)
    write_csv(p.REPORT / "per_subject.csv", per_subject_rows)
    write_csv(p.REPORT / "paired_deltas.csv", paired_delta_rows)

    # Write clean Markdown report.
    lines = [
        "# Universal Brain Model — BigSmallCollab WCC Unified-Pack4 v4 & Baselines Report (15 Pairings / 60-Cell Expansion)",
        "",
        f"- **Frozen Hash**: `{frozen_hash}`",
        f"- **Audit**: `{targets_audited}/141` teacher trajectories, `{jobs_audited}/1692` student runs, `{parity_audited}/15` zero-KD parity runs (`0` differing predictions), max folding diff `{max_folding_diff:.2e}` (`<1e-4`), `0` extra params/FLOPs.",
        "- **Teacher Recipe**: `facebook/universal-brain-base` (40ep AP-FT; `BNCI2014001` uses verified `CAR + 4–40 Hz`, other 4 datasets use verified `pilot_v1`), progress-aligned (`t_ep = min(39, ep * 40 // 100)`) to 100-epoch students (`IFNet / EEGNet / ADFCNN`) in retained `labram` `torch==2.1.0+cu118` FP32/deterministic environment.",
        "",
        "## 1. Universal Brain 15-Pairing Rollup Accuracy (%)",
        "",
        "| Subset | Cells | Teacher CE | Student CE | Direct fc KD | Aux-FC Folded | WCC Default | **WCC Unified-Pack4 v4** | Δ vs Default | Δ vs Aux-FC | Δ vs Direct KD | Δ vs Student CE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    counts = {
        "All 15 Pairings (UniversalBrain)": 15,
        "Student: IFNet": 5,
        "Student: EEGNet": 5,
        "Student: ADFCNN": 5,
    }
    for label, r in ubm_rollups.items():
        n_c = counts.get(label, 3)
        lines.append(
            f"| {label} | {n_c} | {r['teacher_ce']:.2f} | {r['student_ce']:.2f} | {r['direct_fc_kd_gated']:.2f} | "
            f"{r['aux_fc_kd_folded']:.2f} | {r['wcc_default_folded']:.2f} | **{r['wcc_v4']:.2f}** | "
            f"**{r['delta_vs_default']:+.2f}** | **{r['delta_vs_aux']:+.2f}** | **{r['delta_vs_kd']:+.2f}** | **{r['delta_vs_student']:+.2f}** |"
        )

    lines += [
        "",
        "## 2. Four-Teacher Comparison (60-Cell MI Benchmark: Existing 45 + Universal Brain 15)",
        "",
        "| Teacher | Pairings | Teacher CE | Student CE | Direct fc KD | Aux-FC Folded | WCC Default | **WCC Unified-Pack4 v4** | Δ vs Default | Δ vs Aux-FC | Δ vs Direct KD | Δ vs Student CE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in ("MIRepNet", "CBraMod", "NeuroGPT", "UniversalBrain"):
        r = teacher_rollups[label]
        lines.append(
            f"| `{label}` | 15 | {r['teacher_ce']:.2f} | {r['student_ce']:.2f} | {r['direct_fc_kd_gated']:.2f} | "
            f"{r['aux_fc_kd_folded']:.2f} | {r['wcc_default_folded']:.2f} | **{r['wcc_v4']:.2f}** | "
            f"**{r['delta_vs_default']:+.2f}** | **{r['delta_vs_aux']:+.2f}** | **{r['delta_vs_kd']:+.2f}** | **{r['delta_vs_student']:+.2f}** |"
        )
    r = combined_60
    lines.append(
        f"| **All 4 Teachers (60 Pairings)** | **60** | {r['teacher_ce']:.2f} | {r['student_ce']:.2f} | {r['direct_fc_kd_gated']:.2f} | "
        f"{r['aux_fc_kd_folded']:.2f} | {r['wcc_default_folded']:.2f} | **{r['wcc_v4']:.2f}** | "
        f"**{r['delta_vs_default']:+.2f}** | **{r['delta_vs_aux']:+.2f}** | **{r['delta_vs_kd']:+.2f}** | **{r['delta_vs_student']:+.2f}** |"
    )

    lines += [
        "",
        "## 3. Complete 15-Cell Accuracy (%) Matrix (Teacher: `UniversalBrain`)",
        "",
        "| Student | Dataset | Teacher CE | Student CE | Direct fc KD | Aux-FC Folded | WCC Default | **WCC Unified-Pack4 v4** | Δ vs Default [95% CI] (+/0/-) | Δ vs Student CE [95% CI] (+/0/-) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for c in cells:
        sc = c["scores"]
        dd = c["paired_subject_deltas"]["accuracy"]["vs_wcc_default"]
        ds = c["paired_subject_deltas"]["accuracy"]["vs_student_ce"]
        lines.append(
            f"| `{c['student']}` | `{DATASET_SHORT[c['dataset']]}` | {sc['teacher_ce']['accuracy']:.2f} | "
            f"{sc['student_ce']['accuracy']:.2f} | {sc['direct_fc_kd_gated']['accuracy']:.2f} | "
            f"{sc['aux_fc_kd_folded']['accuracy']:.2f} | {sc['wcc_default_folded']['accuracy']:.2f} | "
            f"**{sc['wcc_unified_pack4_v4_folded']['accuracy']:.2f}** | "
            f"{dd['mean']:+.2f} [{dd['ci95'][0]:+.2f}, {dd['ci95'][1]:+.2f}] ({dd['positive']}/{dd['zero']}/{dd['negative']}) | "
            f"{ds['mean']:+.2f} [{ds['ci95'][0]:+.2f}, {ds['ci95'][1]:+.2f}] ({ds['positive']}/{ds['zero']}/{ds['negative']}) |"
        )

    lines += [
        "",
        "## 4. Disclosure",
        "",
        "- `BNCI2014001`, `BNCI2014001-4`, and `BNCI2014004` correspond to studies listed in Universal Brain's extended unsupervised pretraining config (released v0.1 checkpoint does not disclose included subjects).",
        "- Universal Brain uses its verified 40-epoch AP-FT teacher schedule (`BNCI2014001` with `CAR + 4–40 Hz`), progress-aligned to the 100-epoch student distillation schedule, whereas the 3 historical teachers ran 100-epoch native schedules.",
        "- All Student CE baselines, splits, student architectures, optimizers, and WCC v4 hyperparameters are 100% locked and identical to `wcc_unified_pack4_all45_100_v4`.",
    ]
    (p.REPORT / "report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(dict(report=str(p.REPORT / "report.md"), ubm_15=ubm_rollups["All 15 Pairings (UniversalBrain)"], combined_60=combined_60), indent=2), flush=True)


if __name__ == "__main__":
    main()
