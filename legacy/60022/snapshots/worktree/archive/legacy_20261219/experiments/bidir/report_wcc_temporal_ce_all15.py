"""Reports and colored Excel comparison for WCC Temporal-CE all-15 control."""
from __future__ import annotations

import os
for _key in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT", "BIGSMALLCOLLAB_CPU_THREADS",
):
    os.environ[_key] = "1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import csv
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import t as student_t

from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import wcc_temporal_ce_all15_protocol as p
from experiments.storage import require_report_output


def aggregate_seed_subject(rows, getter):
    return mean(mean(getter(r) for r in rows if r["seed"] == seed) for seed in p.SEEDS)


def paired_ci(deltas):
    arr = np.asarray(deltas, dtype=np.float64)
    mu = float(arr.mean())
    if len(arr) > 1:
        se = float(arr.std(ddof=1) / np.sqrt(len(arr)))
        half = float(student_t.ppf(0.975, len(arr) - 1)) * se
    else:
        half = 0.0
    return dict(
        mean=mu,
        ci95=[mu - half, mu + half],
        subject_deltas=[float(x) for x in arr],
        positive=int(sum(x > 0 for x in arr)),
        zero=int(sum(x == 0 for x in arr)),
        negative=int(sum(x < 0 for x in arr)),
        n_subjects=len(arr),
        multiplicity_adjusted=False,
    )


def parity_summary(frozen):
    rows = []
    for spec in p.parity_jobs():
        passed = p.validate_job(frozen, spec)
        doc = p.read(p.folder(spec) / "evaluation.json") if passed else None
        rows.append(
            dict(
                job=spec,
                passed=passed,
                differing_predictions_vs_ce=(doc["parity"]["differing_predictions_vs_ce"] if doc else None),
                predictions_compared=(doc["parity"]["predictions_compared"] if doc else None),
                max_abs_logit_diff=(doc["folding"]["max_abs_logit_diff"] if doc else None),
            )
        )
    return dict(passed=sum(r["passed"] for r in rows), total=len(rows), rows=rows)


def _load_wcc_final_runs(wcc_summary):
    """Load verified per-(pair, dataset, subject, seed) WCC-Final accuracy records."""
    runs = {}
    for prov in wcc_summary["provenance"]:
        spec = prov["job"]
        key = (spec["pair"], spec["dataset"], int(spec["subject"]), int(spec["seed"]))
        path = Path(prov["origin_path"])
        if p.sha(path) != prov["evaluation_sha256"]:
            raise ValueError(f"Retained WCC-Final source changed: {path}")
        doc = p.read(path)
        student = spec["pair"].split("_")[1]
        folded = doc["models"][student]["folded"]
        runs[key] = dict(
            subject=int(spec["subject"]),
            seed=int(spec["seed"]),
            accuracy=float(folded["accuracy"]),
            balanced_accuracy=float(folded["balanced_accuracy"]),
        )
    return runs


def build_summary():
    frozen = p.verify_frozen()
    wcc_summary = p.read(p.WCC_REPORT)
    wcc_cells = {(c["pair"], c["dataset"]): c for c in wcc_summary["cells"]}
    wcc_runs = _load_wcc_final_runs(wcc_summary)

    cells_15 = []
    cells_15_lookup = {}
    tce_docs_by_cell = {}
    ce_rows_by_cell = {}
    folding_rows = []
    total_completed = 0

    for dataset, n_subjects in p.DATASETS.items():
        for student in p.STUDENTS:
            docs = []
            ce_rows = []
            for subject in range(n_subjects):
                for seed in p.SEEDS:
                    spec = p.job(dataset, student, subject, seed, parity=False)
                    if p.validate_job(frozen, spec):
                        doc = p.read(p.folder(spec) / "evaluation.json")
                        docs.append(doc)
                        folding_rows.append(doc["folding"])
                    ref = p.reference_for(frozen, spec)
                    _, labels, pred = p.wcc.prediction(ref["path"], student)
                    m = p.metrics(labels, pred)
                    ce_rows.append(
                        dict(
                            subject=subject,
                            seed=seed,
                            accuracy=float(m["accuracy"]),
                            balanced_accuracy=float(m["balanced_accuracy"]),
                        )
                    )
            expected_runs = n_subjects * len(p.SEEDS)
            complete = len(docs) == expected_runs
            total_completed += len(docs)
            tce_docs_by_cell[(dataset, student)] = docs
            ce_rows_by_cell[(dataset, student)] = ce_rows

            matched_wcc_cells = [wcc_cells[(f"{t}_{student}", dataset)] for t in p.TEACHERS]
            cell15 = dict(
                dataset=dataset,
                student=student,
                student_name=fixed.NAMES[student],
                complete=complete,
                completed_runs=len(docs),
                expected_runs=expected_runs,
                student_ce=aggregate_seed_subject(ce_rows, lambda r: r["accuracy"]),
                student_ce_ba=aggregate_seed_subject(ce_rows, lambda r: r["balanced_accuracy"]),
                direct_kd_mean3=mean(c["direct_kd"] for c in matched_wcc_cells),
                aux_fc_mean3=mean(c["aux_fc"] for c in matched_wcc_cells),
                wcc_final_mean3=mean(c["wcc_final"] for c in matched_wcc_cells),
                tce_main=None,
                tce_aux=None,
                tce_folded=None,
                tce_main_ba=None,
                tce_aux_ba=None,
                tce_folded_ba=None,
                paired_vs_ce=None,
                paired_wcc_mean3_minus_tce=None,
                wall_seconds=sum(float(d["wall_seconds"]) for d in docs),
            )
            if complete:
                for label, head in (("tce_main", "main"), ("tce_aux", "aux"), ("tce_folded", "folded")):
                    cell15[label] = aggregate_seed_subject(docs, lambda d, h=head: float(d["metrics"][h]["accuracy"]))
                    cell15[label + "_ba"] = aggregate_seed_subject(
                        docs, lambda d, h=head: float(d["metrics"][h]["balanced_accuracy"])
                    )
                deltas_ce = [
                    mean(float(d["metrics"]["folded"]["accuracy"]) for d in docs if d["subject"] == subj)
                    - mean(r["accuracy"] for r in ce_rows if r["subject"] == subj)
                    for subj in range(n_subjects)
                ]
                cell15["paired_vs_ce"] = paired_ci(deltas_ce)
                deltas_wcc3 = [
                    mean(
                        wcc_runs[(f"{t}_{student}", dataset, subj, seed)]["accuracy"]
                        for t in p.TEACHERS
                        for seed in p.SEEDS
                    )
                    - mean(float(d["metrics"]["folded"]["accuracy"]) for d in docs if d["subject"] == subj)
                    for subj in range(n_subjects)
                ]
                cell15["paired_wcc_mean3_minus_tce"] = paired_ci(deltas_wcc3)
            cells_15.append(cell15)
            cells_15_lookup[(dataset, student)] = cell15

    cells_45 = []
    for dataset, n_subjects in p.DATASETS.items():
        for teacher in p.TEACHERS:
            for student in p.STUDENTS:
                pair = f"{teacher}_{student}"
                wc = wcc_cells[(pair, dataset)]
                c15 = cells_15_lookup[(dataset, student)]
                docs = tce_docs_by_cell[(dataset, student)]
                # Cross-check loaded WCC-Final per-run records match published WCC-Final report
                wcc_pair_rows = [wcc_runs[(pair, dataset, subj, seed)] for subj in range(n_subjects) for seed in p.SEEDS]
                wcc_recomputed = aggregate_seed_subject(wcc_pair_rows, lambda r: r["accuracy"])
                if abs(wcc_recomputed - float(wc["wcc_final"])) > 1e-9:
                    raise ValueError(f"WCC-Final accuracy mismatch for {pair}/{dataset}")

                cell45 = dict(
                    pair=pair,
                    teacher=teacher,
                    teacher_name=fixed.NAMES[teacher],
                    student=student,
                    student_name=fixed.NAMES[student],
                    dataset=dataset,
                    complete=c15["complete"],
                    completed_runs=c15["completed_runs"],
                    expected_runs=c15["expected_runs"],
                    teacher_ce=float(wc["teacher_ce"]),
                    student_ce=c15["student_ce"],
                    direct_kd=float(wc["direct_kd"]),
                    aux_fc=float(wc["aux_fc"]),
                    wcc_final=float(wc["wcc_final"]),
                    tce_main=c15["tce_main"],
                    tce_aux=c15["tce_aux"],
                    tce_folded=c15["tce_folded"],
                    tce_folded_ba=c15["tce_folded_ba"],
                    paired_tce_vs_ce=c15["paired_vs_ce"],
                    paired_wcc_minus_tce=None,
                )
                if c15["complete"]:
                    deltas_wcc = [
                        mean(wcc_runs[(pair, dataset, subj, seed)]["accuracy"] for seed in p.SEEDS)
                        - mean(float(d["metrics"]["folded"]["accuracy"]) for d in docs if d["subject"] == subj)
                        for subj in range(n_subjects)
                    ]
                    cell45["paired_wcc_minus_tce"] = paired_ci(deltas_wcc)
                cells_45.append(cell45)

    rollup = []
    for label, group in [("All", cells_45)] + [(fixed.NAMES[s], [c for c in cells_45 if c["student"] == s]) for s in p.STUDENTS]:
        rollup.append(
            dict(
                student=label,
                complete_cells=sum(c["complete"] for c in group),
                total_cells=len(group),
                **{
                    key: (mean(c[key] for c in group) if all(c[key] is not None for c in group) else None)
                    for key in ("student_ce", "direct_kd", "aux_fc", "wcc_final", "tce_main", "tce_aux", "tce_folded")
                },
            )
        )

    def _fold_ok(r):
        return (
            0.0 <= r["max_abs_logit_diff"] < 1e-4
            and 0.0 <= r["max_abs_output_diff"] < 1e-4
            and r["differing_predictions"] == 0
            and r["extra_parameters"] == 0
            and r["extra_flops"] == 0
            and r["hooks"] == 0
            and r["native_parameters"] == r["folded_parameters"]
            and r["native_module_types_preserved"]
        )

    return dict(
        release="WCC Temporal-CE All-15 Control",
        method="Arm I (per-window ground-truth label CE at tau=1, teacher-free, WCC-Final shared-linear head)",
        frozen_sha256=p.frozen_hash(frozen),
        wcc_final_frozen_sha256=frozen["wcc_final_frozen_sha256"],
        aggregation="Accuracy (%): equal-weight subjects within each seed, then equal mean over seeds 666,667,668; incomplete cells blank.",
        completed_runs=total_completed,
        total_runs=len(p.all_jobs()),
        complete_cells_15=sum(c["complete"] for c in cells_15),
        total_cells_15=len(cells_15),
        complete_cells_45=sum(c["complete"] for c in cells_45),
        total_cells_45=len(cells_45),
        parity=parity_summary(frozen),
        folding=dict(
            verified_runs=sum(_fold_ok(r) for r in folding_rows),
            total_runs=len(p.all_jobs()),
            max_abs_logit_diff=max((r["max_abs_logit_diff"] for r in folding_rows), default=None),
            max_abs_output_diff=max((r["max_abs_output_diff"] for r in folding_rows), default=None),
            differing_predictions=sum(r["differing_predictions"] for r in folding_rows),
            extra_parameters=sum(r["extra_parameters"] for r in folding_rows),
            extra_flops=sum(r["extra_flops"] for r in folding_rows),
            hooks=sum(r["hooks"] for r in folding_rows),
        ),
        rollup=rollup,
        cells_15=cells_15,
        cells_45=cells_45,
    )


def _fmt(value, signed=False):
    if value is None:
        return ""
    return f"{value:+.2f}" if signed else f"{value:.2f}"


def _fmt_ci(ci_obj):
    if ci_obj is None:
        return ""
    lo, hi = ci_obj["ci95"]
    return f"{ci_obj['mean']:+.2f} [{lo:+.2f}, {hi:+.2f}] ({ci_obj['positive']}/{ci_obj['zero']}/{ci_obj['negative']})"


def comparison_fill(value, teacher, baseline):
    if value is None or teacher is None or baseline is None:
        return None
    if value > teacher and value > baseline:
        return "FFC7CE"
    if value > teacher:
        return "C6EFCE"
    if value > baseline:
        return "FFF2CC"
    return None


def export_workbook(doc, path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    wb.remove(wb.active)
    datasets = list(p.DATASETS)

    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(bold=True, color="FFFFFF")
    teacher_fill = PatternFill("solid", fgColor="FAC090")
    baseline_fill = PatternFill("solid", fgColor="93CDDD")

    # 3 teacher comparison sheets matching WCC-Final reference layout
    for teacher in p.TEACHERS:
        ws = wb.create_sheet(fixed.NAMES[teacher])
        ws.sheet_view.showGridLines = False
        ws.append(["student", "method"] + datasets + ["Mean"])
        first_by_ds = {c["dataset"]: c for c in doc["cells_45"] if c["pair"] == f"{teacher}_ifnet"}
        teacher_vals = [first_by_ds[ds]["teacher_ce"] for ds in datasets]
        ws.append([fixed.NAMES[teacher], "teacher CE"] + teacher_vals + [mean(teacher_vals)])
        for cell in ws[2]:
            cell.fill = teacher_fill

        for student in p.STUDENTS:
            by_ds = {c["dataset"]: c for c in doc["cells_45"] if c["pair"] == f"{teacher}_{student}"}
            rows_spec = (
                ("none", "student_ce"),
                ("Direct fc KD", "direct_kd"),
                ("Aux-FC Folded", "aux_fc"),
                ("WCC-Final folded", "wcc_final"),
                ("WCC Temporal-CE main", "tce_main"),
                ("WCC Temporal-CE aux", "tce_aux"),
                ("WCC Temporal-CE folded", "tce_folded"),
            )
            for method_name, key in rows_spec:
                vals = [by_ds[ds][key] for ds in datasets]
                row_mean = mean(vals) if all(v is not None for v in vals) else None
                ws.append([fixed.NAMES[student], method_name] + vals + [row_mean])
                if method_name == "none":
                    for cell in ws[ws.max_row]:
                        cell.fill = baseline_fill
                else:
                    for col_idx, ds in enumerate(datasets, 3):
                        cell = ws.cell(ws.max_row, col_idx)
                        color = comparison_fill(by_ds[ds][key], by_ds[ds]["teacher_ce"], by_ds[ds]["student_ce"])
                        if color:
                            cell.fill = PatternFill("solid", fgColor=color)
                    mean_cell = ws.cell(ws.max_row, len(datasets) + 3)
                    mean_color = comparison_fill(row_mean, mean(teacher_vals), mean(by_ds[ds]["student_ce"] for ds in datasets))
                    if mean_color:
                        mean_cell.fill = PatternFill("solid", fgColor=mean_color)

        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
        for row in ws.iter_rows():
            for cell in row:
                cell.alignment = Alignment(horizontal="center", vertical="center")
                if cell.row > 1 and cell.column > 2 and cell.value is not None:
                    cell.number_format = "0.00"

        ws.append([])
        legend_row = ws.max_row + 1
        ws.append(["Legend", "大于小模型", "大于大模型", "大于二者", "Teacher CE", "Student none"])
        for col_idx, fg in ((2, "FFF2CC"), (3, "C6EFCE"), (4, "FFC7CE"), (5, "FAC090"), (6, "93CDDD")):
            c = ws.cell(legend_row, col_idx)
            c.fill = PatternFill("solid", fgColor=fg)
            c.alignment = Alignment(horizontal="center", vertical="center")
        ws.append([])
        note_row = ws.max_row + 1
        ws.merge_cells(start_row=note_row, start_column=1, end_row=note_row, end_column=len(datasets) + 3)
        note = ws.cell(
            note_row,
            1,
            "Metric: Accuracy (%) on 0-100 scale. Equal-weight mean over subjects within each seed, then equal mean over seeds 666, 667, 668. "
            "WCC Temporal-CE is teacher-free (ground-truth per-window CE at tau=1, WCC-Final shared-linear head, alpha=0.5 literal folding); "
            "the same student Temporal-CE row is shown across teacher sheets for matched comparison.",
        )
        note.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        ws.row_dimensions[note_row].height = 36

        for col_idx in range(1, len(datasets) + 4):
            ws.column_dimensions[get_column_letter(col_idx)].width = 22 if col_idx == 2 else 15

    # Dedicated 15-cell teacher-free summary sheet
    ws15 = wb.create_sheet("Summary_15cell")
    ws15.sheet_view.showGridLines = False
    headers15 = [
        "dataset", "student", "Student CE", "Direct KD (3T)", "Aux-FC (3T)",
        "WCC-Final (3T)", "Temporal-CE Main", "Temporal-CE Aux", "Temporal-CE Folded",
        "Δ(TCE - CE)", "Δ(WCC3T - TCE)",
    ]
    ws15.append(headers15)
    for cell in ws15[1]:
        cell.fill = header_fill
        cell.font = header_font
    for c in doc["cells_15"]:
        ws15.append([
            c["dataset"],
            c["student_name"],
            c["student_ce"],
            c["direct_kd_mean3"],
            c["aux_fc_mean3"],
            c["wcc_final_mean3"],
            c["tce_main"],
            c["tce_aux"],
            c["tce_folded"],
            c["paired_vs_ce"]["mean"] if c["paired_vs_ce"] else None,
            c["paired_wcc_mean3_minus_tce"]["mean"] if c["paired_wcc_mean3_minus_tce"] else None,
        ])
        tce_cell = ws15.cell(ws15.max_row, 9)
        if c["tce_folded"] is not None:
            if c["tce_folded"] > c["wcc_final_mean3"] and c["tce_folded"] > c["student_ce"]:
                tce_cell.fill = PatternFill("solid", fgColor="FFC7CE")
            elif c["tce_folded"] > c["student_ce"]:
                tce_cell.fill = PatternFill("solid", fgColor="FFF2CC")
    for row in ws15.iter_rows():
        for cell in row:
            cell.alignment = Alignment(horizontal="center", vertical="center")
            if cell.row > 1 and cell.column >= 3 and cell.value is not None:
                cell.number_format = "+0.00;-0.00;0.00" if cell.column >= 10 else "0.00"
    for col_idx in range(1, len(headers15) + 1):
        ws15.column_dimensions[get_column_letter(col_idx)].width = 18

    path = require_report_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def render_markdown(doc):
    lines = [
        "# WCC Temporal-CE All-15 Control (Ground-Truth Label Replacement for WCC-Final)",
        "",
        doc["aggregation"],
        "",
        f"Verified formal runs: **{doc['completed_runs']}/{doc['total_runs']}**; "
        f"complete 15-cell student×dataset cells: **{doc['complete_cells_15']}/{doc['total_cells_15']}** "
        f"(mapping to **{doc['complete_cells_45']}/{doc['total_cells_45']}** WCC-Final cells).",
        "",
        f"Zero-aux parity gate (`kd_weight=0.0` vs retained Student CE): **{doc['parity']['passed']}/{doc['parity']['total']}**.",
        "",
        f"Literal zero-overhead folding: **{doc['folding']['verified_runs']}/{doc['folding']['total_runs']}** verified below `1e-4`; "
        f"max abs logit diff `{doc['folding']['max_abs_logit_diff']}`; "
        f"differing predictions `{doc['folding']['differing_predictions']}`; "
        f"extra params `{doc['folding']['extra_parameters']}`; extra FLOPs `{doc['folding']['extra_flops']}`; hooks `{doc['folding']['hooks']}`.",
        "",
        "## Accuracy Rollup (%) — Equal-Weight Mean Across 45 Matched Cells",
        "",
        "| Student | Student CE | Direct fc KD | Aux-FC Folded | WCC-Final Folded | Temporal-CE Main | Temporal-CE Aux | **Temporal-CE Folded** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in doc["rollup"]:
        lines.append(
            f"| {r['student']} | {_fmt(r['student_ce'])} | {_fmt(r['direct_kd'])} | {_fmt(r['aux_fc'])} | "
            f"{_fmt(r['wcc_final'])} | {_fmt(r['tce_main'])} | {_fmt(r['tce_aux'])} | **{_fmt(r['tce_folded'])}** |"
        )

    lines += [
        "",
        "## 15-Cell Teacher-Free Summary (Dataset × Student)",
        "",
        "| Dataset | Student | Runs | Student CE | Direct KD (3T) | Aux-FC (3T) | WCC-Final (3T) | Temporal-CE (Main / Aux / **Folded**) | Δ(TCE − CE) [95% CI] (W/T/L) | Δ(WCC3T − TCE) [95% CI] (W/T/L) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for c in doc["cells_15"]:
        tce_str = (
            f"{_fmt(c['tce_main'])} / {_fmt(c['tce_aux'])} / **{_fmt(c['tce_folded'])}**"
            if c["complete"]
            else ""
        )
        lines.append(
            f"| {c['dataset']} | {c['student_name']} | {c['completed_runs']}/{c['expected_runs']} | "
            f"{_fmt(c['student_ce'])} | {_fmt(c['direct_kd_mean3'])} | {_fmt(c['aux_fc_mean3'])} | {_fmt(c['wcc_final_mean3'])} | "
            f"{tce_str} | {_fmt_ci(c['paired_vs_ce'])} | {_fmt_ci(c['paired_wcc_mean3_minus_tce'])} |"
        )

    lines += [
        "",
        "## 45-Cell Matched Comparison vs WCC-Final (Dataset × Teacher × Student)",
        "",
        "| Dataset | Pair | Teacher CE | Student CE | Direct KD | Aux-FC | WCC-Final | Temporal-CE Folded | Δ(WCC-Final − Temporal-CE) [95% CI] (W/T/L) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for c in doc["cells_45"]:
        lines.append(
            f"| {c['dataset']} | {c['pair']} | {_fmt(c['teacher_ce'])} | {_fmt(c['student_ce'])} | "
            f"{_fmt(c['direct_kd'])} | {_fmt(c['aux_fc'])} | {_fmt(c['wcc_final'])} | {_fmt(c['tce_folded'])} | "
            f"{_fmt_ci(c['paired_wcc_minus_tce'])} |"
        )

    lines += [
        "",
        "Notes: Subject paired deltas average seeds 666/667/668 within each subject first; two-sided paired t 95% intervals are unadjusted. "
        "WCC Temporal-CE uses the exact WCC-Final student preprocessing, ce_rng_replay anchor, shared-linear 4-window head (`BranchAlignedADFReceiver` for ADFCNN), "
        "head LR multipliers (`IFNet 0.4x`, `EEGNet 20.0x`, `ADFCNN 20.0x`, `max(1, 40/N_cal)`), `warmup=5`, `ramp=5`, `kd_weight=0.50`, and `alpha=0.5` folding, "
        "replacing teacher KD with equal-weight per-window ground-truth CE at `tau=1`.",
        "",
    ]
    return "\n".join(lines)


def write_reports(doc=None, report_dir=None):
    if doc is None:
        doc = build_summary()
    out_dir = Path(report_dir) if report_dir is not None else p.REPORT
    out_dir = require_report_output(out_dir / "report.md").parent
    out_dir.mkdir(parents=True, exist_ok=True)

    fixed.write_json(out_dir / "summary.json", doc)
    (out_dir / "report.md").write_text(render_markdown(doc), encoding="utf-8")

    with (out_dir / "summary_15cell.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "dataset", "student", "complete", "completed_runs", "expected_runs",
                "student_ce", "student_ce_ba", "direct_kd_mean3", "aux_fc_mean3", "wcc_final_mean3",
                "tce_main", "tce_aux", "tce_folded", "tce_main_ba", "tce_aux_ba", "tce_folded_ba",
                "delta_tce_minus_ce", "delta_wcc3t_minus_tce", "wall_seconds",
            ],
        )
        writer.writeheader()
        for c in doc["cells_15"]:
            writer.writerow(
                dict(
                    dataset=c["dataset"],
                    student=c["student"],
                    complete=c["complete"],
                    completed_runs=c["completed_runs"],
                    expected_runs=c["expected_runs"],
                    student_ce=c["student_ce"],
                    student_ce_ba=c["student_ce_ba"],
                    direct_kd_mean3=c["direct_kd_mean3"],
                    aux_fc_mean3=c["aux_fc_mean3"],
                    wcc_final_mean3=c["wcc_final_mean3"],
                    tce_main=c["tce_main"],
                    tce_aux=c["tce_aux"],
                    tce_folded=c["tce_folded"],
                    tce_main_ba=c["tce_main_ba"],
                    tce_aux_ba=c["tce_aux_ba"],
                    tce_folded_ba=c["tce_folded_ba"],
                    delta_tce_minus_ce=(c["paired_vs_ce"]["mean"] if c["paired_vs_ce"] else None),
                    delta_wcc3t_minus_tce=(c["paired_wcc_mean3_minus_tce"]["mean"] if c["paired_wcc_mean3_minus_tce"] else None),
                    wall_seconds=c["wall_seconds"],
                )
            )

    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "dataset", "pair", "teacher", "student", "complete", "completed_runs", "expected_runs",
                "teacher_ce", "student_ce", "direct_kd", "aux_fc", "wcc_final",
                "tce_main", "tce_aux", "tce_folded", "tce_folded_ba",
                "delta_tce_minus_ce", "delta_wcc_minus_tce",
            ],
        )
        writer.writeheader()
        for c in doc["cells_45"]:
            writer.writerow(
                dict(
                    dataset=c["dataset"],
                    pair=c["pair"],
                    teacher=c["teacher"],
                    student=c["student"],
                    complete=c["complete"],
                    completed_runs=c["completed_runs"],
                    expected_runs=c["expected_runs"],
                    teacher_ce=c["teacher_ce"],
                    student_ce=c["student_ce"],
                    direct_kd=c["direct_kd"],
                    aux_fc=c["aux_fc"],
                    wcc_final=c["wcc_final"],
                    tce_main=c["tce_main"],
                    tce_aux=c["tce_aux"],
                    tce_folded=c["tce_folded"],
                    tce_folded_ba=c["tce_folded_ba"],
                    delta_tce_minus_ce=(c["paired_tce_vs_ce"]["mean"] if c["paired_tce_vs_ce"] else None),
                    delta_wcc_minus_tce=(c["paired_wcc_minus_tce"]["mean"] if c["paired_wcc_minus_tce"] else None),
                )
            )

    with (out_dir / "paired_deltas.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "scope", "dataset", "pair_or_student", "contrast",
                "mean_pp", "ci95_low", "ci95_high", "positive", "zero", "negative", "n_subjects",
            ],
        )
        writer.writeheader()
        for c in doc["cells_15"]:
            for name, obj in (("tce_minus_ce", c["paired_vs_ce"]), ("wcc3t_minus_tce", c["paired_wcc_mean3_minus_tce"])):
                if obj is None:
                    continue
                writer.writerow(
                    dict(
                        scope="15cell",
                        dataset=c["dataset"],
                        pair_or_student=c["student"],
                        contrast=name,
                        mean_pp=obj["mean"],
                        ci95_low=obj["ci95"][0],
                        ci95_high=obj["ci95"][1],
                        positive=obj["positive"],
                        zero=obj["zero"],
                        negative=obj["negative"],
                        n_subjects=obj["n_subjects"],
                    )
                )
        for c in doc["cells_45"]:
            obj = c["paired_wcc_minus_tce"]
            if obj is None:
                continue
            writer.writerow(
                dict(
                    scope="45cell",
                    dataset=c["dataset"],
                    pair_or_student=c["pair"],
                    contrast="wcc_final_minus_tce",
                    mean_pp=obj["mean"],
                    ci95_low=obj["ci95"][0],
                    ci95_high=obj["ci95"][1],
                    positive=obj["positive"],
                    zero=obj["zero"],
                    negative=obj["negative"],
                    n_subjects=obj["n_subjects"],
                )
            )

    export_workbook(doc, out_dir / "wcc_temporal_ce_all15_accuracy_3seed_colored.xlsx")
    print(f"[REPORT] wrote {out_dir} ({doc['completed_runs']}/{doc['total_runs']} runs)", flush=True)
    return doc


def main():
    write_reports()


if __name__ == "__main__":
    main()
