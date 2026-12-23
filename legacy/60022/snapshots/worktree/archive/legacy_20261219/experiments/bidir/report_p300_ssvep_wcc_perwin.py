"""Strict retained-prediction audit and 27-cell, 3-seed report + colored Excel workbook."""
from __future__ import annotations

from experiments.bidir import p300_ssvep_wcc_perwin_protocol as p

import argparse
import csv
import math
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from scipy.stats import t as student_t

LABELS = dict(
    teacher_ce="Teacher CE",
    student_ce="Student CE",
    direct_fc_kd="Direct fc KD (CW)",
    aux_fc_folded="Aux-FC Folded (CW)",
    wcc_perwin_pack_folded="WCC PerWin-Pack (Ours)",
)
METRICS = dict(balanced_accuracy="Balanced Accuracy (%)", accuracy="Accuracy (%)", auroc="AUROC (%)")
NOTE = (
    "Within-subject fixed first-per-class few-shot splits; P300 session 0train. "
    "5% BNCI2014008, 10% BNCI2014009, 80% Nakanishi2015. Equal-weight subjects within seed, "
    "then equal-weight seeds 666,667,668. All teachers receive 4 temporal tokens (4tok_zeropad "
    "for P300 CBraMod/LaBraM; native 4-window for NeuroGPT & SSVEP). All KD arms use calibration "
    "inverse-frequency class weights on imbalanced P300. WCC uses per-window independent 4-block "
    "readouts (no weight sharing, no temporal averaging) with exact zero-overhead folding (alpha=0.5)."
)


def interval(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("CI requires finite subject-level values")
    mean = float(values.mean())
    radius = float(student_t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / math.sqrt(len(values)))
    return dict(mean=mean, low=mean - radius, high=mean + radius, subjects=len(values))


def verify_parity(frozen, required=False):
    checks = []
    for ds in p.DATASETS:
        spec = dict(dataset=ds, subject=1, seed=666)
        for model in p.STUDENTS:
            path = p.group_folder(spec) / "parity" / model
            if not (path / "completion.json").exists():
                if required:
                    raise ValueError(f"Missing zero-KD parity: {path}")
                continue
            done = p.read(path / "completion.json")
            if any(p.sha256(path / n) != done[n] for n in ("evaluation.json", "predictions.npz")):
                raise ValueError("Parity hash mismatch")
            record = p.read(path / "evaluation.json")
            baseline = p.validate_run(p.run_folder(spec, model, "student_ce"), frozen, spec, model, "student_ce")
            if (
                record["frozen_sha256"] != p.digest(frozen) or record["spec"] != spec
                or record["model"] != model or record["kd_weight"] != 0.0
                or record["initial_model_sha256"] != baseline["initial_model_sha256"]
            ):
                raise ValueError("Parity identity mismatch")
            with np.load(path / "predictions.npz", allow_pickle=False) as a, np.load(
                p.run_folder(spec, model, "student_ce") / "predictions.npz", allow_pickle=False
            ) as b:
                if not all(np.array_equal(a[k], b[k]) for k in ("logits", "prediction", "uids", "y")):
                    raise ValueError("Zero-KD parity must reproduce Student CE exactly")
            checks.append(dict(dataset=ds, student=model, differing_predictions=0, max_abs_logit_diff=0.0))
    return checks


def collect(frozen):
    records, folding, teacher_refs = {}, [], 0
    for spec in p.groups():
        for model, arm, teacher in p.records(spec):
            row = p.validate_run(p.run_folder(spec, model, arm, teacher), frozen, spec, model, arm, teacher)
            if row is None:
                continue
            if row["cpu_threads"] != 1 or row["interop_threads"] != 1 or row["num_workers"] or row["nice"] < 10:
                raise ValueError("Resource redline violated")
            if arm in p.ARMS[1:]:
                folding.append(row["folding"])
            if teacher:
                if row["teacher_predictions_sha256"] != p.sha256(p.run_folder(spec, teacher, "teacher_ce") / "predictions.npz"):
                    raise ValueError("Teacher prediction ref mismatch")
                teacher_refs += 1
            records[(spec["dataset"], spec["subject"], spec["seed"], model, arm, teacher)] = row
    return records, folding, teacher_refs


def cell_mean(records, ds, t, s, arm, metric):
    model = t if arm == "teacher_ce" else s
    t_key = None if arm in ("teacher_ce", "student_ce") else t
    seed_means = []
    for z in p.SEEDS:
        vals = []
        for sub in range(1, p.DATASETS[ds] + 1):
            row = records.get((ds, sub, z, model, arm, t_key))
            if row is None:
                return None
            v = row["metrics"][metric]
            if v is None:
                return None
            vals.append(float(v))
        seed_means.append(float(np.mean(vals)))
    return float(np.mean(seed_means))


def paired_delta(records, ds, t, s, ctrl_arm, metric):
    wcc_arm = p.ARMS[-1]
    c_model = t if ctrl_arm == "teacher_ce" else s
    c_tkey = None if ctrl_arm in ("teacher_ce", "student_ce") else t
    sub_diffs = []
    for sub in range(1, p.DATASETS[ds] + 1):
        ds_vals = []
        for z in p.SEEDS:
            r_w = records.get((ds, sub, z, s, wcc_arm, t))
            r_c = records.get((ds, sub, z, c_model, ctrl_arm, c_tkey))
            if r_w is None or r_c is None:
                return None
            vw, vc = r_w["metrics"][metric], r_c["metrics"][metric]
            if vw is None or vc is None:
                return None
            ds_vals.append(float(vw) - float(vc))
        sub_diffs.append(float(np.mean(ds_vals)))
    return interval(sub_diffs)


def _fmt(v):
    return "—" if v is None else f"{v:.2f}"


def write_excel(path, summary):
    wb = Workbook()
    ws0 = wb.active
    ws0.title = "Balanced_Accuracy"
    sheets = [
        (ws0, "balanced_accuracy", "Balanced Accuracy (%)"),
        (wb.create_sheet("Accuracy"), "accuracy", "Accuracy (%)"),
        (wb.create_sheet("AUROC"), "auroc", "AUROC (%)"),
    ]
    hdr_fill = PatternFill("solid", fgColor="1F4E78")
    hdr_font = Font(bold=True, color="FFFFFF")
    ours_fill = PatternFill("solid", fgColor="E2EFDA")
    pos_fill = PatternFill("solid", fgColor="C6EFCE")
    neg_fill = PatternFill("solid", fgColor="FFC7CE")
    bold = Font(bold=True)
    thin = Side(style="thin", color="D9D9D9")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    all_arms = ("teacher_ce", "student_ce", *p.ARMS)
    ds_list = list(p.DATASETS.keys())

    for ws, metric, title in sheets:
        ws.append([f"P300/SSVEP Per-Window Independent 4-Block WCC + CW-KD — {title}"])
        ws["A1"].font = Font(bold=True, size=13)
        ws.append([NOTE])
        ws.append([])

        headers = ["Teacher", "Student", "Method", *ds_list, "Mean"]
        ws.append(headers)
        r_hdr = ws.max_row
        for c in range(1, len(headers) + 1):
            cell = ws.cell(r_hdr, c)
            cell.fill = hdr_fill
            cell.font = hdr_font
            cell.alignment = Alignment(horizontal="center")

        for t in p.TEACHERS:
            for s in p.STUDENTS:
                arm_vals = {}
                for arm in all_arms:
                    vals = [summary["cells"][f"{ds}|{t}|{s}"][metric][arm] for ds in ds_list]
                    valid = [v for v in vals if v is not None]
                    mean_v = float(np.mean(valid)) if valid and len(valid) == len(vals) else (float(np.mean(valid)) if valid else None)
                    arm_vals[arm] = vals + [mean_v]
                    row = [p.NAMES[t], p.NAMES[s], LABELS[arm]] + [round(v, 2) if v is not None else None for v in arm_vals[arm]]
                    ws.append(row)
                    rr = ws.max_row
                    for c in range(1, len(row) + 1):
                        cell = ws.cell(rr, c)
                        cell.border = border
                        if arm == p.ARMS[-1]:
                            cell.fill = ours_fill
                            cell.font = bold
                # 3 delta rows directly below Ours: vs Direct fc KD, vs Aux-FC, vs Student CE
                for d_label, ctrl in [
                    ("Δ vs Direct fc KD", "direct_fc_kd"),
                    ("Δ vs Aux-FC", "aux_fc_folded"),
                    ("Δ vs Student CE", "student_ce"),
                ]:
                    dvals = [
                        (arm_vals[p.ARMS[-1]][i] - arm_vals[ctrl][i])
                        if (arm_vals[p.ARMS[-1]][i] is not None and arm_vals[ctrl][i] is not None)
                        else None
                        for i in range(len(ds_list) + 1)
                    ]
                    ws.append([p.NAMES[t], p.NAMES[s], d_label] + [round(v, 2) if v is not None else None for v in dvals])
                    rr = ws.max_row
                    for c in range(1, len(headers) + 1):
                        cell = ws.cell(rr, c)
                        cell.border = border
                        if c >= 4 and dvals[c - 4] is not None:
                            cell.fill = pos_fill if dvals[c - 4] > 0 else neg_fill

        # Bottom summary rollup across all 27 cells
        ws.append([])
        ws.append(["Rollup", "Scope", "Method", *ds_list, "All27 Mean"])
        r_hdr2 = ws.max_row
        for c in range(1, len(headers) + 1):
            ws.cell(r_hdr2, c).fill = hdr_fill
            ws.cell(r_hdr2, c).font = hdr_font
        rollup_vals = {}
        for arm in all_arms:
            vals = [summary["rollups"][metric][ds][arm] for ds in ds_list]
            all27 = summary["rollups"][metric]["all27"][arm]
            rollup_vals[arm] = vals + [all27]
            ws.append(["All", "Mean", LABELS[arm]] + [round(v, 2) if v is not None else None for v in rollup_vals[arm]])
            rr = ws.max_row
            for c in range(1, len(headers) + 1):
                ws.cell(rr, c).border = border
                if arm == p.ARMS[-1]:
                    ws.cell(rr, c).fill = ours_fill
                    ws.cell(rr, c).font = bold
        for d_label, ctrl in [
            ("Δ vs Direct fc KD", "direct_fc_kd"),
            ("Δ vs Aux-FC", "aux_fc_folded"),
            ("Δ vs Student CE", "student_ce"),
        ]:
            dvals = [
                (rollup_vals[p.ARMS[-1]][i] - rollup_vals[ctrl][i])
                if (rollup_vals[p.ARMS[-1]][i] is not None and rollup_vals[ctrl][i] is not None)
                else None
                for i in range(len(ds_list) + 1)
            ]
            ws.append(["All", "Delta", d_label] + [round(v, 2) if v is not None else None for v in dvals])
            rr = ws.max_row
            for c in range(1, len(headers) + 1):
                cell = ws.cell(rr, c)
                cell.border = border
                if c >= 4 and dvals[c - 4] is not None:
                    cell.fill = pos_fill if dvals[c - 4] > 0 else neg_fill

        for col, w in zip("ABCDEFG", [14, 12, 26, 16, 16, 16, 14]):
            ws.column_dimensions[col].width = w
    wb.save(path)


def export(frozen, require_complete=False):
    records, folding, teacher_refs = collect(frozen)
    parity = verify_parity(frozen, required=require_complete)
    if require_complete and len(records) != 2772:
        raise ValueError(f"Expected 2772 verified runs, found {len(records)}")

    all_arms = ("teacher_ce", "student_ce", *p.ARMS)
    cells, rollups = {}, {m: {} for m in METRICS}
    for ds in p.DATASETS:
        for t in p.TEACHERS:
            for s in p.STUDENTS:
                key = f"{ds}|{t}|{s}"
                cells[key] = {}
                for m in METRICS:
                    cells[key][m] = {arm: cell_mean(records, ds, t, s, arm, m) for arm in all_arms}
                    cells[key][m]["deltas"] = {
                        ctrl: paired_delta(records, ds, t, s, ctrl, m)
                        for ctrl in ("teacher_ce", "student_ce", "direct_fc_kd", "aux_fc_folded")
                    }

    def avg_cells(filter_fn, m, arm):
        vals = [cells[k][m][arm] for k in cells if filter_fn(*k.split("|")) and cells[k][m][arm] is not None]
        expected = sum(1 for k in cells if filter_fn(*k.split("|")) and not (m == "auroc" and k.startswith("Nakanishi2015")))
        return float(np.mean(vals)) if expected > 0 and len(vals) == expected else None

    scopes = (
        [(ds, lambda d, t, s, target=ds: d == target) for ds in p.DATASETS]
        + [(f"teacher:{p.NAMES[tc]}", lambda d, t, s, target=tc: t == target) for tc in p.TEACHERS]
        + [(f"student:{p.NAMES[st]}", lambda d, t, s, target=st: s == target) for st in p.STUDENTS]
        + [("all27", lambda d, t, s: True)]
    )
    for m in METRICS:
        for scope_name, fn in scopes:
            rollups[m][scope_name] = {arm: avg_cells(fn, m, arm) for arm in all_arms}

    wins = {}
    for ctrl in ("teacher_ce", "student_ce", "direct_fc_kd", "aux_fc_folded"):
        w = t_cnt = l = 0
        for k in cells:
            vw, vc = cells[k]["balanced_accuracy"][p.ARMS[-1]], cells[k]["balanced_accuracy"][ctrl]
            if vw is None or vc is None:
                continue
            if vw > vc:
                w += 1
            elif vw < vc:
                l += 1
            else:
                t_cnt += 1
        wins[ctrl] = dict(win=w, tie=t_cnt, loss=l)

    summary = dict(
        status="COMPLETE" if len(records) == 2772 else "IN_PROGRESS",
        verified_trainings=len(records),
        expected_trainings=2772,
        zero_kd_checks=len(parity),
        frozen_sha256=p.digest(frozen),
        folding_summary=dict(
            completed=len(folding), expected=1512,
            max_abs_logit_diff=max((g["max_abs_logit_diff"] for g in folding), default=0.0),
            differing_predictions=sum(g["differing_predictions"] for g in folding),
            extra_parameters=sum(g["extra_parameters"] for g in folding),
        ),
        teacher_references=teacher_refs,
        bca_wins=wins,
        cells=cells,
        rollups=rollups,
    )

    p.REPORT.mkdir(parents=True, exist_ok=True)
    p.write(p.REPORT / "summary.json", summary)

    lines = [
        "# P300/SSVEP: Per-Window Independent 4-Block WCC + Class-Weighted KD (27-cell)",
        "",
        f"Status: {summary['status']}. Verified trainings {len(records)}/2772; zero-KD checks {len(parity)}/9.",
        "",
        NOTE,
        "",
        f"Frozen identity: `{p.digest(frozen)}`. Artifacts: `{p.ROOT}`.",
        "",
    ]
    for m, title in METRICS.items():
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| Dataset | Teacher | Student | Teacher CE | Student CE | Direct fc KD (CW) | Aux-FC Folded (CW) | WCC PerWin-Pack (Ours) |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|")
        for ds in p.DATASETS:
            for t in p.TEACHERS:
                for s in p.STUDENTS:
                    c = cells[f"{ds}|{t}|{s}"][m]
                    lines.append(f"| {ds} | {p.NAMES[t]} | {p.NAMES[s]} | {_fmt(c['teacher_ce'])} | {_fmt(c['student_ce'])} | {_fmt(c['direct_fc_kd'])} | {_fmt(c['aux_fc_folded'])} | {_fmt(c[p.ARMS[-1]])} |")
        lines.append("")
        lines.append("Equal-cell rollups:")
        lines.append("")
        lines.append("| Scope | Teacher CE | Student CE | Direct fc KD (CW) | Aux-FC Folded (CW) | WCC PerWin-Pack (Ours) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for scope_name, _ in scopes:
            r = rollups[m][scope_name]
            lines.append(f"| {scope_name} | {_fmt(r['teacher_ce'])} | {_fmt(r['student_ce'])} | {_fmt(r['direct_fc_kd'])} | {_fmt(r['aux_fc_folded'])} | {_fmt(r[p.ARMS[-1]])} |")
        lines.append("")

    lines.append("## Verification")
    lines.append("")
    lines.append(f"Folding: `{summary['folding_summary']}`.")
    lines.append(f"BCA win/tie/loss vs controls: `{wins}`.")
    (p.REPORT / "report.md").write_text("\n".join(lines) + "\n")

    with (p.REPORT / "summary.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "teacher", "student", "metric", *all_arms])
        for ds in p.DATASETS:
            for t in p.TEACHERS:
                for s in p.STUDENTS:
                    for m in METRICS:
                        c = cells[f"{ds}|{t}|{s}"][m]
                        w.writerow([ds, p.NAMES[t], p.NAMES[s], m] + [c[a] for a in all_arms])

    write_excel(p.REPORT / "p300_ssvep_wcc_perwin_27cell_3seed_colored.xlsx", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    frozen = p.read(p.ROOT / "frozen.json")
    p.verify_frozen(frozen)
    export(frozen, require_complete=args.require_complete)


if __name__ == "__main__":
    main()
