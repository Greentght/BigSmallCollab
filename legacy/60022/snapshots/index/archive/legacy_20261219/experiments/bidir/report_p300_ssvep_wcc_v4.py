"""Strict retained-prediction audit and 27-cell, three-seed BCA/Accuracy/AUROC reports."""
from __future__ import annotations
from experiments.bidir import p300_ssvep_wcc_v4_protocol as p

import argparse
import csv
import math

import numpy as np
from scipy.stats import t as student_t

LABELS = dict(teacher_ce="Teacher CE", student_ce="Student CE", direct_fc_kd="Direct fc KD",
              aux_fc_folded="Aux-FC Folded", wcc_unified_pack4_v4_folded="WCC v4 Folded")
METRICS = dict(balanced_accuracy="Balanced Accuracy (%)", accuracy="Accuracy (%)", auroc="AUROC (%)")
NOTE = ("Within-subject fixed first-per-class few-shot splits; P300 session 0train. "
        "5% BNCI2014008, 10% BNCI2014009, 80% Nakanishi2015. "
        "Equal-weight subjects within seed, then equal-weight seeds 666,667,668. "
        "Paired two-sided t 95% intervals average seeds within subject first; unadjusted for multiplicity. "
        "P300 CE weights use calibration labels only in every arm. Target=0 for P300 AUROC. "
        "All training: 100 epochs; frozen MI v4 KD settings, no cross-paradigm hyperparameter tuning. "
        "A one-token CBraMod/LaBraM P300 backbone supplies one valid teacher window broadcast to four student windows; "
        "SSVEP supplies four temporal tokens. NeuroGPT packs 11/7 P300 or 54 SSVEP tokens into four windows. "
        "The WCC readout is an average-feature linear classifier; temporal localization is not established.")


def interval(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("CI requires finite, independent subject-level values")
    mean = float(values.mean())
    radius = float(student_t.ppf(.975, len(values)-1) * values.std(ddof=1) / math.sqrt(len(values)))
    return dict(mean=mean, low=mean-radius, high=mean+radius, subjects=len(values))


def verify_parity(frozen, required=False):
    checks = []
    for ds in p.DATASETS:
        spec = dict(dataset=ds, subject=1, seed=666)
        for model in p.STUDENTS:
            path = p.group_folder(spec)/"parity"/model
            if not (path/"completion.json").exists():
                if required:
                    raise ValueError(f"Missing zero-KD parity: {path}")
                continue
            done = p.read(path/"completion.json")
            if any(p.sha256(path/n) != done[n] for n in ("evaluation.json", "predictions.npz")):
                raise ValueError("Parity completion hash mismatch")
            record = p.read(path/"evaluation.json")
            baseline = p.validate_run(p.run_folder(spec, model, "student_ce"), frozen, spec, model, "student_ce")
            if (record["frozen_sha256"] != p.digest(frozen) or record["spec"] != spec
                    or record["model"] != model or record["kd_weight"] != 0.
                    or record["initial_model_sha256"] != baseline["initial_model_sha256"]):
                raise ValueError("Parity identity mismatch")
            with np.load(path/"predictions.npz", allow_pickle=False) as a, np.load(
                    p.run_folder(spec, model, "student_ce")/"predictions.npz", allow_pickle=False) as b:
                if not all(np.array_equal(a[k], b[k]) for k in ("logits", "prediction", "uids", "y")):
                    raise ValueError("Zero-KD parity must reproduce CE scores and predictions exactly")
            checks.append(dict(dataset=ds, student=model, differing_predictions=0, max_abs_logit_diff=0., path=str(path)))
    return checks


def comparison_fill(value, teacher, baseline):
    if any(x is None for x in (value, teacher, baseline)):
        return None
    if value > teacher and value > baseline:
        return "FFC7CE"
    if value > teacher:
        return "C6EFCE"
    if value > baseline:
        return "FFF2CC"
    return None


def collect(frozen):
    records = {}
    folding, teacher_references = [], 0
    for spec in p.groups():
        for model, arm, teacher in p.records(spec):
            path = p.run_folder(spec, model, arm, teacher)
            row = p.validate_run(path, frozen, spec, model, arm, teacher)
            if row is None:
                continue
            if row["split_identity"] != frozen["splits"][f"{spec['dataset']}:{spec['subject']}"]:
                raise ValueError("Resolved split/CE weight identity changed")
            if row["resolved_parameters"] != frozen["parameters"]["methods"][arm]["models"][model]:
                raise ValueError("Actual optimizer values differ from frozen method entry")
            if row["resolved_module"] != frozen["parameters"]["methods"][arm].get("module", frozen["parameters"]["module"]):
                raise ValueError("Actual KD parameters differ from the method's frozen entry")
            if row["cpu_threads"] != 1 or row["interop_threads"] != 1 or row["num_workers"] or row["nice"] < 10:
                raise ValueError("Training resource redline violated")
            if (any(v != "1" for v in row["thread_environment"].values())
                    or row["environment"].get("matmul_allow_tf32") is not False
                    or row["environment"].get("cudnn_allow_tf32") is not False):
                raise ValueError("Thread or full-FP32 execution contract violated")
            if teacher:
                reference = p.validate_run(p.run_folder(spec, teacher, "teacher_ce"), frozen, spec, teacher, "teacher_ce")
                baseline = p.validate_run(p.run_folder(spec, model, "student_ce"), frozen, spec, model, "student_ce")
                if reference is None or baseline is None:
                    raise ValueError("Missing matched CE reference")
                if row["initial_model_sha256"] != baseline["initial_model_sha256"]:
                    raise ValueError("Student initialization differs across arms")
                if row["teacher_predictions_sha256"] != p.sha256(p.run_folder(spec, teacher, "teacher_ce")/"predictions.npz"):
                    raise ValueError("Teacher CE predictions differ across student pairings")
                teacher_references += 1
            key = (spec["dataset"], model, arm, teacher, spec["subject"], spec["seed"])
            records[key] = {**row, "path":str(path)}
            if row["folding"]:
                folding.append(row["folding"])
    cells = []
    for ds, subjects in p.DATASETS.items():
        for teacher in p.TEACHERS:
            for student in p.STUDENTS:
                cell = dict(dataset=ds, teacher=teacher, student=student, arms={}, paired_deltas={})
                subject_means = {}
                for arm in LABELS:
                    model = teacher if arm == "teacher_ce" else student
                    peer = teacher if arm in p.ARMS else None
                    entries = [records.get((ds, model, arm, peer, s, z))
                               for s in range(1, subjects+1) for z in p.SEEDS]
                    complete = all(e is not None for e in entries)
                    result = dict(complete=complete, completed=sum(e is not None for e in entries), expected=subjects*3,
                                  metrics={m:None for m in METRICS}, seed_means={}, subject_means={},
                                  sources=[e["path"] for e in entries if e])
                    if complete:
                        for metric in METRICS:
                            if metric == "auroc" and ds == "Nakanishi2015":
                                continue
                            values = np.array([e["metrics"][metric] for e in entries]).reshape(subjects, 3)
                            result["metrics"][metric] = float(values.mean(axis=0).mean())
                            result["seed_means"][metric] = dict(zip(map(str,p.SEEDS), values.mean(axis=0).tolist()))
                            result["subject_means"][metric] = values.mean(axis=1).tolist()
                            subject_means[arm, metric] = values.mean(axis=1)
                    cell["arms"][arm] = result
                for ref in ("teacher_ce", "student_ce", "direct_fc_kd", "aux_fc_folded"):
                    cell["paired_deltas"][ref] = {}
                    for metric in METRICS:
                        a, b = subject_means.get((p.ARMS[-1], metric)), subject_means.get((ref, metric))
                        ci = interval(a-b) if a is not None and b is not None else None
                        if ci:
                            delta = a-b
                            ci.update(subject_win=int(np.count_nonzero(delta>0)), subject_tie=int(np.count_nonzero(delta==0)),
                                      subject_loss=int(np.count_nonzero(delta<0)))
                        cell["paired_deltas"][ref][metric] = ci
                controls = ("student_ce", "direct_fc_kd", "aux_fc_folded")
                deltas = [cell["paired_deltas"][ref]["balanced_accuracy"] for ref in controls]
                decision = "inconclusive_pending"
                if all(d is not None for d in deltas):
                    seed_stable = all(all(cell["arms"][p.ARMS[-1]]["seed_means"]["balanced_accuracy"][str(z)] >
                        cell["arms"][ref]["seed_means"]["balanced_accuracy"][str(z)] for z in p.SEEDS) for ref in controls)
                    decision = ("retain_supported_transfer" if all(d["low"]>0 for d in deltas) and seed_stable
                                else "negative_transfer" if any(d["high"]<0 for d in deltas) else "inconclusive")
                cell["predeclared_decision"] = decision
                cells.append(cell)
    parity = verify_parity(frozen)
    rollups = {}
    scopes = ([(d, [c for c in cells if c["dataset"] == d]) for d in p.DATASETS]
              + [("teacher:"+p.NAMES[t], [c for c in cells if c["teacher"]==t]) for t in p.TEACHERS]
              + [("student:"+p.NAMES[s], [c for c in cells if c["student"]==s]) for s in p.STUDENTS]
              + [("all27", cells)])
    for scope, selected in scopes:
        rollups[scope] = {}
        for metric in METRICS:
            applicable = [c for c in selected if metric != "auroc" or c["dataset"] != "Nakanishi2015"]
            rollups[scope][metric] = {}
            for arm in LABELS:
                vals = [c["arms"][arm]["metrics"][metric] for c in applicable]
                rollups[scope][metric][arm] = float(np.mean(vals)) if vals and all(v is not None for v in vals) else None
    win_tie_loss = {}
    for ref in ("teacher_ce", "student_ce", "direct_fc_kd", "aux_fc_folded"):
        pairs = [(c["arms"][p.ARMS[-1]]["metrics"]["balanced_accuracy"], c["arms"][ref]["metrics"]["balanced_accuracy"]) for c in cells]
        valid = [(a,b) for a,b in pairs if a is not None and b is not None]
        win_tie_loss[ref] = dict(win=sum(a>b for a,b in valid), tie=sum(a==b for a,b in valid),
                                 loss=sum(a<b for a,b in valid), complete_cells=len(valid), expected_cells=27)
    return dict(frozen_sha256=p.digest(frozen), artifact_root=str(p.ROOT), note=NOTE, cells=cells, rollups=rollups,
                win_tie_loss_bca=win_tie_loss, completed_trainings=len(records), expected_trainings=2772,
                complete=len(records)==2772 and len(parity)==9, parity=parity,
                teacher_pairing_references_verified=teacher_references,
                folding=dict(completed=len(folding), expected=1512,
                    max_abs_logit_diff=max((r["max_abs_logit_diff"] for r in folding), default=None),
                    differing_predictions=sum(r["differing_predictions"] for r in folding),
                    extra_parameters=sum(r["extra_parameters"] for r in folding),
                    extra_inference_flops=sum(r["extra_inference_flops"] for r in folding)),
                compute_seconds=sum(r["wall_seconds"] for r in records.values()))


def workbook(summary, path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    book = Workbook()
    book.remove(book.active)
    lookup = {(c["dataset"], c["teacher"], c["student"]):c for c in summary["cells"]}
    for teacher in p.TEACHERS:
        for metric, title in METRICS.items():
            sheet = book.create_sheet(p.NAMES[teacher] + "_" + {"balanced_accuracy":"BCA", "accuracy":"Accuracy", "auroc":"AUROC"}[metric])
            sheet.sheet_view.showGridLines = False
            sheet.append(["student", "method", *p.DATASETS])
            for cell in sheet[1]:
                cell.fill = PatternFill("solid", fgColor="1F4E78")
                cell.font = Font(bold=True, color="FFFFFF")
            sheet.append([p.NAMES[teacher], "Teacher CE", *[lookup[d,teacher,p.STUDENTS[0]]["arms"]["teacher_ce"]["metrics"][metric] for d in p.DATASETS]])
            for cell in sheet[2]:
                cell.fill = PatternFill("solid", fgColor="FAC090")
            for student in p.STUDENTS:
                for arm in ("student_ce", *p.ARMS):
                    sheet.append([p.NAMES[student], "none" if arm=="student_ce" else LABELS[arm],
                                  *[lookup[d,teacher,student]["arms"][arm]["metrics"][metric] for d in p.DATASETS]])
                    row = sheet.max_row
                    for col, ds in enumerate(p.DATASETS, 3):
                        cell = sheet.cell(row, col)
                        ref = lookup[ds,teacher,student]["arms"]
                        fill = "93CDDD" if arm == "student_ce" else comparison_fill(cell.value, ref["teacher_ce"]["metrics"][metric], ref["student_ce"]["metrics"][metric])
                        if fill:
                            cell.fill = PatternFill("solid", fgColor=fill)
            for row in sheet.iter_rows():
                for cell in row:
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                    if cell.row > 1 and cell.column >= 3:
                        cell.number_format = "0.00"
            sheet.append([])
            for color, meaning in [("FFF2CC", "Greater than matched Student CE only"),
                                   ("C6EFCE", "Greater than Teacher CE only"), ("FFC7CE", "Greater than both matched references")]:
                sheet.append([meaning])
                sheet.cell(sheet.max_row,1).fill = PatternFill("solid", fgColor=color)
                sheet.merge_cells(start_row=sheet.max_row, start_column=1, end_row=sheet.max_row, end_column=5)
            for text in (title+"; strict > comparisons; equality is not a win.", NOTE,
                         "Unavailable/incomplete three-seed results remain blank. SSVEP AUROC is not applicable.",
                         f"Completed formal trainings: {summary['completed_trainings']}/2772; zero-KD checks: {len(summary['parity'])}/9."):
                sheet.append([text])
                sheet.merge_cells(start_row=sheet.max_row, start_column=1, end_row=sheet.max_row, end_column=5)
                sheet.cell(sheet.max_row,1).alignment = Alignment(horizontal="left", wrap_text=True, vertical="top")
                sheet.row_dimensions[sheet.max_row].height = 78 if text==NOTE else 32
            for col, width in dict(A=22, B=28, C=25, D=25, E=25).items():
                sheet.column_dimensions[col].width = width
            sheet.freeze_panes = "C2"
    book.save(path)


def fmt(value):
    return "—" if value is None else f"{value:.2f}"


def export(frozen=None, require_complete=False):
    frozen = frozen or p.read(p.ROOT/"frozen.json")
    p.verify_frozen(frozen)
    summary = collect(frozen)
    if require_complete and not summary["complete"]:
        raise ValueError("Cannot publish a complete benchmark with missing subjects/seeds or parity")
    p.REPORT.mkdir(parents=True, exist_ok=True)
    p.write(p.require_report_output(p.REPORT/"summary.json"), summary)
    fields = ["dataset", "teacher", "student", "method", "completed", "expected", *METRICS,
              "BCA_delta_vs_student_ce", "BCA_CI_low", "BCA_CI_high"]
    with p.require_report_output(p.REPORT/"summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for cell in summary["cells"]:
            for arm, result in cell["arms"].items():
                row = {k:cell[k] for k in ("dataset", "teacher", "student")}
                row.update(method=LABELS[arm], completed=result["completed"], expected=result["expected"])
                row.update({m:(f"{v:.2f}" if v is not None else "") for m,v in result["metrics"].items()})
                ci = cell["paired_deltas"]["student_ce"]["balanced_accuracy"] if arm == p.ARMS[-1] else None
                if ci:
                    row.update(BCA_delta_vs_student_ce=ci["mean"], BCA_CI_low=ci["low"], BCA_CI_high=ci["high"])
                writer.writerow(row)
    lines = ["# P300/SSVEP: frozen WCC Unified-Pack4 v4 transfer", "",
             f"Status: {'COMPLETE' if summary['complete'] else 'INCOMPLETE — pending values remain blank'}. "
             f"Verified trainings {summary['completed_trainings']}/2772; zero-KD checks {len(summary['parity'])}/9.", "", NOTE, "",
             f"Frozen identity: `{summary['frozen_sha256']}`. Artifacts: `{p.ROOT}`.", ""]
    for metric, title in METRICS.items():
        lines += [f"## {title}", "", "| Dataset | Teacher | Student | Teacher CE | Student CE | Direct fc KD | Aux-FC Folded | WCC v4 Folded |",
                  "|---|---|---|---:|---:|---:|---:|---:|"]
        for cell in summary["cells"]:
            lines.append("| " + " | ".join([cell["dataset"], p.NAMES[cell["teacher"]], p.NAMES[cell["student"]],
                         *[fmt(cell["arms"][a]["metrics"][metric]) for a in LABELS]]) + " |")
        lines += ["", "Equal-cell rollups:", "", "| Scope | Teacher CE | Student CE | Direct fc KD | Aux-FC Folded | WCC v4 Folded |", "|---|---:|---:|---:|---:|---:|"]
        for scope, values in summary["rollups"].items():
            lines.append("| " + " | ".join([scope, *[fmt(values[metric][a]) for a in LABELS]]) + " |")
        lines += ["", "Paired WCC minus control differences (percentage points; subject means over three seeds):", "",
                  "| Dataset | Teacher | Student | Control | Delta | 95% CI |", "|---|---|---|---|---:|---|"]
        for cell in summary["cells"]:
            for ref, values in cell["paired_deltas"].items():
                ci = values[metric]
                lines.append("| " + " | ".join([cell["dataset"], p.NAMES[cell["teacher"]], p.NAMES[cell["student"]], LABELS[ref],
                    fmt(ci["mean"]) if ci else "—", f"[{ci['low']:.2f}, {ci['high']:.2f}]" if ci else "—"]) + " |")
        lines.append("")
    lines += ["## Verification and limitations", "", f"Folding: `{summary['folding']}`.", "",
              f"Canonical teacher prediction references verified across student pairings: {summary['teacher_pairing_references_verified']}.", "",
              f"BCA cell win/tie/loss counts for WCC: `{summary['win_tie_loss_bca']}`.", "",
              f"Total measured formal worker training/evaluation time: {summary['compute_seconds']/3600:.2f} worker-hours (queue waits excluded).", "",
              "Mechanism decision: this is a predeclared zero-retuning performance transfer experiment. "
              "It cannot by itself establish causal temporal localization or justify stacking other modules. "
              "WCC is retained as transfer evidence only if paired gains over CE and both KD controls are stable across subjects and seeds; "
              "negative or uncertain differences remain negative or inconclusive. No result is used to change the locked recipe."]
    lines += ["", "| Dataset | Teacher | Student | Predeclared decision |", "|---|---|---|---|"]
    for cell in summary["cells"]:
        lines.append("| " + " | ".join([cell["dataset"], p.NAMES[cell["teacher"]], p.NAMES[cell["student"]], cell["predeclared_decision"]]) + " |")
    p.require_report_output(p.REPORT/"report.md").write_text("\n".join(lines)+"\n")
    workbook(summary, p.require_report_output(p.REPORT/"p300_ssvep_wcc_v4_27cell_3seed_colored.xlsx"))
    print(f"[REPORT] {summary['completed_trainings']}/2772 trainings, complete={summary['complete']}: {p.REPORT}", flush=True)
    return summary


if __name__ == "__main__":
    p.torch.set_num_threads(1)
    if p.torch.get_num_interop_threads() != 1:
        p.torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true")
    export(require_complete=parser.parse_args().require_complete)
