"""Export calibration-only Stage 1 metrics and a compact comparison workbook."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t as student_t

from experiments.bidir import queue_wcc_stage1_shared_residual as queue
from experiments.bidir import wcc_stage1_shared_residual_protocol as protocol
from experiments.storage import require_report_output


METRICS = (
    ("accuracy_percent", "Accuracy (%)"),
    ("balanced_accuracy_percent", "BCA (%)"),
    ("auroc_percent", "P300 AUROC (%)"),
)
COLORS = {"both": "FFC7CE", "teacher": "C6EFCE", "student": "FFF2CC",
          "teacher_row": "FAC090", "baseline_row": "93CDDD"}


def _aggregate(values):
    """Equal-weight subjects per seed, then equal-weight the three seed means."""
    if not values:
        return {"mean": None, "std_over_seed_means": None, "subjects": 0,
                "seeds": list(protocol.SEEDS), "seed_means": {str(seed): None for seed in protocol.SEEDS}}
    by_seed = {}
    by_subject = {}
    for (subject, seed), score in values.items():
        if score is not None:
            by_seed.setdefault(seed, []).append(float(score))
            by_subject.setdefault(subject, []).append(float(score))
    if set(by_seed) != set(protocol.SEEDS):
        return {"mean": None, "std_over_seed_means": None, "subjects": len(by_subject),
                "seeds": list(protocol.SEEDS), "seed_means": {str(seed): None for seed in protocol.SEEDS}}
    seed_means = {str(seed): float(np.mean(by_seed[seed])) for seed in protocol.SEEDS}
    return {
        "mean": float(np.mean(list(seed_means.values()))),
        "std_over_seed_means": float(np.std(list(seed_means.values()), ddof=1)),
        "subjects": len(by_subject), "seeds": list(protocol.SEEDS), "seed_means": seed_means,
    }


def _paired_delta(method_values, reference_values):
    paired = {}
    for subject in range(max(protocol.SUBJECTS.values())):
        method = [method_values.get((subject, seed)) for seed in protocol.SEEDS]
        ref = [reference_values.get((subject, seed)) for seed in protocol.SEEDS]
        if any(value is None for value in method + ref):
            continue
        paired[subject] = float(np.mean(method) - np.mean(ref))
    if len(paired) < 2:
        return {"mean": None, "ci95_low": None, "ci95_high": None, "subjects": len(paired)}
    values = np.asarray(list(paired.values()), dtype=np.float64)
    mean = float(values.mean())
    sem = float(values.std(ddof=1) / math.sqrt(len(values)))
    radius = float(student_t.ppf(0.975, len(values) - 1) * sem)
    return {"mean": mean, "ci95_low": mean - radius, "ci95_high": mean + radius,
            "subjects": len(values)}


def collect(frozen):
    if len(protocol.groups()) != 108:
        raise ValueError("Unexpected formal group count")
    bucket = {}
    completeness = {}
    for spec in protocol.groups():
        if not queue._complete(spec, frozen):
            raise ValueError(f"Incomplete verified calibration-only group: {spec}")
        path = protocol.group_folder(spec) / "group_summary.json"
        group = protocol.read_json(path)
        if (group.get("spec") != spec
                or group.get("evaluation_scope") != "inner_validation_only"
                or group.get("outer_test_access") is not False):
            raise ValueError("Outer-test isolation record is missing")
        protocol.validate_group_summary(group)
        completeness[spec["dataset"]] = completeness.get(spec["dataset"], 0) + 1
        teacher_values = group["teacher_probe_results"]
        for teacher, result in teacher_values.items():
            for metric, _label in METRICS:
                native = result["native_metrics"].get(metric)
                if native is not None:
                    key = (spec["dataset"], teacher, "teacher", "native", metric)
                    bucket.setdefault(key, {})[(spec["subject"], spec["seed"])] = native
                for probe, info in result["metrics"].items():
                    score = info["metrics"].get(metric)
                    if score is not None:
                        key = (spec["dataset"], teacher, "teacher", probe, metric)
                        bucket.setdefault(key, {})[(spec["subject"], spec["seed"])] = score
        for method_key, result in group["student_results"].items():
            if "/" not in method_key:
                student, method = method_key, "none"
                teacher = None
            else:
                teacher, student, method = method_key.split("/", 2)
            for metric, _label in METRICS:
                score = result["metrics"].get(metric)
                if score is not None:
                    key = (spec["dataset"], teacher or "all", student, method, metric)
                    bucket.setdefault(key, {})[(spec["subject"], spec["seed"])] = score
    expected = {dataset: count * 3 for dataset, count in protocol.SUBJECTS.items()}
    if completeness != expected:
        raise ValueError(f"Dataset group coverage differs: {completeness} != {expected}")
    return bucket


def summarize(bucket):
    summary = {}
    for key, values in bucket.items():
        dataset, teacher, student, method, metric = key
        agg = _aggregate(values)
        if student != "teacher" and method != "none":
            baseline = bucket.get((dataset, "all", student, "none", metric), {})
            teacher_ref = bucket.get((dataset, teacher, "teacher", "native", metric), {})
            agg["delta_vs_student_ce"] = _paired_delta(values, baseline)
            agg["delta_vs_teacher_native"] = _paired_delta(values, teacher_ref)
        summary["|".join(key)] = agg
    return summary


def _rows_for_metric(metric, bucket):
    datasets = list(protocol.SUBJECTS)
    columns = [(dataset, teacher) for dataset in datasets
               for teacher in protocol.TEACHERS_BY_DATASET[dataset]]
    rows = []
    for teacher in sorted({t for values in protocol.TEACHERS_BY_DATASET.values() for t in values}):
        row = {"student": teacher, "method": "teacher_native", "kind": "teacher"}
        for dataset, column_teacher in columns:
            values = bucket.get((dataset, column_teacher, "teacher", "native", metric), {})
            row[(dataset, column_teacher)] = _aggregate(values)["mean"] if teacher == column_teacher else None
        rows.append(row)
    for student in protocol.STUDENTS:
        row = {"student": student, "method": "none", "kind": "baseline"}
        for dataset, teacher in columns:
            values = bucket.get((dataset, "all", student, "none", metric), {})
            row[(dataset, teacher)] = _aggregate(values)["mean"]
        rows.append(row)
        for teacher in sorted({t for values in protocol.TEACHERS_BY_DATASET.values() for t in values}):
            for method in ("shared_w_orig_ref", "shared_w_disjoint_5x", "shared_w_disjoint_20x",
                           "perwin_pack_1x", "perwin_pack_5x", "perwin_pack_10x", "perwin_pack_20x",
                           "shared_res_r0_1x", "shared_res_r0_5x", "shared_res_r0_10x", "shared_res_r0_20x",
                           "shared_res_r1e2_1x", "shared_res_r1e2_5x", "shared_res_r1e2_10x", "shared_res_r1e2_20x",
                           "shared_res_r1e1_1x", "shared_res_r1e1_5x", "shared_res_r1e1_10x", "shared_res_r1e1_20x",
                           "sr_student_only_r1e2_5x", "sr_teacher_only_r1e2_5x"):
                row = {"student": student, "method": f"{teacher}/{method}", "kind": "method",
                       "teacher": teacher, "arm": method}
                for dataset, column_teacher in columns:
                    values = bucket.get((dataset, teacher, student, method, metric), {})
                    row[(dataset, column_teacher)] = _aggregate(values)["mean"] if teacher == column_teacher else None
                rows.append(row)
    return columns, rows


def export_workbook(bucket, destination):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    book = Workbook()
    book.remove(book.active)
    headers_by_metric = {}
    for metric, label in METRICS[:2]:
        sheet = book.create_sheet(label.replace(" (%)", ""))
        columns, rows = _rows_for_metric(metric, bucket)
        headers = ["student", "method", *[f"{dataset}/{teacher}" for dataset, teacher in columns]]
        headers_by_metric[label] = headers
        sheet.sheet_view.showGridLines = False
        sheet.freeze_panes = "C2"
        sheet.append(headers)
        for cell in sheet[1]:
            cell.fill = PatternFill("solid", fgColor="1F4E78")
            cell.font = Font(color="FFFFFF", bold=True)
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for row in rows:
            line = [row["student"], row["method"]]
            line.extend(row.get(column) for column in columns)
            sheet.append([value if value is not None else "" for value in line])
            row_number = sheet.max_row
            for col in range(1, len(headers) + 1):
                cell = sheet.cell(row_number, col)
                cell.alignment = Alignment(horizontal="center", vertical="center")
                if col >= 3 and isinstance(cell.value, (float, int)):
                    cell.number_format = "0.00"
                if row["kind"] == "teacher":
                    cell.fill = PatternFill("solid", fgColor=COLORS["teacher_row"])
                elif row["kind"] == "baseline":
                    cell.fill = PatternFill("solid", fgColor=COLORS["baseline_row"])
            if row["kind"] == "method":
                for j, (dataset, teacher) in enumerate(columns, start=3):
                    value = row.get((dataset, teacher))
                    if value is None:
                        continue
                    student_ref = _aggregate(bucket.get((dataset, "all", row["student"], "none", metric), {}))["mean"]
                    teacher_ref = _aggregate(bucket.get((dataset, teacher, "teacher", "native", metric), {}))["mean"]
                    if student_ref is None or teacher_ref is None:
                        continue
                    color = ("both" if value > student_ref and value > teacher_ref else
                             "student" if value > student_ref else "teacher" if value > teacher_ref else None)
                    if color:
                        sheet.cell(row_number, j).fill = PatternFill("solid", fgColor=COLORS[color])
        note_row = sheet.max_row + 2
        sheet.merge_cells(start_row=note_row, start_column=1, end_row=note_row, end_column=len(headers))
        note = sheet.cell(note_row, 1)
        note.value = (
            "Aggregation: equal-weight mean across subjects within each seed, then mean over seeds 666, 667, 668. "
            "All scores use inner validation from the source calibration split; outer-test data are not loaded or evaluated. "
            "Teacher and student CE references use the same dataset, subject, seed and validation trials."
        )
        note.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
        note.font = Font(italic=True, size=9)
        legend_row = note_row + 2
        for col, (key, text_value) in enumerate((
            ("student", "Greater than matched student CE"),
            ("teacher", "Greater than teacher native reference"),
            ("both", "Greater than both references"),
        ), start=1):
            cell = sheet.cell(legend_row, col, text_value)
            cell.fill = PatternFill("solid", fgColor=COLORS[key])
            cell.alignment = Alignment(wrap_text=True, horizontal="center")
        sheet.column_dimensions["A"].width = 18
        sheet.column_dimensions["B"].width = 42
        for col in range(3, len(headers) + 1):
            sheet.column_dimensions[sheet.cell(1, col).column_letter].width = 17
        sheet.row_dimensions[1].height = 34
        sheet.row_dimensions[note_row].height = 42
    # Preserve a compact teacher-probe score/norm inventory in the same workbook.
    teacher_sheet = book.create_sheet("Teacher probes")
    teacher_headers = ["dataset", "teacher", "probe", "Accuracy (%)", "BCA (%)",
                       "shared norm", "residual norm", "residual/shared", "per-window residual norms"]
    teacher_sheet.append(teacher_headers)
    teacher_sheet.sheet_view.showGridLines = False
    for cell in teacher_sheet[1]:
        cell.fill = PatternFill("solid", fgColor="1F4E78")
        cell.font = Font(color="FFFFFF", bold=True)
    probe_keys = ["probe_shared", "probe_perwin", "probe_sr_r0", "probe_sr_r1e2", "probe_sr_r1e1"]
    for dataset in protocol.SUBJECTS:
        for teacher in protocol.TEACHERS_BY_DATASET[dataset]:
            for probe in probe_keys:
                row_values = {}
                for metric, _label in METRICS[:2]:
                    row_values[metric] = _aggregate(bucket.get((dataset, teacher, "teacher", probe, metric), {}))["mean"]
                norm_values = []
                for spec in protocol.groups():
                    if spec["dataset"] != dataset:
                        continue
                    result = protocol.read_json(protocol.group_folder(spec) / "group_summary.json")
                    info = result["teacher_probe_results"][teacher]["metrics"][probe]
                    norm_values.append(info["residual_norm_stats"])
                norm = {key: float(np.mean([item[key] for item in norm_values]))
                        for key in ("shared_norm", "residual_norm", "res_to_shared_ratio")}
                per_window = np.asarray([item["per_window_res_norms"] for item in norm_values], dtype=np.float64).mean(0)
                teacher_sheet.append([dataset, teacher, probe, row_values["accuracy_percent"],
                                      row_values["balanced_accuracy_percent"], norm["shared_norm"],
                                      norm["residual_norm"], norm["res_to_shared_ratio"],
                                      json.dumps(per_window.tolist(), separators=(",", ":"))])
    teacher_sheet.freeze_panes = "D2"
    for col, width in enumerate((18, 16, 20, 16, 14, 14, 16, 17, 36), start=1):
        teacher_sheet.column_dimensions[teacher_sheet.cell(1, col).column_letter].width = width
    for row in teacher_sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(horizontal="center", vertical="center")
            if cell.column in range(4, 9) and isinstance(cell.value, (int, float)):
                cell.number_format = "0.00"
    destination.parent.mkdir(parents=True, exist_ok=True)
    book.save(destination)
    return headers_by_metric


def main():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    frozen = protocol.read_json(protocol.ARTIFACT_ROOT / "frozen.json")
    protocol.verify_frozen(frozen)
    bucket = collect(frozen)
    summary = summarize(bucket)
    report_dir = require_report_output(protocol.REPORT_ROOT / "summary.json").parent
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "summary.json"
    protocol.write_json(json_path, {
        "experiment": "wcc_stage1_shared_residual_v1",
        "frozen_sha256": protocol.digest(frozen), "evaluation_scope": "inner_validation_only",
        "aggregation": "equal subject mean within seed, then equal mean over seeds 666,667,668",
        "datasets": list(protocol.SUBJECTS), "subjects": protocol.SUBJECTS,
        "primary_metrics": {"BNCI2014001": "Accuracy (%)", "BNCI2014004": "Accuracy (%)",
                            "BNCI2014008": "Balanced Accuracy (%)", "Nakanishi2015": "Balanced Accuracy (%)"},
        "results": summary,
    })
    csv_path = require_report_output(report_dir / "summary.csv")
    fields = ["dataset", "teacher", "student", "method", "metric", "mean_percent",
              "std_over_seed_means", "subjects", "seeds", "delta_vs_student_ce",
              "delta_vs_teacher_native", "aggregation", "evaluation_scope"]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for key, value in sorted(summary.items()):
            dataset, teacher, student, method, metric = key.split("|")
            writer.writerow({
                "dataset": dataset, "teacher": teacher, "student": student, "method": method,
                "metric": metric, "mean_percent": value["mean"],
                "std_over_seed_means": value["std_over_seed_means"], "subjects": value["subjects"],
                "seeds": "666,667,668", "delta_vs_student_ce": value.get("delta_vs_student_ce"),
                "delta_vs_teacher_native": value.get("delta_vs_teacher_native"),
                "aggregation": "subject mean per seed, then seed mean", "evaluation_scope": "inner_validation",
            })
    xlsx_path = require_report_output(report_dir / "wcc_stage1_shared_residual_summary.xlsx")
    export_workbook(bucket, xlsx_path)
    print(json.dumps({"json": str(json_path), "csv": str(csv_path), "xlsx": str(xlsx_path),
                      "summary_rows": len(summary), "evaluation_scope": "inner_validation_only"}, sort_keys=True))


if __name__ == "__main__":
    main()
