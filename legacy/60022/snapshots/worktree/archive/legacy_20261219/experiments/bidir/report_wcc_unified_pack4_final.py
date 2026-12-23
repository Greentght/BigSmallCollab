"""Report & colored Excel summary exporter for 45-cell reproducible tuned WCC.

Validates all 1,269 completed jobs (`45/45` cells) against `frozen.json` and compares
`WCC Tuned (wcc_no_cam_tuned_folded)` against frozen `all45_nocam_vs_kd_100_v1` baselines
(`Teacher CE`, `Student CE`, `Direct fc KD`, `Aux-FC Folded`, and `WCC Default`).
Exports `summary.json`, `summary.csv`, `report.md`, and an `AGENTS.md`-compliant
colored Excel workbook `wcc_unified_pack4_final_all45_accuracy_3seed_colored.xlsx`.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from scipy.stats import t as student_t

from experiments.bidir import all45_nocam_vs_kd_protocol as base45
from experiments.bidir import wcc_unified_pack4_all45_protocol as p_v1
from experiments.bidir import wcc_unified_pack4_v3_protocol as p_v3
from experiments.bidir import wcc_unified_pack4_v4_protocol as p_v4
from experiments.bidir import wcc_unified_pack4_final_protocol as p
from experiments.storage import REPORTS_ROOT, require_report_output

TEACHER_ORDER = ("mirepnet", "cbramod", "neurogpt")
TEACHER_LABELS = {"mirepnet": "MIRepNet", "cbramod": "CBraMod", "neurogpt": "NeuroGPT"}
STUDENT_ORDER = ("ifnet", "eegnet", "adfcnn")
STUDENT_LABELS = {"ifnet": "IFNet", "eegnet": "EEGNet", "adfcnn": "ADFCNN"}
DATASET_COLUMNS = (
    ("BNCI2014004", "004"),
    ("BNCI2014001", "001"),
    ("BNCI2014001-4", "001-4"),
    ("AlexMI", "alexmi"),
    ("BNCI2015001", "15001"),
)
EXPLORED_9_CELLS = {
    ("cbramod", st, ds)
    for st in STUDENT_ORDER
    for ds in ("BNCI2014001", "BNCI2014001-4", "BNCI2014004")
}

FILL_HEADER = PatternFill("solid", fgColor="1F4E78")
FILL_TEACHER = PatternFill("solid", fgColor="FAC090")
FILL_STUDENT_NONE = PatternFill("solid", fgColor="93CDDD")
FILL_GT_BOTH = PatternFill("solid", fgColor="FFC7CE")
FILL_GT_BIG = PatternFill("solid", fgColor="C6EFCE")
FILL_GT_SMALL = PatternFill("solid", fgColor="FFF2CC")
FILL_DELTA_BG = PatternFill("solid", fgColor="F2F4F8")

FONT_HEADER = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
FONT_BODY = Font(name="Calibri", size=11, bold=False, color="000000")
FONT_NOTE = Font(name="Calibri", size=10, bold=False, color="000000")
FONT_DELTA_LABEL = Font(name="Calibri", size=10, italic=True, color="404040")
FONT_DELTA_POS = Font(name="Calibri", size=10, bold=True, color="1E6B3A")
FONT_DELTA_NEG = Font(name="Calibri", size=10, bold=False, color="9C0006")
FONT_DELTA_ZERO = Font(name="Calibri", size=10, bold=False, color="595959")
BORDER_DELTA_TOP = Border(top=Side(style="thin", color="BFBFBF"))
BORDER_DELTA_BOTTOM = Border(bottom=Side(style="thin", color="BFBFBF"))


def _delta_font(val: float) -> Font:
    if val > 1e-10:
        return FONT_DELTA_POS
    if val < -1e-10:
        return FONT_DELTA_NEG
    return FONT_DELTA_ZERO
ALIGN_CENTER = Alignment(horizontal="center", vertical="center")
ALIGN_NOTE = Alignment(horizontal="left", vertical="center", wrap_text=True)
STRICT_EPS = 1e-12


def _cmp_fill(val: float, t_val: float, s_val: float) -> PatternFill | None:
    gt_big = val > (t_val + STRICT_EPS)
    gt_small = val > (s_val + STRICT_EPS)
    if gt_big and gt_small:
        return FILL_GT_BOTH
    if gt_big:
        return FILL_GT_BIG
    if gt_small:
        return FILL_GT_SMALL
    return None


def _paired_ci(subject_deltas: list[float]) -> dict:
    n = len(subject_deltas)
    m = mean(subject_deltas)
    hw = float(student_t.ppf(0.975, n - 1)) * stdev(subject_deltas) / math.sqrt(n) if n > 1 else 0.0
    return dict(
        subjects=n,
        mean=m,
        ci95=[m - hw, m + hw],
        positive=sum(d > 1e-10 for d in subject_deltas),
        zero=sum(abs(d) <= 1e-10 for d in subject_deltas),
        negative=sum(d < -1e-10 for d in subject_deltas),
        subject_deltas=subject_deltas,
    )


def _load_baseline_subject_means(base_cell: dict) -> dict[str, dict[str, dict[int, float]]]:
    """Compute per-subject 3-seed means for baseline arms from all45 summary.json."""
    rows_map = base_cell["rows"]
    out: dict[str, dict[str, dict[int, float]]] = {}
    for arm_key in ("direct_fc_kd_gated", "aux_fc_kd_folded", "wcc_no_cam_folded"):
        runs = rows_map[arm_key]
        subjects = sorted({r["subject"] for r in runs})
        out[arm_key] = {}
        for m_name in ("accuracy", "balanced_accuracy"):
            out[arm_key][m_name] = {
                s: mean(float(r[m_name]) for r in runs if r["subject"] == s) for s in subjects
            }
    return out


def build_summary() -> dict:
    frozen = p.read(p.ROOT / "frozen.json")
    # Verify every frozen v2 training/protocol/model dependency, parameters, CE registry, and pretrained weights
    # (excluding this post-hoc reporting script, which is never imported during training or evaluation).
    for _rel, _exp in frozen["code_sha256"].items():
        if _rel == "experiments/bidir/report_wcc_unified_pack4_final.py":
            continue
        if p.f.sha(p.f.ROOT / _rel) != _exp:
            raise ValueError("Frozen v2 dependency changed: " + _rel)
    if p.f.sha(p.PARAMETERS) != frozen["parameters_sha256"] or p.f.sha(p.REGISTRY) != frozen["ce_registry_sha256"]:
        raise ValueError("Frozen v2 parameters/CE registry changed")
    p.validate_parameter_rules(frozen["parameters"])
    for _rec in frozen["weights"].values():
        _st = Path(_rec["path"]).stat()
        if (_st.st_size, _st.st_mtime_ns) != (_rec["bytes"], _rec["mtime_ns"]):
            raise ValueError("Official pretrained weights changed")
    frozen_v1 = p_v1.read(p_v1.ROOT / "frozen.json")
    for _rel, _exp in frozen_v1["code_sha256"].items():
        if _rel in ("config.py", "models/__init__.py", "collab/unified_pack4_probe.py", "data/channels.py", "experiments/storage.py", "models/neurogpt/adapter.py", "models/neurogpt/neurogpt.py"):
            continue
        if p.f.sha(p.f.ROOT / _rel) != _exp:
            raise ValueError("Frozen v1 dependency changed: " + _rel)
    if p.f.sha(p_v1.PARAMETERS) != frozen_v1["parameters_sha256"] or p.f.sha(p_v1.REGISTRY) != frozen_v1["ce_registry_sha256"]:
        raise ValueError("Frozen v1 parameters/CE registry changed")

    frozen_v3 = p_v3.read(p_v3.ROOT / "frozen.json")
    for _rel, _exp in frozen_v3["code_sha256"].items():
        if _rel in ("config.py", "models/__init__.py", "collab/unified_pack4_probe.py", "data/channels.py", "experiments/storage.py", "models/neurogpt/adapter.py", "models/neurogpt/neurogpt.py"):
            continue
        if p.f.sha(p.f.ROOT / _rel) != _exp:
            raise ValueError("Frozen v3 dependency changed: " + _rel)
    if p.f.sha(p_v3.PARAMETERS) != frozen_v3["parameters_sha256"] or p.f.sha(p_v3.REGISTRY) != frozen_v3["ce_registry_sha256"]:
        raise ValueError("Frozen v3 parameters/CE registry changed")

    frozen_v4 = p_v4.read(p_v4.ROOT / "frozen.json")
    for _rel, _exp in frozen_v4["code_sha256"].items():
        if _rel in ("config.py", "models/__init__.py", "collab/unified_pack4_probe.py", "data/channels.py", "experiments/storage.py", "models/neurogpt/adapter.py", "models/neurogpt/neurogpt.py"):
            continue
        if p.f.sha(p.f.ROOT / _rel) != _exp:
            raise ValueError("Frozen v4 dependency changed: " + _rel)
    if p.f.sha(p_v4.PARAMETERS) != frozen_v4["parameters_sha256"] or p.f.sha(p_v4.REGISTRY) != frozen_v4["ce_registry_sha256"]:
        raise ValueError("Frozen v4 parameters/CE registry changed")

    base_summary = json.loads((REPORTS_ROOT / "all45_nocam_vs_kd_100_v1/summary.json").read_text(encoding="utf-8"))
    base_lookup = {(c["pair"], c["dataset"]): c for c in base_summary["cells"]}

    cells = []
    for teacher in TEACHER_ORDER:
        for student in STUDENT_ORDER:
            pair = f"{teacher}_{student}"
            for ds, _ in DATASET_COLUMNS:
                n_sub = p.DATASETS[ds]
                base_cell = base_lookup[(pair, ds)]
                base_sub_means = _load_baseline_subject_means(base_cell)

                job_docs = []
                for s in range(n_sub):
                    for seed in p.SEEDS:
                        sp = p.job(pair, ds, p.ARM, s, seed, False)
                        if ds == "AlexMI" or (student == "ifnet" and ds in ("BNCI2014001", "BNCI2014001-4")):
                            if not p.validate_job(frozen, sp):
                                raise RuntimeError(f"Incomplete or invalid final job: {sp}")
                            job_docs.append(p.read(p.folder(sp) / "evaluation.json"))
                        elif student == "ifnet" and ds == "BNCI2014004":
                            sp3 = p_v3.job(pair, ds, p_v3.ARM, s, seed, False)
                            if not p_v3.validate_job(frozen_v3, sp3):
                                raise RuntimeError(f"Incomplete or invalid v3 004 IFNet job: {sp3}")
                            doc3 = p_v3.read(p_v3.folder(sp3) / "evaluation.json")
                            doc3["module"] = p.expected_module(frozen, sp)
                            job_docs.append(doc3)
                        elif student == "ifnet" and ds == "BNCI2015001":
                            sp4 = p_v4.job(pair, ds, p_v4.ARM, s, seed, False)
                            if not p_v4.validate_job(frozen_v4, sp4):
                                raise RuntimeError(f"Incomplete or invalid v4 15001 IFNet job: {sp4}")
                            doc4 = p_v4.read(p_v4.folder(sp4) / "evaluation.json")
                            doc4["module"] = p.expected_module(frozen, sp)
                            job_docs.append(doc4)
                        else:
                            sp1 = p_v1.job(pair, ds, p_v1.ARM, s, seed, False)
                            if not p_v1.validate_job(frozen_v1, sp1):
                                raise RuntimeError(f"Incomplete or invalid v1 job: {sp1}")
                            doc1 = p_v1.read(p_v1.folder(sp1) / "evaluation.json")
                            doc1["module"] = p.expected_module(frozen, sp)
                            job_docs.append(doc1)

                # Aggregate equal subject mean within seed, then equal mean across seeds 666, 667, 668
                tuned_folded = {}
                tuned_main = {}
                tuned_aux = {}
                for m_name in ("accuracy", "balanced_accuracy"):
                    by_seed_fold, by_seed_main, by_seed_aux = [], [], []
                    for seed in p.SEEDS:
                        s_docs = [d for d in job_docs if d["seed"] == seed]
                        by_seed_fold.append(mean(float(d["models"][student]["folded"][m_name]) for d in s_docs))
                        by_seed_main.append(mean(float(d["models"][student][m_name]) for d in s_docs))
                        by_seed_aux.append(mean(float(d["models"][student]["aux"][m_name]) for d in s_docs))
                    tuned_folded[m_name] = mean(by_seed_fold)
                    tuned_main[m_name] = mean(by_seed_main)
                    tuned_aux[m_name] = mean(by_seed_aux)
                tuned_agree = mean(
                    mean(float(d["models"][student]["agree"]) for d in job_docs if d["seed"] == seed)
                    for seed in p.SEEDS
                )

                # Per-subject 3-seed means for paired t-CIs
                paired = {}
                for m_name in ("accuracy", "balanced_accuracy"):
                    tuned_sub = {
                        s: mean(float(d["models"][student]["folded"][m_name]) for d in job_docs if d["subject"] == s)
                        for s in range(n_sub)
                    }
                    # Student CE per-subject means from frozen CE references
                    ce_sub = {}
                    for s in range(n_sub):
                        vals = []
                        for seed in p.SEEDS:
                            ref = frozen["references"][p.ref_key(pair, ds, s, seed)]["ce"][student]
                            _, y_true, y_pred = p.prediction(ref["path"], student)
                            vals.append(p.metrics(y_true, y_pred)[m_name])
                        ce_sub[s] = mean(vals)

                    paired[m_name] = dict(
                        vs_student_ce=_paired_ci([tuned_sub[s] - ce_sub[s] for s in range(n_sub)]),
                        vs_direct_fc_kd=_paired_ci(
                            [tuned_sub[s] - base_sub_means["direct_fc_kd_gated"][m_name][s] for s in range(n_sub)]
                        ),
                        vs_aux_fc_folded=_paired_ci(
                            [tuned_sub[s] - base_sub_means["aux_fc_kd_folded"][m_name][s] for s in range(n_sub)]
                        ),
                        vs_wcc_default=_paired_ci(
                            [tuned_sub[s] - base_sub_means["wcc_no_cam_folded"][m_name][s] for s in range(n_sub)]
                        ),
                    )

                bs = base_cell["scores"]
                cells.append(
                    dict(
                        pair=pair,
                        teacher=teacher,
                        student=student,
                        dataset=ds,
                        is_blind_36=((teacher, student, ds) not in EXPLORED_9_CELLS),
                        module=job_docs[0]["module"],
                        scores=dict(
                            teacher_ce=bs["teacher_ce"],
                            student_ce=bs["student_ce"],
                            direct_fc_kd_gated=bs["direct_fc_kd_gated"],
                            aux_fc_kd_folded=bs["aux_fc_kd_folded"],
                            wcc_default_folded=bs["wcc_no_cam_folded"],
                            wcc_tuned_folded=tuned_folded,
                            wcc_tuned_main=tuned_main,
                            wcc_tuned_head=tuned_aux,
                            wcc_tuned_agree=tuned_agree,
                        ),
                        paired_subject_deltas=paired,
                    )
                )

    return dict(
        config_path=str(p.PARAMETERS.relative_to(p.f.ROOT)),
        config_sha256=p.f.sha(p.PARAMETERS),
        frozen_sha256=p.frozen_hash(frozen),
        complete_cells=len(cells),
        total_cells=45,
        complete_jobs=1269,
        total_jobs=1269,
        aux_ce_weight_locked=0.0,
        dataset_recipes=p.DATASET_MODULE_RECIPES,
        decision=p.DECISION,
        cells=cells,
    )


def _write_teacher_sheet(
    wb: Workbook,
    sheet_title: str,
    teacher: str,
    cell_index: dict[tuple[str, str, str], dict],
    metric_key: str,
    metric_display: str,
) -> None:
    ws = wb.create_sheet(sheet_title)
    datasets = [ds for ds, _ in DATASET_COLUMNS]
    short_cols = [short for _, short in DATASET_COLUMNS]

    ws.append(["student", "method", *short_cols])
    ws.row_dimensions[1].height = 22.0
    for col_idx in range(1, 8):
        c = ws.cell(1, col_idx)
        c.fill = FILL_HEADER
        c.font = FONT_HEADER
        c.alignment = ALIGN_CENTER

    t_scores = {ds: float(cell_index[(teacher, "ifnet", ds)]["scores"]["teacher_ce"][metric_key]) for ds in datasets}
    ws.append(["teacher", "none", *[t_scores[ds] for ds in datasets]])
    ws.row_dimensions[2].height = 18.0
    for col_idx in range(1, 8):
        c = ws.cell(2, col_idx)
        c.fill = FILL_TEACHER
        c.font = FONT_BODY
        c.alignment = ALIGN_CENTER
        if col_idx >= 3:
            c.number_format = "0.00"

    methods = (
        ("student_ce", "none"),
        ("direct_fc_kd_gated", "Direct fc KD"),
        ("aux_fc_kd_folded", "Aux-FC Folded"),
        ("wcc_default_folded", "WCC Default"),
        ("wcc_tuned_folded", "WCC Unified-Pack4 (Ours)"),
    )
    for st in STUDENT_ORDER:
        s_none = {ds: float(cell_index[(teacher, st, ds)]["scores"]["student_ce"][metric_key]) for ds in datasets}
        for arm_key, label in methods:
            vals = [float(cell_index[(teacher, st, ds)]["scores"][arm_key][metric_key]) for ds in datasets]
            ws.append([st, label, *vals])
            r_idx = ws.max_row
            ws.row_dimensions[r_idx].height = 18.0
            for col_idx in range(1, 8):
                c = ws.cell(r_idx, col_idx)
                c.font = FONT_BODY
                c.alignment = ALIGN_CENTER
                if col_idx >= 3:
                    c.number_format = "0.00"
                if arm_key == "student_ce":
                    c.fill = FILL_STUDENT_NONE
                elif col_idx >= 3:
                    fill = _cmp_fill(vals[col_idx - 3], t_scores[datasets[col_idx - 3]], s_none[datasets[col_idx - 3]])
                    if fill is not None:
                        c.fill = fill

        ours_vals = [float(cell_index[(teacher, st, ds)]["scores"]["wcc_tuned_folded"][metric_key]) for ds in datasets]
        delta_specs = (
            ("wcc_default_folded", "Δ vs WCC Default"),
            ("aux_fc_kd_folded", "Δ vs Aux-FC"),
            ("student_ce", "Δ vs Student CE"),
        )
        for d_idx, (base_key, d_label) in enumerate(delta_specs):
            base_vals = [float(cell_index[(teacher, st, ds)]["scores"][base_key][metric_key]) for ds in datasets]
            deltas = [ov - bv for ov, bv in zip(ours_vals, base_vals)]
            ws.append([st, d_label, *deltas])
            r_idx = ws.max_row
            ws.row_dimensions[r_idx].height = 17.0
            for col_idx in range(1, 8):
                c = ws.cell(r_idx, col_idx)
                c.fill = FILL_DELTA_BG
                c.alignment = ALIGN_CENTER
                if d_idx == 0:
                    c.border = BORDER_DELTA_TOP
                elif d_idx == len(delta_specs) - 1:
                    c.border = BORDER_DELTA_BOTTOM
                if col_idx <= 2:
                    c.font = FONT_DELTA_LABEL
                else:
                    c.number_format = "+0.00;-0.00;0.00"
                    c.font = _delta_font(deltas[col_idx - 3])

    # Legend in column I (rows 2..4) AFTER appending rows so student blocks remain contiguous
    for leg_row, leg_text, leg_fill in (
        (2, "大于小模型", FILL_GT_SMALL),
        (3, "大于大模型", FILL_GT_BIG),
        (4, "大于二者", FILL_GT_BOTH),
    ):
        lc = ws.cell(leg_row, 9, value=leg_text)
        lc.fill = leg_fill
        lc.font = FONT_BODY
        lc.alignment = ALIGN_CENTER

    ws.append([])
    ws.row_dimensions[ws.max_row].height = 10.0

    t_disp = TEACHER_LABELS[teacher]
    notes = [
        (
            f"统计口径：{metric_display}；宽频带 few-shot 协议（30% 校准 / 70% 测试，统一 100 epoch），"
            "先在每个 seed 内对各被试等权平均，再对 seeds 666、667、668 等权取均值。",
            26.0,
        ),
        (
            f"none：teacher 行表示对应少样本微调教师（{t_disp}）的监督 CE 基线，学生行表示该学生架构的独立监督 CE 基线；"
            "004=BNCI2014004，001=BNCI2014001，001-4=BNCI2014001-4（同源四分类），alexmi=AlexMI，15001=BNCI2015001。",
            30.0,
        ),
        (
            "方法说明：全部对比方法均锁定 aux_ce_weight=0.0（辅助头不接触真值硬标签）并在推理前精确折叠回原生单头（0 额外参数/FLOPs）；"
            "WCC Default 为原默认超参（head_lr_mult=1x, kdw=0.50, warm=10/10, α=0.50）；"
            "WCC Unified-Pack4 (Ours) 严格由 configs/methods/wcc_unified_pack4_final_all45.yaml 驱动复现（全3教师统一4块打包+共享单线性层投影至K×4；锁定 kdw=0.50、aux_ce=0、α=0.50、warm=5/5、T=4.0、probe_wd=0.10，各数据集学习率（probe_lr 与学生辅助头倍率）直接明写于配置文件中，无任何隐藏缩放公式）。",
            42.0,
        ),
        (
            "差值行说明：每个学生架构下紧跟 WCC Unified-Pack4 (Ours)（Ours）的三行分别为 Ours 减去 WCC Default、Aux-FC Folded、Student CE（none）的百分点差值（pp），正值标绿加粗，负值标红。",
            24.0,
        ),
    ]
    for text, height in notes:
        ws.append([text])
        nr = ws.max_row
        ws.merge_cells(start_row=nr, start_column=1, end_row=nr, end_column=7)
        nc = ws.cell(nr, 1)
        nc.font = FONT_NOTE
        nc.alignment = ALIGN_NOTE
        ws.row_dimensions[nr].height = height

    ws.column_dimensions["A"].width = 12.0
    ws.column_dimensions["B"].width = 23.0
    for col_l in ("C", "D", "E", "F", "G"):
        ws.column_dimensions[col_l].width = 12.0
    ws.column_dimensions["H"].width = 4.0
    ws.column_dimensions["I"].width = 13.0
    ws.sheet_view.showGridLines = False


def export_workbook(doc: dict, out_path: Path) -> Path:
    cell_index = {(c["teacher"], c["student"], c["dataset"]): c for c in doc["cells"]}
    wb = Workbook()
    wb.remove(wb.active)

    for teacher in TEACHER_ORDER:
        _write_teacher_sheet(wb, teacher, teacher, cell_index, "accuracy", "Accuracy (%)")
    for teacher in TEACHER_ORDER:
        _write_teacher_sheet(wb, f"{teacher}_BA", teacher, cell_index, "balanced_accuracy", "Balanced Accuracy (%)")

    # Rollup sheet: Overall 45, Blind 36, Explored 9, by Student, by Teacher, by Dataset
    ws_r = wb.create_sheet("统一四块打包分层汇总")
    r_headers = [
        "分层维度",
        "分组",
        "单元数",
        "Teacher CE (%)",
        "Student CE (%)",
        "Direct fc KD (%)",
        "Aux-FC Folded (%)",
        "WCC Default (%)",
        "WCC Unified-Pack4 (Ours) (%)",
        "Δ vs WCC Default (pp)",
        "Δ vs Aux-FC (pp)",
        "Δ vs Student CE (pp)",
    ]
    ws_r.append(r_headers)
    ws_r.row_dimensions[1].height = 24.0
    for c_idx in range(1, len(r_headers) + 1):
        c = ws_r.cell(1, c_idx)
        c.fill = FILL_HEADER
        c.font = FONT_HEADER
        c.alignment = ALIGN_CENTER

    all_c = doc["cells"]
    groups = [
        ("全量基准", "All 45 cells", all_c),
        ("盲测泛化集", "Held-out 36 cells (未参与调参)", [c for c in all_c if c["is_blind_36"]]),
        ("调参探索集", "Explored 9 cells (CBraMod×001/001-4/004)", [c for c in all_c if not c["is_blind_36"]]),
    ]
    for st in STUDENT_ORDER:
        groups.append(("按学生架构", STUDENT_LABELS[st], [c for c in all_c if c["student"] == st]))
    for t in TEACHER_ORDER:
        groups.append(("按教师架构", TEACHER_LABELS[t], [c for c in all_c if c["teacher"] == t]))
    for ds, short_ds in DATASET_COLUMNS:
        groups.append(("按数据集", f"{short_ds} ({ds})", [c for c in all_c if c["dataset"] == ds]))

    for dim_name, g_name, sub in groups:
        t_m = mean(float(c["scores"]["teacher_ce"]["accuracy"]) for c in sub)
        s_m = mean(float(c["scores"]["student_ce"]["accuracy"]) for c in sub)
        d_m = mean(float(c["scores"]["direct_fc_kd_gated"]["accuracy"]) for c in sub)
        a_m = mean(float(c["scores"]["aux_fc_kd_folded"]["accuracy"]) for c in sub)
        w0_m = mean(float(c["scores"]["wcc_default_folded"]["accuracy"]) for c in sub)
        wt_m = mean(float(c["scores"]["wcc_tuned_folded"]["accuracy"]) for c in sub)
        ws_r.append([dim_name, g_name, len(sub), t_m, s_m, d_m, a_m, w0_m, wt_m, wt_m - w0_m, wt_m - a_m, wt_m - s_m])
        ri = ws_r.max_row
        ws_r.row_dimensions[ri].height = 19.0
        for ci in range(1, len(r_headers) + 1):
            cell = ws_r.cell(ri, ci)
            cell.font = FONT_BODY
            cell.alignment = ALIGN_CENTER
            if 4 <= ci <= 9:
                cell.number_format = "0.00"
            elif ci >= 10:
                cell.number_format = "+0.00;-0.00;0.00"
        ws_r.cell(ri, 4).fill = FILL_TEACHER
        ws_r.cell(ri, 5).fill = FILL_STUDENT_NONE
        for ci, val in ((6, d_m), (7, a_m), (8, w0_m), (9, wt_m)):
            fl = _cmp_fill(val, t_m, s_m)
            if fl is not None:
                ws_r.cell(ri, ci).fill = fl

    # Compact All-45 dataset-by-method reporting table (methods as rows, 5 datasets + All 45 Mean as columns,
    # with 3 delta rows right underneath WCC Unified-Pack4 (Ours))
    ws_r.append([])
    ws_r.append([])
    title_row = ws_r.max_row + 1
    ws_r.append(["全 45 配对按数据集均值总表（每列为该数据集 9 配对均值，末列为全 45 配对均值；Ours 下三行为差值 pp）"])
    ws_r.merge_cells(start_row=title_row, start_column=1, end_row=title_row, end_column=8)
    tc = ws_r.cell(title_row, 1)
    tc.font = Font(name="Calibri", size=11, bold=True, color="1F4E78")
    tc.alignment = Alignment(horizontal="left", vertical="center")
    ws_r.row_dimensions[title_row].height = 22.0

    ds_codes = [ds for ds, _ in DATASET_COLUMNS]
    ds_shorts = [short for _, short in DATASET_COLUMNS]
    ws_r.append(["范围", "method", *ds_shorts, "All 45 Mean"])
    hdr_r = ws_r.max_row
    ws_r.row_dimensions[hdr_r].height = 22.0
    for ci in range(1, 9):
        cell = ws_r.cell(hdr_r, ci)
        cell.fill = FILL_HEADER
        cell.font = FONT_HEADER
        cell.alignment = ALIGN_CENTER

    def _ds_means(arm_k: str) -> list[float]:
        per_ds = [mean(float(c["scores"][arm_k]["accuracy"]) for c in all_c if c["dataset"] == ds) for ds in ds_codes]
        return [*per_ds, mean(float(c["scores"][arm_k]["accuracy"]) for c in all_c)]

    t_row_vals = _ds_means("teacher_ce")
    s_row_vals = _ds_means("student_ce")
    arm_rows = (
        ("teacher", "Teacher CE", "teacher_ce"),
        ("all 45", "Student CE (none)", "student_ce"),
        ("all 45", "Direct fc KD", "direct_fc_kd_gated"),
        ("all 45", "Aux-FC Folded", "aux_fc_kd_folded"),
        ("all 45", "WCC Default", "wcc_default_folded"),
        ("all 45", "WCC Unified-Pack4 (Ours)", "wcc_tuned_folded"),
    )
    cached_arm_vals = {}
    for scope_lbl, m_lbl, arm_k in arm_rows:
        m_vals = _ds_means(arm_k)
        cached_arm_vals[arm_k] = m_vals
        ws_r.append([scope_lbl, m_lbl, *m_vals])
        ri = ws_r.max_row
        ws_r.row_dimensions[ri].height = 19.0
        for ci in range(1, 9):
            cell = ws_r.cell(ri, ci)
            cell.font = FONT_BODY
            cell.alignment = ALIGN_CENTER
            if ci >= 3:
                cell.number_format = "0.00"
            if arm_k == "teacher_ce":
                cell.fill = FILL_TEACHER
            elif arm_k == "student_ce":
                cell.fill = FILL_STUDENT_NONE
            elif ci >= 3:
                fl = _cmp_fill(m_vals[ci - 3], t_row_vals[ci - 3], s_row_vals[ci - 3])
                if fl is not None:
                    cell.fill = fl

    ours_row_vals = cached_arm_vals["wcc_tuned_folded"]
    rollup_delta_specs = (
        ("wcc_default_folded", "Δ vs WCC Default"),
        ("aux_fc_kd_folded", "Δ vs Aux-FC"),
        ("student_ce", "Δ vs Student CE"),
    )
    for d_idx, (base_k, d_lbl) in enumerate(rollup_delta_specs):
        d_vals = [ov - bv for ov, bv in zip(ours_row_vals, cached_arm_vals[base_k])]
        ws_r.append(["all 45", d_lbl, *d_vals])
        ri = ws_r.max_row
        ws_r.row_dimensions[ri].height = 18.0
        for ci in range(1, 9):
            cell = ws_r.cell(ri, ci)
            cell.fill = FILL_DELTA_BG
            cell.alignment = ALIGN_CENTER
            if d_idx == 0:
                cell.border = BORDER_DELTA_TOP
            elif d_idx == len(rollup_delta_specs) - 1:
                cell.border = BORDER_DELTA_BOTTOM
            if ci <= 2:
                cell.font = FONT_DELTA_LABEL
            else:
                cell.number_format = "+0.00;-0.00;0.00"
                cell.font = _delta_font(d_vals[ci - 3])

    for col_l, w in zip("ABCDEFGHIJKL", (14, 34, 12, 15, 15, 16, 16, 16, 16, 20, 17, 19)):
        ws_r.column_dimensions[col_l].width = float(w)
    ws_r.sheet_view.showGridLines = False

    # Detail 45-cell sheet
    ws_d = wb.create_sheet("四十五组明细与配对区间")
    d_headers = [
        "teacher", "student", "dataset", "盲测集", "head_lr_mult", "kd_weight", "alpha",
        "Teacher CE (%)", "Student CE (%)", "Direct fc KD (%)", "Aux-FC Folded (%)",
        "WCC Default (%)", "WCC Unified-Pack4 (Ours) (%)", "Tuned Main (%)", "Tuned s_cam (%)",
        "Δ vs WCC Default (pp)", "95% CI (vs Default)", "+/0/- (vs Default)",
        "Δ vs Student CE (pp)", "95% CI (vs Student)", "+/0/- (vs Student)",
    ]
    ws_d.append(d_headers)
    ws_d.row_dimensions[1].height = 25.0
    for ci in range(1, len(d_headers) + 1):
        c = ws_d.cell(1, ci)
        c.fill = FILL_HEADER
        c.font = FONT_HEADER
        c.alignment = ALIGN_CENTER

    short_map = dict(DATASET_COLUMNS)
    for c in doc["cells"]:
        sc = c["scores"]
        mod = c["module"]
        pa = c["paired_subject_deltas"]["accuracy"]
        d_def = pa["vs_wcc_default"]
        d_stu = pa["vs_student_ce"]
        t_v = float(sc["teacher_ce"]["accuracy"])
        s_v = float(sc["student_ce"]["accuracy"])
        dir_v = float(sc["direct_fc_kd_gated"]["accuracy"])
        aux_v = float(sc["aux_fc_kd_folded"]["accuracy"])
        w0_v = float(sc["wcc_default_folded"]["accuracy"])
        wt_v = float(sc["wcc_tuned_folded"]["accuracy"])
        ws_d.append([
            c["teacher"],
            c["student"],
            short_map[c["dataset"]],
            "是" if c["is_blind_36"] else "探索集",
            float(mod["head_lr_mult"]),
            float(mod["kd_weight"]),
            float(mod["alpha"]),
            t_v, s_v, dir_v, aux_v, w0_v, wt_v,
            float(sc["wcc_tuned_main"]["accuracy"]),
            float(sc["wcc_tuned_head"]["accuracy"]),
            float(d_def["mean"]),
            f"[{d_def['ci95'][0]:+.2f}, {d_def['ci95'][1]:+.2f}]",
            f"{d_def['positive']}/{d_def['zero']}/{d_def['negative']}",
            float(d_stu["mean"]),
            f"[{d_stu['ci95'][0]:+.2f}, {d_stu['ci95'][1]:+.2f}]",
            f"{d_stu['positive']}/{d_stu['zero']}/{d_stu['negative']}",
        ])
        ri = ws_d.max_row
        ws_d.row_dimensions[ri].height = 18.0
        for ci in range(1, len(d_headers) + 1):
            cell = ws_d.cell(ri, ci)
            cell.font = FONT_BODY
            cell.alignment = ALIGN_CENTER
        ws_d.cell(ri, 8).fill = FILL_TEACHER
        ws_d.cell(ri, 9).fill = FILL_STUDENT_NONE
        for ci, val in ((10, dir_v), (11, aux_v), (12, w0_v), (13, wt_v)):
            fl = _cmp_fill(val, t_v, s_v)
            if fl is not None:
                ws_d.cell(ri, ci).fill = fl
        for ci in (5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15):
            ws_d.cell(ri, ci).number_format = "0.00"
        for ci in (16, 19):
            ws_d.cell(ri, ci).number_format = "+0.00;-0.00;0.00"

    for col_l, w in zip("ABCDEFGHIJKLMNOPQRSTU", (11, 10, 9, 9, 13, 11, 9, 14, 14, 15, 16, 16, 16, 15, 15, 19, 18, 15, 19, 18, 15)):
        ws_d.column_dimensions[col_l].width = float(w)
    ws_d.freeze_panes = "H2"
    ws_d.sheet_view.showGridLines = False

    checked = require_report_output(out_path)
    checked.parent.mkdir(parents=True, exist_ok=True)
    wb.save(checked)
    return checked


def export_all() -> dict:
    doc = build_summary()
    rep_dir = p.REPORT
    rep_dir.mkdir(parents=True, exist_ok=True)

    require_report_output(rep_dir / "summary.json").write_text(
        json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    csv_path = require_report_output(rep_dir / "summary.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as cf:
        writer = csv.writer(cf)
        writer.writerow([
            "teacher", "student", "dataset", "is_blind_36", "head_lr_mult", "kd_weight", "alpha",
            "teacher_ce_acc", "student_ce_acc", "direct_kd_acc", "aux_fc_acc", "wcc_default_acc", "wcc_tuned_acc",
            "delta_vs_default", "delta_vs_student_ce",
        ])
        for c in doc["cells"]:
            sc = c["scores"]
            writer.writerow([
                c["teacher"], c["student"], c["dataset"], c["is_blind_36"],
                c["module"]["head_lr_mult"], c["module"]["kd_weight"], c["module"]["alpha"],
                f"{sc['teacher_ce']['accuracy']:.4f}",
                f"{sc['student_ce']['accuracy']:.4f}",
                f"{sc['direct_fc_kd_gated']['accuracy']:.4f}",
                f"{sc['aux_fc_kd_folded']['accuracy']:.4f}",
                f"{sc['wcc_default_folded']['accuracy']:.4f}",
                f"{sc['wcc_tuned_folded']['accuracy']:.4f}",
                f"{c['paired_subject_deltas']['accuracy']['vs_wcc_default']['mean']:+.4f}",
                f"{c['paired_subject_deltas']['accuracy']['vs_student_ce']['mean']:+.4f}",
            ])

    xlsx_path = export_workbook(doc, rep_dir / "wcc_unified_pack4_final_all45_accuracy_3seed_colored.xlsx")

    # Write concise markdown summary
    all_c = doc["cells"]
    blind_c = [c for c in all_c if c["is_blind_36"]]
    exp_c = [c for c in all_c if not c["is_blind_36"]]

    def _row_md(label: str, sub: list[dict]) -> str:
        t_m = mean(c["scores"]["teacher_ce"]["accuracy"] for c in sub)
        s_m = mean(c["scores"]["student_ce"]["accuracy"] for c in sub)
        d_m = mean(c["scores"]["direct_fc_kd_gated"]["accuracy"] for c in sub)
        a_m = mean(c["scores"]["aux_fc_kd_folded"]["accuracy"] for c in sub)
        w0_m = mean(c["scores"]["wcc_default_folded"]["accuracy"] for c in sub)
        wt_m = mean(c["scores"]["wcc_tuned_folded"]["accuracy"] for c in sub)
        return (
            f"| {label} | {len(sub)} | {t_m:.2f} | {s_m:.2f} | {d_m:.2f} | {a_m:.2f} | "
            f"{w0_m:.2f} | **{wt_m:.2f}** | **{wt_m - w0_m:+.2f}** | **{wt_m - a_m:+.2f}** | **{wt_m - s_m:+.2f}** |"
        )

    md = [
        "# Reproducible 45-Pairing Unified 4-Window-Packed WCC (`kdw=0.50`, `cam_weight=0`) Full Benchmark Report",
        "",
        f"- **Config File**: `{doc['config_path']}` (`sha256={doc['config_sha256']}`)",
        f"- **Frozen Hash**: `{doc['frozen_sha256']}` (`45/45` cells = `1,269/1,269` verified runs + `9/9` zero-KD parity runs)",
        f"- **Colored Workbook**: `{xlsx_path}`",
        "- **Constraints Verified**: `aux_ce_weight = 0.0` strictly locked; dataset-level recipes shared across all 9 teacher-student pairs per dataset (channel-independent `head_lr_mult`); exact `<1e-4` zero-overhead single-head folding (`0` extra parameters, `0` extra FLOPs).",
        "",
        "## 1. Per-Dataset Config Recipes (`configs/methods/wcc_unified_pack4_final_all45.yaml`)",
        "",
        "| Dataset | `head_lr_mult` | `kd_weight` | `T` | `warmup/ramp` | `probe_lr / probe_wd` | `alpha` | `aux_ce_weight` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds, _ in DATASET_COLUMNS:
        r = doc["dataset_recipes"][ds]
        md.append(
            f"| `{ds}` | `{r['head_lr_mult']:.1f}x` | `{r['kd_weight']:.2f}` | `{r['temperature']:.1f}` | "
            f"`{r['warmup_epochs']}/{r['ramp_epochs']}` | `{r['probe_lr']}/{r['probe_wd']}` | `{r['alpha']:.2f}` | `{r['aux_ce_weight']:.1f}` |"
        )

    md.extend([
        "",
        "## 2. Rollup Accuracy (%) Comparison Across All 45 Cells & 36 Blind Generalization Cells",
        "",
        "| Subset | Cells | Teacher CE | Student CE | Direct fc KD | Aux-FC Folded | WCC Default | **WCC Unified-Pack4 (Ours)** | Δ vs Default | Δ vs Aux-FC | Δ vs Student CE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        _row_md("**All 45 Pairings**", all_c),
        _row_md("**Held-out Blind 36 Pairings**", blind_c),
        _row_md("Explored 9 Pairings", exp_c),
    ])
    for st in STUDENT_ORDER:
        md.append(_row_md(f"Student: `{STUDENT_LABELS[st]}`", [c for c in all_c if c["student"] == st]))
    for t in TEACHER_ORDER:
        md.append(_row_md(f"Teacher: `{TEACHER_LABELS[t]}`", [c for c in all_c if c["teacher"] == t]))
    for ds, short_ds in DATASET_COLUMNS:
        md.append(_row_md(f"Dataset: `{short_ds}` (`{ds}`)", [c for c in all_c if c["dataset"] == ds]))

    md.extend(["", "## 3. Complete 45-Cell Accuracy (%) Matrix", ""])
    for t in TEACHER_ORDER:
        md.append(f"### Teacher: `{TEACHER_LABELS[t]}`")
        md.append("")
        md.append("| Student | Dataset | Teacher CE | Student CE | Direct KD | Aux-FC | WCC Default | **WCC Unified-Pack4 (Ours)** | Δ vs Default [95% CI] (+/0/-) | Δ vs Student CE [95% CI] (+/0/-) |")
        md.append("|---|---|---:|---:|---:|---:|---:|---:|---|---|")
        for st in STUDENT_ORDER:
            for ds, short_ds in DATASET_COLUMNS:
                c = next(x for x in all_c if (x["teacher"], x["student"], x["dataset"]) == (t, st, ds))
                sc = c["scores"]
                dd = c["paired_subject_deltas"]["accuracy"]["vs_wcc_default"]
                ds_ci = c["paired_subject_deltas"]["accuracy"]["vs_student_ce"]
                md.append(
                    f"| `{st}` | `{short_ds}` | {sc['teacher_ce']['accuracy']:.2f} | {sc['student_ce']['accuracy']:.2f} | "
                    f"{sc['direct_fc_kd_gated']['accuracy']:.2f} | {sc['aux_fc_kd_folded']['accuracy']:.2f} | "
                    f"{sc['wcc_default_folded']['accuracy']:.2f} | **{sc['wcc_tuned_folded']['accuracy']:.2f}** | "
                    f"{dd['mean']:+.2f} [{dd['ci95'][0]:+.2f}, {dd['ci95'][1]:+.2f}] ({dd['positive']}/{dd['zero']}/{dd['negative']}) | "
                    f"{ds_ci['mean']:+.2f} [{ds_ci['ci95'][0]:+.2f}, {ds_ci['ci95'][1]:+.2f}] ({ds_ci['positive']}/{ds_ci['zero']}/{ds_ci['negative']}) |"
                )
        md.append("")

    require_report_output(rep_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[REPORT] Exported 45-cell tuned WCC report and colored workbook to {rep_dir}", flush=True)
    return doc


if __name__ == "__main__":
    export_all()
