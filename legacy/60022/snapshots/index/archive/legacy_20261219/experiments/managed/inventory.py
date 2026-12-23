"""Generate searchable indexes without relocating historical scripts or reports."""

import csv
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

from experiments.storage import require_report_output

from .config import METHODS, MODES, ROOT
from .records import REPORTS


def category(path):
    p = path.as_posix()
    if (
        p == "experiments/__main__.py"
        or p.startswith("experiments/managed/")
        or p.startswith("configs/final/")
    ):
        return "当前入口及参数"
    if p.startswith("results/"):
        return "历史报告"
    if p.startswith("configs/"):
        return "协议、模型及历史配置"
    if p.startswith(("tests/", "diagnostics/")) or path.name.startswith(
        ("test_", "audit_", "check_")
    ):
        return "测试与诊断"
    if p.startswith("models/"):
        return "模型"
    if p.startswith("data/"):
        return "数据"
    if p.startswith("collab/"):
        return "协同方法"
    if p.startswith("docs/") or path.suffix == ".md":
        return "说明"
    if path.name.startswith(("queue_", "launch_", "watch_", "supervise_")):
        return "调度脚本"
    if path.name.startswith(("report_", "analyze_", "export_", "summarize_")):
        return "汇总脚本"
    if p.startswith("archive/"):
        return "归档"
    if p.startswith(("experiments/", "scripts/")):
        return "实验实现及旧入口"
    return "其他"


def catalog():
    for parent, dirs, files in os.walk(ROOT):
        dirs[:] = sorted(
            d
            for d in dirs
            if not d.startswith(".") and d != "__pycache__" and Path(parent, d) != REPORTS
        )
        for f in sorted(files):
            path = Path(parent, f).relative_to(ROOT)
            if path.suffix.lower() not in (
                ".py",
                ".sh",
                ".yaml",
                ".yml",
                ".md",
                ".json",
                ".csv",
                ".tsv",
                ".xlsx",
                ".toml",
                ".ini",
                ".txt",
            ):
                continue
            yield (category(path), path.as_posix())


def write_table(name, rows):
    dest = require_report_output(REPORTS / name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8-sig", newline="", dir=dest.parent, delete=False
    ) as f:
        writer = csv.writer(f)
        writer.writerows(rows)
    Path(f.name).chmod(0o644)
    os.replace(f.name, dest)


def export(reg):
    files = list(catalog())
    write_table("files.csv", [("类别", "相对路径"), *files])
    groups = Counter()
    for category_name, source in files:
        if category_name == "历史报告":
            groups[Path(source).parts[1]] += 1
    write_table(
        "history.csv",
        [
            ("报告目录或文件", "索引文件数"),
            *(("results/" + name, count) for name, count in sorted(groups.items())),
        ],
    )
    matrix = [
        (
            "方法",
            "数据集",
            "模型或配对",
            "状态",
            "主指标",
            "被试数",
            "种子",
            "方法参数",
            "基线参数",
            "配置 SHA256",
            "默认融合",
            "各融合模式的参数状态",
        )
    ]
    for m in METHODS:
        for ds, rows in reg.docs[m]["entries"].items():
            for key, e in rows.items():
                plan = reg.resolve(m, ds, key)
                p = plan["protocol"]
                matrix.append(
                    (
                        m,
                        ds,
                        key,
                        "candidate" if plan["candidate"] else plan["statuses"][m],
                        p["metric"],
                        p["num_subjects"],
                        str(p["seeds"]),
                        json.dumps(plan["params"], sort_keys=True),
                        json.dumps(plan["native"], sort_keys=True),
                        plan["config_sha256"],
                        plan.get("fusion", {}).get("mode", ""),
                        json.dumps(
                            {
                                mode: (
                                    "candidate"
                                    if reg.resolve(m, ds, key, fusion=mode)["candidate"]
                                    else e["fusion"][mode]["status"]
                                )
                                for mode in MODES
                            },
                            sort_keys=True,
                        )
                        if m == "wcc"
                        else "",
                    )
                )
    write_table("parameters.csv", matrix)
    return dict(
        directory=str(REPORTS),
        entries=len(matrix) - 1,
        files=len(files),
        categories=Counter(k for k, _ in files),
    )
