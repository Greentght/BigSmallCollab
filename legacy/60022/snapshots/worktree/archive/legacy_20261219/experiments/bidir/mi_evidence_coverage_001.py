"""Count coverage in the existing calibration-only paired predictions."""
import argparse
import csv
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

from experiments.storage import require_report_output


GROUPS = ("teacher_only", "student_only", "both_correct", "both_wrong")
TARGETS = {
    "仅教师对与仅学生对": ("teacher_only", "student_only"),
    "仅教师对与双方都对": ("teacher_only", "both_correct"),
    "仅学生对与双方都对": ("student_only", "both_correct"),
    "三组均有": ("teacher_only", "student_only", "both_correct"),
}


def write_csv(path, rows):
    with require_report_output(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    with a.pairs.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3402
    subjects = sorted({int(r["subject"]) for r in rows})
    seeds = sorted({int(r["seed"]) for r in rows})
    teachers = sorted({r["teacher"] for r in rows})
    students = sorted({r["student"] for r in rows})
    assert subjects == list(range(1, 10)) and seeds == [666, 667, 668]
    assert len(teachers) == len(students) == 3
    seen, labels = set(), {}
    for r in rows:
        key = tuple(r[k] for k in ("subject", "seed", "teacher", "student", "uid"))
        assert key not in seen
        seen.add(key)
        uid = (int(r["subject"]), r["uid"])
        y, tp, sp = (int(r[k]) for k in ("true_label", "teacher_pred", "student_pred"))
        assert labels.setdefault(uid, y) == y
        group = {(True, True): "both_correct", (True, False): "teacher_only",
                 (False, True): "student_only", (False, False): "both_wrong"}[tp == y, sp == y]
        assert r["group"] == group
    assert len(labels) == 324
    assert Counter(r["group"] for r in rows) == dict(
        teacher_only=706, student_only=499, both_correct=1835, both_wrong=362)

    layers, coverage, subject_coverage = [], [], []
    for mode, include_seed in (("含种子", True), ("合并种子", False)):
        layer_map = defaultdict(Counter)
        for r in rows:
            key = (int(r["subject"]), int(r["seed"]) if include_seed else 0,
                   r["teacher"], r["student"], int(r["true_label"]))
            layer_map[key][r["group"]] += 1
        assert len(layer_map) == (486 if include_seed else 162)
        for key, counts in sorted(layer_map.items()):
            s, seed, teacher, student, hand = key
            layers.append(dict(mode=mode, subject=s, seed=seed if include_seed else "合并",
                teacher=teacher, student=student, hand=hand,
                **{g: counts[g] for g in GROUPS},
                **{name: int(all(counts[g] for g in gs)) for name, gs in TARGETS.items()}))
        for name, gs in TARGETS.items():
            eligible = [(key, c) for key, c in layer_map.items() if all(c[g] for g in gs)]
            coverage.append(dict(mode=mode, comparison=name, total_layers=len(layer_map),
                eligible_subjects=len({k[0] for k, c in eligible}), eligible_layers=len(eligible),
                **{g: sum(c[g] for k, c in eligible) if g in gs else "" for g in GROUPS}))
            for s in subjects:
                sub = [(k,c) for k,c in eligible if k[0] == s]
                subject_coverage.append(dict(mode=mode, comparison=name, subject=s,
                    total_layers=sum(k[0] == s for k in layer_map), eligible_layers=len(sub),
                    **{g: sum(c[g] for k,c in sub) if g in gs else "" for g in GROUPS}))

    by_trial = defaultdict(list)
    for r in rows:
        by_trial[int(r["subject"]), int(r["seed"]), r["uid"]].append(r)
    direction_subject = defaultdict(set)
    role_counts = Counter()
    role_subject = defaultdict(Counter)
    for (s, seed, uid), rs in by_trial.items():
        assert len(rs) == 9
        gs = {r["group"] for r in rs}
        if {"teacher_only", "student_only"} <= gs:
            direction_subject[s].add((seed, uid))
        t = defaultdict(set)
        u = defaultdict(set)
        for r in rs:
            y = int(r["true_label"])
            t[r["teacher"]].add(int(r["teacher_pred"]) == y)
            u[r["student"]].add(int(r["student_pred"]) == y)
        assert len(t) == len(u) == 3 and all(len(v) == 1 for v in (*t.values(), *u.values()))
        tm = len(set.union(*t.values())) == 2
        sm = len(set.union(*u.values())) == 2
        for label, flag in (("teacher_mixed", tm), ("student_mixed", sm), ("both_roles_mixed", tm and sm)):
            if flag:
                role_counts[label] += 1
                role_subject[s][label] += 1
    dir_uids = {(s, uid) for s, v in direction_subject.items() for _, uid in v}
    assert len(dir_uids) == 109
    direction_people = sum(bool(v) for v in direction_subject.values())
    trial_table = [dict(subject=s, direction_unique_uids=len({u for z,u in direction_subject.get(s, ())}),
        direction_uid_seeds=len(direction_subject.get(s, ())),
        teacher_mixed_uid_seeds=role_subject[s]["teacher_mixed"],
        student_mixed_uid_seeds=role_subject[s]["student_mixed"],
        both_roles_mixed_uid_seeds=role_subject[s]["both_roles_mixed"]) for s in subjects]
    out = require_report_output(a.out / "coverage_summary.csv").parent
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out/"coverage_summary.csv", coverage)
    write_csv(out/"subject_coverage.csv", subject_coverage)
    write_csv(out/"layer_counts.csv", layers)
    write_csv(out/"trial_disagreement_by_subject.csv", trial_table)
    total_dir = sum(map(len, direction_subject.values()))
    lines = ["# 校准内验证设计覆盖核算", "",
        "仅使用既有配对预测表，统计覆盖，不训练模型。固定被试、种子、师生对和真实手别得到 486 层。"
        "合并种子后得到 162 层。每个比较要求所列组在同层均有记录。", "",
        "| 分层 | 比较 | 有效被试 | 有效层 | 仅教师对 | 仅学生对 | 双方都对 |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for r in coverage:
        lines.append("| " + " | ".join(str(r[k]) if r[k] != "" else "—" for k in
            ("mode","comparison","eligible_subjects","eligible_layers",*GROUPS[:3])) + " |")
    lines += ["", "## 同试次方向覆盖", "",
        f"九对模型在同一被试、种子和试次同时出现仅教师对与仅学生对的共有 "
        f"{len(dir_uids)} 个源 UID，{total_dir} 个 UID×种子，涉及 {direction_people} 名被试。", "",
        f"同一 UID×种子内，三教师有对有错的有 {role_counts['teacher_mixed']} 个，"
        f"三学生有对有错的有 {role_counts['student_mixed']} 个，两方各自均有对有错的有 "
        f"{role_counts['both_roles_mixed']} 个。", "",
        "合并种子后的组内记录仍为配对预测行，同一源试次可重复出现。覆盖反映设计可行性，"
        "不能视为独立样本量。逐被试层数和组内记录见 subject_coverage.csv，"
        "逐层见 layer_counts.csv，同试次分歧见 trial_disagreement_by_subject.csv。", "",
        f"来源 SHA256 为 {hashlib.sha256(a.pairs.read_bytes()).hexdigest()}。"]
    require_report_output(out/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps(dict(status="PASS", layers=len(layers), direction_uids=len(dir_uids),
        direction_uid_seeds=total_dir, direction_subjects=direction_people, role_counts=role_counts),
        ensure_ascii=False))


if __name__ == "__main__":
    main()
