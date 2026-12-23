"""Preregistered paired contrasts for five trial-level interventions."""
import argparse
import csv
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from experiments.storage import require_report_output


FAMILIES = ("F", "P", "T", "W", "S")
DOSES = (0.05, 0.1)
GROUPS = ("teacher_only", "student_only", "both_correct", "both_wrong")
TARGET_GROUPS = ("teacher_only", "student_only", "both_correct")
T975_DF8 = 2.306004135204166
EXPECTED_SUBJECTS = tuple(range(1, 10))
OLD_COLUMNS = {"subject", "seed", "teacher", "student", "uid", "true_label", "group"}
INPUT_COLUMNS = OLD_COLUMNS | {"family", "dose", "d_teacher", "d_student"}


def fail(message):
    raise ValueError(message)


def parse_identity(r):
    try:
        s, seed, y = int(r["subject"]), int(r["seed"]), int(r["true_label"])
    except (ValueError, TypeError) as e:
        fail(f"Invalid integer identity: {e}")
    if s not in EXPECTED_SUBJECTS or not r["uid"] or y not in (0, 1):
        fail(f"Invalid subject, UID, or hand label: {r}")
    if r["group"] not in GROUPS:
        fail(f"Unknown group: {r['group']}")
    return s, seed, str(r["teacher"]), str(r["student"]), str(r["uid"]), y


def parse_dose(value):
    try:
        d = float(value)
    except (ValueError, TypeError):
        fail(f"Invalid dose: {value}")
    if not math.isfinite(d):
        fail(f"Non-finite dose: {value}")
    for expected in DOSES:
        if math.isclose(d, expected, rel_tol=0, abs_tol=1e-12):
            return expected
    fail(f"Unexpected dose: {value}")


def validate_inputs(old_rows, intervention_rows):
    if not old_rows or not intervention_rows:
        fail("Input is empty")
    if any(not OLD_COLUMNS.issubset(r) for r in old_rows):
        fail("Old-pairs schema mismatch")
    if any(set(r) != INPUT_COLUMNS for r in intervention_rows):
        fail("Intervention schema mismatch")
    old = {}
    old_group_counts = Counter()
    uid_labels = {}
    for r in old_rows:
        ident = parse_identity(r)
        if ident in old:
            fail(f"Duplicate old-pairs identity: {ident}")
        old[ident] = r["group"]
        old_group_counts[r["group"]] += 1
        uid_key = ident[0], ident[4]
        if uid_key in uid_labels and uid_labels[uid_key] != ident[5]:
            fail(f"Old UID changes true label: {uid_key}")
        uid_labels[uid_key] = ident[5]
    if old_group_counts != Counter(teacher_only=706, student_only=499,
                                   both_correct=1835, both_wrong=362):
        fail(f"Old-pairs four-cell counts mismatch: {old_group_counts}")
    if len(old) != 3402:
        fail(f"Old-pairs coverage mismatch: expected 3402, got {len(old)}")
    layer_counts = Counter((i[0], i[1], i[2], i[3], i[5]) for i in old)
    seed_set = {i[1] for i in old}
    teacher_set = {i[2] for i in old}
    student_set = {i[3] for i in old}
    if (seed_set != {666, 667, 668} or len(teacher_set) != 3 or len(student_set) != 3
            or len(teacher_set)*len(student_set) != 9 or len(layer_counts) != 486
            or set(layer_counts.values()) != {7}):
        fail("Old-pairs subject/seed/pair/hand coverage is incomplete")

    expected = {(ident, family, dose) for ident in old for family in FAMILIES for dose in DOSES}
    seen, prepared = set(), []
    for r in intervention_rows:
        ident = parse_identity(r)
        if ident not in old:
            fail(f"Intervention identity not present in old pairs: {ident}")
        if old[ident] != r["group"]:
            fail(f"Intervention group differs from old pairs: {ident}")
        family = r["family"]
        if family not in FAMILIES:
            fail(f"Unknown family: {family}")
        dose = parse_dose(r["dose"])
        key = ident, family, dose
        if key in seen:
            fail(f"Duplicate trial/family/dose row: {key}")
        seen.add(key)
        try:
            dt, ds = float(r["d_teacher"]), float(r["d_student"])
        except (ValueError, TypeError) as e:
            fail(f"Invalid d value: {e}")
        if not math.isfinite(dt) or not math.isfinite(ds):
            fail(f"Non-finite d value: {key}")
        prepared.append((ident, family, dose, r["group"], dt, ds))
    if seen != expected:
        missing = len(expected-seen)
        extra = len(seen-expected)
        fail(f"Incomplete intervention coverage: {missing} missing, {extra} extra")
    return prepared


def signflip_p(values):
    observed = abs(math.fsum(values) / len(values))
    extreme = 0
    for signs in itertools.product((-1, 1), repeat=len(values)):
        statistic = abs(math.fsum(a*b for a, b in zip(values, signs)) / len(values))
        if statistic >= observed - 1e-12:
            extreme += 1
    return extreme / (2 ** len(values))


def holm_adjust(p_values):
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted, running = [0.0] * len(p_values), 0.0
    m = len(p_values)
    for rank, i in enumerate(order):
        running = max(running, (m-rank) * p_values[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def score(prepared):
    main = [r for r in prepared if r[2] == 0.1]
    out = []
    for family in FAMILIES:
        by_layer = defaultdict(lambda: defaultdict(list))
        for ident, fam, dose, group, dt, ds in main:
            if fam != family:
                continue
            subject, seed, teacher, student, uid, hand = ident
            layer = (subject, seed, teacher, student, hand)
            by_layer[layer][group].append((dt, ds))
        effects = defaultdict(list)
        kept = defaultdict(Counter)
        for layer, groups in by_layer.items():
            if not all(groups[g] for g in TARGET_GROUPS):
                continue
            tval = math.fsum(x[0] for x in groups["teacher_only"]) / len(groups["teacher_only"])
            c_t = math.fsum(x[0] for x in groups["both_correct"]) / len(groups["both_correct"])
            sval = math.fsum(x[1] for x in groups["student_only"]) / len(groups["student_only"])
            c_s = math.fsum(x[1] for x in groups["both_correct"]) / len(groups["both_correct"])
            et, es = tval-c_t, sval-c_s
            effects[layer[0]].append((et, es, et-es))
            kept[layer[0]].update({g: len(groups[g]) for g in GROUPS})
        subject_values = {}
        for subject in EXPECTED_SUBJECTS:
            vals = effects[subject]
            if not vals:
                fail(f"No eligible T/S/C layers for subject {subject}, family {family}")
            subject_values[subject] = tuple(math.fsum(v[j] for v in vals)/len(vals) for j in range(3))
            out.append(dict(family=family, subject=subject, eligible_layers=len(vals),
                n_T=sum(kept[subject][g] for g in ["teacher_only"]),
                n_S=sum(kept[subject][g] for g in ["student_only"]),
                n_C=sum(kept[subject][g] for g in ["both_correct"]),
                E_T=subject_values[subject][0], E_S=subject_values[subject][1],
                H=subject_values[subject][2]))
    summaries = []
    for family in FAMILIES:
        vals = [r["H"] for r in out if r["family"] == family]
        mean = math.fsum(vals)/9
        sd = math.sqrt(math.fsum((x-mean)**2 for x in vals)/8)
        half = T975_DF8*sd/math.sqrt(9)
        summaries.append(dict(family=family,n_subjects=9,mean_H=mean,ci95_low=mean-half,
            ci95_high=mean+half,positive=sum(x>1e-12 for x in vals),
            tie=sum(abs(x)<=1e-12 for x in vals),negative=sum(x< -1e-12 for x in vals),
            signflip_p=signflip_p(vals)))
    adj = holm_adjust([r["signflip_p"] for r in summaries])
    for r, p in zip(summaries, adj):
        r["holm_p"] = p
    return out, summaries


def write_csv(path, rows):
    if not rows:
        fail(f"Refusing to write empty table: {path}")
    dest = require_report_output(path)
    with dest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def synthetic_rows():
    old, new = [], []
    extras = (["teacher_only"]*220 + ["student_only"]*13 + ["both_correct"]*863
              + ["both_wrong"]*362)
    assert len(extras) == 486*3
    offset = 0
    for s, seed, teacher, student, hand in itertools.product(
            EXPECTED_SUBJECTS, (666,667,668), ("T1","T2","T3"),
            ("S1","S2","S3"), (0,1)):
        groups = ["teacher_only","student_only","both_correct","both_correct"]
        groups.extend(extras[offset:offset+3])
        offset += 3
        for trial, group in enumerate(groups):
            ident = dict(subject=str(s), seed=str(seed), teacher=teacher, student=student,
                uid=f"s{s}_z{seed}_{teacher}_{student}_h{hand}_{trial}",
                true_label=str(hand), group=group)
            tc, sc = group in ("teacher_only","both_correct"), group in ("student_only","both_correct")
            old.append({**ident,"teacher_pred":str(hand if tc else 1-hand),
                "student_pred":str(hand if sc else 1-hand),
                "teacher_correct":str(int(tc)),"student_correct":str(int(sc)),
                "t_logit_0":"1","t_logit_1":"0","s_logit_0":"1","s_logit_1":"0"})
            for family in FAMILIES:
                for dose in DOSES:
                    dt = ds = 0.0
                    if family == "F" and dose == 0.1:
                        if group == "teacher_only":
                            dt = 1.0
                        if group == "student_only":
                            ds = -1.0
                    new.append({**ident,"family":family,"dose":str(dose),
                                "d_teacher":str(dt),"d_student":str(ds)})
    assert offset == len(extras) and len(old) == 3402 and len(new) == 34020
    return old, new


def self_test(outdir):
    old, new = synthetic_rows()
    prep = validate_inputs(old, new)
    subject_rows, summaries = score(prep)
    by_family = {r["family"]: r for r in summaries}
    if abs(by_family["F"]["mean_H"]-2) > 1e-12:
        fail("Synthetic directional effect should produce H=2")
    if abs(by_family["F"]["signflip_p"]-2/512) > 1e-12:
        fail("Synthetic sign-flip p should be 2/512")
    for family in FAMILIES[1:]:
        if abs(by_family[family]["mean_H"]) > 1e-12:
            fail("Synthetic zero-effect family should produce H=0")
    if abs(by_family["F"]["holm_p"] - 10/512) > 1e-12:
        fail("Synthetic Holm adjustment should be 10/512")
    checks = []
    for label, mutate in (
        ("missing row", lambda x: x.pop()),
        ("duplicate row", lambda x: x.append(x[0].copy())),
        ("non-finite value", lambda x: x[0].__setitem__("d_teacher", "nan")),
        ("mismatched group", lambda x: x[0].__setitem__("group", "both_wrong")),
    ):
        broken = [r.copy() for r in new]
        mutate(broken)
        try:
            validate_inputs(old, broken)
        except ValueError:
            checks.append(f"{label}: correctly rejected")
        else:
            fail(f"Synthetic rejection check failed: {label}")
    dest = require_report_output(outdir / "synthetic_selfcheck.md")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join([
        "# 合成数据自检",
        "",
        "此报告只验证统计脚本的软件行为，不是模型结果或实验成绩。",
        "",
        "- 全零效应得到 H=0。",
        "- 指定教师效应 +1、学生效应 −1 得到 H=2。",
        "- 9 名被试下精确双侧符号反转包含平局，p=2/512。",
        *[f"- {x}。" for x in checks],
        "- Holm 校正和未校正 t 区间执行于 5 个主检验。",
        "",
        "真实数据调用接口：",
        "",
        "```bash",
        "python -m experiments.bidir.mi_evidence_contrasts_001 "
        "--input /path/to/intervention_scores.csv "
        "--pairs /data1/llx/BigSmallcollab/results/bidir/mi_disagreement_eeg_001_3seed_v1/pairs.csv "
        "--out results/mi_evidence_design_001_v1/scoring",
        "```",
        "",
        "真实输入要求每个旧配对身份在五项 family 和两个 dose 下恰有一行。"
        "脚本先按试次读数聚合组均值，再计算层内差异、被试均值和五项 H。"
        "真实输入运行将在缺行、重复身份、分组不符或非有限分值时终止。",
        "",
    ])+"\n", encoding="utf-8")
    prereg = require_report_output(outdir / "pre_registration.md")
    prereg.write_text("\n".join([
        "# 预注册的五项干预主检验",
        "",
        "本文件和合成自检只定义统计过程，不含模型预测或实验成绩。",
        "",
        "## 输入与封闭条件",
        "",
        "每行是唯一的试次 × 种子 × 教师模型 × 学生模型 × family × dose，"
        "没有重复编号。必需列为 subject, seed, teacher, student, uid, true_label, group, "
        "family, dose, d_teacher, d_student。d 表示标准化真类分数损失 A−B，即 M_B−M_A。",
        "family 固定为 F/P/T/W/S，dose 固定为 0.05/0.1。"
        "输入必须覆盖旧 pairs.csv 中全部 3402 个身份，并在五个 family、两个 dose 各恰好一行。"
        "身份、真值、四格、重复、缺行及非有限值不符即拒绝。",
        "",
        "## 主估计量",
        "",
        "只分析 dose=0.1。层为 subject × seed × teacher × student × true_label。"
        "层内 teacher_only=T、student_only=S、both_correct=C 均须至少一条记录，否则整层排除。",
        "先对层内试次读数分别求均值。E_T=mean(d_teacher,T)−mean(d_teacher,C)，"
        "E_S=mean(d_student,S)−mean(d_student,C)，H=E_T−E_S。",
        "对每名被试平均其有效层，再对九名被试等权平均 H。"
        "每名被试、family 的有效层数和组内记录数随 subject_effects.csv 输出。",
        "",
        "## 推断",
        "",
        "每项 H 报告九人等权均值及未校正双侧 95% t 区间（df=8）。"
        "逐被试 H 作 2^9=512 种符号反转，双侧统计量为绝对均值，"
        "包含平局。五项原始 p 值用 Holm 步降法校正。",
        "",
        "真实数据接口见 synthetic_selfcheck.md。运行真实数据前不得用试验结果改动此方案。",
        "",
    ])+"\n", encoding="utf-8")
    return dict(status="PASS", synthetic_rows=len(new), subject_rows=len(subject_rows),
                self_checks=["zero H","H=2","exact two-sided sign flip","missing row rejected",
                             "duplicate row rejected","non-finite rejected","group mismatch rejected"])


def real_run(input_path, pairs_path, outdir):
    with pairs_path.open(newline="", encoding="utf-8") as f:
        old_rows = list(csv.DictReader(f))
    with input_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    prepared = validate_inputs(old_rows, rows)
    subject_rows, summaries = score(prepared)
    for r in summaries:
        r["holm_family"] = "five H tests at dose 0.1"
        r["ci_type"] = "unadjusted two-sided 95% t interval, df=8"
        r["signflip"] = "exact two-sided 512 subject sign assignments; ties included"
    require_report_output(outdir / "primary_H_summary.csv").parent.mkdir(parents=True, exist_ok=True)
    write_csv(outdir/"subject_effects.csv", subject_rows)
    write_csv(outdir/"primary_H_summary.csv", summaries)
    (require_report_output(outdir/"run_config.json")).write_text(json.dumps({
        "primary_dose":0.1,"families":FAMILIES,"layer_key":["subject","seed","teacher","student","true_label"],
        "included_groups":TARGET_GROUPS,"aggregation":"trial mean within group, then layer, subject, equal-weight subjects",
        "d_definition":"standardized true-class score loss A-B = M_B-M_A, as supplied by input",
        "H":"[mean(d_teacher,T)-mean(d_teacher,C)] - [mean(d_student,S)-mean(d_student,C)]",
        "ci":"unadjusted two-sided 95% t interval across 9 subject effects, df=8",
        "test":"exact two-sided sign-flip test across subjects, 512 assignments, ties included",
        "multiplicity":"Holm over five H tests",
        "source_pairs_sha256":__import__("hashlib").sha256(pairs_path.read_bytes()).hexdigest()
    },indent=2)+"\n",encoding="utf-8")
    return dict(status="PASS",input_rows=len(rows),eligible_subject_effects=len(subject_rows),
                primary_tests=len(summaries),out=str(outdir))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--input", type=Path)
    ap.add_argument("--pairs", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/mi_evidence_design_001_v1/scoring"))
    args = ap.parse_args()
    if args.self_test:
        if args.input or args.pairs:
            fail("--self-test cannot read external inputs")
        result = self_test(args.out)
    else:
        if not args.input or not args.pairs:
            fail("Real scoring requires --input and --pairs")
        result = real_run(args.input, args.pairs, args.out)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
