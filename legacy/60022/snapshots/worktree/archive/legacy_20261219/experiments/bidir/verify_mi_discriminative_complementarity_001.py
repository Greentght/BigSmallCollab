"""Independent recomputation of calibration-only MI complementarity records."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t

TEACHERS = ("cbramod", "mirepnet", "neurogpt")
STUDENTS = ("ifnet", "eegnet", "adfcnn")
SEEDS = (666, 667, 668)
SUBJECTS = tuple(range(1, 10))
FEATURES = Path("/data1/llx/BigSmallcollab/results/bidir/mi_discriminative_complementarity_001_3seed_v1/features/BNCI2014001")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def probabilities(logits):
    z = np.asarray(logits, dtype=np.float64)
    z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return z / np.sum(z, axis=1, keepdims=True)


def score(y, prediction):
    return 50.0 * (np.mean(prediction[y == 0] == 0) + np.mean(prediction[y == 1] == 1))


def kernels(train, val):
    train, val = np.asarray(train, dtype=np.float64), np.asarray(val, dtype=np.float64)
    center = np.mean(train, axis=0)
    train, val = train - center, val - center
    scale = np.linalg.norm(train) / np.sqrt(len(train))
    if not np.isfinite(scale) or scale < 1e-12:
        raise ValueError("Degenerate feature block")
    train, val = train / scale, val / scale
    return train @ train.T, val @ train.T


def fit_score(k, v, labels):
    target = 2 * labels.astype(np.float64) - 1
    intercept = np.mean(target)
    return v @ np.linalg.solve(k + np.eye(len(labels)), target - intercept) + intercept


def calculate(teacher, student, subject, seed):
    for k in ("train_y", "val_y", "train_uids", "val_uids"):
        np.testing.assert_array_equal(teacher[k], student[k])
    y, v = teacher["train_y"].reshape(-1).astype(int), teacher["val_y"].reshape(-1).astype(int)
    tu, vu = teacher["train_uids"].tolist(), teacher["val_uids"].tolist()
    assert len(y) == len(set(tu)) == 29 and len(v) == len(set(vu)) == 14
    assert not set(tu).intersection(vu) and set(y) == set(v) == {0, 1}
    kt, vt = kernels(teacher["train_features"], teacher["val_features"])
    ks, vs = kernels(student["train_features"], student["val_features"])
    st, ss = fit_score(kt, vt, y), fit_score(ks, vs, y)
    joint = fit_score(0.5 * (kt + ks), 0.5 * (vt + vs), y)
    np.testing.assert_allclose(fit_score((ks + ks) * 0.5, (vs + vs) * 0.5, y), ss,
                               rtol=1e-10, atol=1e-10)
    rng = np.random.default_rng(np.random.SeedSequence([20261215, subject, seed]))
    sh_t, sh_s = [], []
    for _ in range(50):
        permutation = np.arange(len(y))
        for c in (0, 1):
            ix = np.flatnonzero(y == c)
            p = rng.permutation(ix)
            while np.any(p == ix):
                p = rng.permutation(ix)
            permutation[ix] = p
        p = permutation
        sh_t.append(score(v, (fit_score((kt[np.ix_(p, p)] + ks) * 0.5, (vt[:, p] + vs) * 0.5, y) > 0).astype(int)))
        sh_s.append(score(v, (fit_score((kt + ks[np.ix_(p, p)]) * 0.5, (vt + vs[:, p]) * 0.5, y) > 0).astype(int)))
    out = {
        "probe_teacher": score(v, (st > 0).astype(int)),
        "probe_student": score(v, (ss > 0).astype(int)),
        "probe_joint": score(v, (joint > 0).astype(int)),
        "probe_mean": score(v, (st + ss > 0).astype(int)),
        "probe_shuffle_teacher": float(np.mean(sh_t)),
        "probe_shuffle_student": float(np.mean(sh_s)),
    }
    out["probe_joint_minus_best"] = out["probe_joint"] - max(out["probe_teacher"], out["probe_student"])
    for ref in ("teacher", "student", "mean", "shuffle_teacher", "shuffle_student"):
        out["probe_joint_minus_" + ref] = out["probe_joint"] - out["probe_" + ref]
    pt = probabilities(teacher["val_main_logits"])
    for mode, field in (("fused", "val_fused_logits"), ("main", "val_main_logits")):
        ps = probabilities(student[field])
        tc, sc, fc = pt.argmax(1) == v, ps.argmax(1) == v, ((pt + ps) * 0.5).argmax(1) == v
        d = {
            "teacher_ba": score(v, pt.argmax(1)),
            "student_ba": score(v, ps.argmax(1)),
            "fusion_ba": score(v, ((pt + ps) * 0.5).argmax(1)),
            "both_correct": 100 * np.mean(tc & sc),
            "teacher_only": 100 * np.mean(tc & ~sc),
            "student_only": 100 * np.mean(~tc & sc),
            "both_wrong": 100 * np.mean(~tc & ~sc),
            "oracle": 100 * np.mean(tc | sc),
            "fusion_corrects_student": 100 * np.mean(fc & ~sc),
            "fusion_harms_student": 100 * np.mean(~fc & sc),
            "fusion_corrects_teacher": 100 * np.mean(fc & ~tc),
            "fusion_harms_teacher": 100 * np.mean(~fc & tc),
            "student_error_correctable": 100 * np.mean(tc[~sc]) if np.any(~sc) else np.nan,
            "teacher_error_correctable": 100 * np.mean(sc[~tc]) if np.any(~tc) else np.nan,
        }
        d["fusion_minus_teacher"] = d["fusion_ba"] - d["teacher_ba"]
        d["fusion_minus_student"] = d["fusion_ba"] - d["student_ba"]
        best = max(d["teacher_ba"], d["student_ba"])
        d["fusion_minus_best"] = d["fusion_ba"] - best
        d["oracle_minus_best"] = 50 * (np.mean((tc | sc)[v == 0]) + np.mean((tc | sc)[v == 1])) - best
        for name, mask in (("both_correct", tc & sc), ("teacher_only", tc & ~sc),
                           ("student_only", ~tc & sc), ("both_wrong", ~tc & ~sc),
                           ("oracle", tc | sc), ("fusion_corrects_student", fc & ~sc),
                           ("fusion_harms_student", ~fc & sc), ("fusion_corrects_teacher", fc & ~tc),
                           ("fusion_harms_teacher", ~fc & tc)):
            d[name + "_count"] = int(np.sum(mask))
        out.update({mode + "_" + k: val for k, val in d.items()})
    return out


def same(a, b, label):
    a, b = float(a), float(b)
    if np.isnan(a) and np.isnan(b):
        return 0.0
    if not np.isfinite(a) or not np.isfinite(b) or abs(a - b) > 1e-8:
        raise ValueError(f"{label}: {a} != {b}")
    return abs(a - b)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reports", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    audit = json.loads((args.reports / "source_audit.json").read_text())
    assert audit["scope"] == "calibration_inner_only" and audit["pairs"] == 243
    expected_files = {str(FEATURES / f"s{s}_seed{z}" / f"{m}.npz")
                      for s in SUBJECTS for z in SEEDS for m in TEACHERS + STUDENTS}
    assert len(audit["sources"]) == len(expected_files) == 162
    assert {x["path"] for x in audit["sources"]} == expected_files
    for item in audit["sources"]:
        assert hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest() == item["sha256"]
    records = read_csv(args.reports / "metric_records.csv")
    keyed = {(int(r["subject"]), int(r["seed"]), r["teacher"], r["student"]): r for r in records}
    expected_keys = {(s, z, a, b) for s in SUBJECTS for z in SEEDS for a in TEACHERS for b in STUDENTS}
    assert len(records) == len(keyed) == len(expected_keys) and set(keyed) == expected_keys
    max_record = 0.0
    independent = {}
    for s in SUBJECTS:
        for z in SEEDS:
            data = {}
            for model in TEACHERS + STUDENTS:
                path = FEATURES / f"s{s}_seed{z}" / f"{model}.npz"
                with np.load(path, allow_pickle=False) as f:
                    data[model] = {k: f[k] for k in ("train_y", "val_y", "train_uids", "val_uids",
                        "train_features", "val_features", "val_main_logits", "val_fused_logits") if k in f.files}
            for a in TEACHERS:
                for b in STUDENTS:
                    k = s, z, a, b
                    values = calculate(data[a], data[b], s, z)
                    assert set(values) == set(keyed[k]) - {"subject", "seed", "teacher", "student"}
                    for metric, value in values.items():
                        max_record = max(max_record, same(value, keyed[k][metric], (k, metric)))
                    independent[k] = values
    groups = {"overall": expected_keys}
    for i, field, vals in ((1, "seed", SEEDS), (2, "teacher", TEACHERS), (3, "student", STUDENTS)):
        for v in vals:
            groups[f"{field}:{v}"] = {k for k in expected_keys if k[i] == v}
    for a in TEACHERS:
        for b in STUDENTS:
            groups[f"pair:{a}/{b}"] = {k for k in expected_keys if k[2:] == (a, b)}
    summary = read_csv(args.reports / "summary.csv")
    assert len(summary) == len(groups) * len(next(iter(independent.values())))
    seen = set()
    max_summary = 0.0
    for row in summary:
        g, metric = row["group"], row["metric"]
        assert (g, metric) not in seen
        seen.add((g, metric))
        keys = groups[g]
        values = []
        for s in SUBJECTS:
            seeds = []
            for z in SEEDS:
                x = [independent[k][metric] for k in keys if k[:2] == (s, z)]
                x = [v for v in x if np.isfinite(v)]
                if x:
                    seeds.append(float(np.mean(x)))
            if seeds:
                values.append(float(np.mean(seeds)))
        n = len(values)
        assert n == int(row["n_subjects"])
        mean = float(np.mean(values)) if n else np.nan
        half = float(t.ppf(.975, n - 1) * np.std(values, ddof=1) / np.sqrt(n)) if n > 1 else np.nan
        for col, val in (("mean", mean), ("ci_low", mean-half), ("ci_high", mean+half),
                         ("positive", sum(v > 1e-9 for v in values)),
                         ("tie", sum(abs(v) <= 1e-9 for v in values)),
                         ("negative", sum(v < -1e-9 for v in values))):
            max_summary = max(max_summary, same(val, row[col], (g, metric, col)))
    result = dict(status="PASS", scope="calibration_inner_only", sources=len(expected_files),
                  metric_records=len(records), summary_rows=len(summary), groups=len(groups),
                  max_record_error=max_record, max_summary_error=max_summary,
                  source_hashes_checked=True, uid_order_and_split_checked=True, shuffle_repeats=50,
                  source_csv_sha256={n: hashlib.sha256((args.reports / n).read_bytes()).hexdigest()
                                     for n in ("metric_records.csv", "summary.csv", "source_audit.json")})
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
