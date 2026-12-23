import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

TEACHERS = ("cbramod", "mirepnet", "neurogpt")
STUDENTS = ("ifnet", "eegnet", "adfcnn")
SEEDS = (666, 667, 668)


def prob(z):
    z = z.astype(np.float64)
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def ba(y, pred):
    return float(np.mean([np.mean(pred[y == c] == c) for c in (0, 1)]) * 100)


def gram(x, v):
    x = x.astype(np.float64)
    v = v.astype(np.float64)
    mu = x.mean(axis=0)
    x, v = x - mu, v - mu
    scale = np.sqrt(np.mean(np.sum(x * x, axis=1)))
    if not np.isfinite(scale) or scale < 1e-12:
        raise ValueError("Degenerate feature block")
    x, v = x / scale, v / scale
    return x @ x.T, v @ x.T


def ridge(k, kv, y):
    target = 2 * y.astype(np.float64) - 1
    mu = target.mean()
    return kv @ np.linalg.solve(k + np.eye(len(k)), target - mu) + mu


def perms(y, subject, seed):
    rng = np.random.default_rng(np.random.SeedSequence([20261215, subject, seed]))
    result = []
    for _ in range(50):
        p = np.arange(len(y))
        for c in (0, 1):
            idx = np.flatnonzero(y == c)
            if len(idx) < 2:
                raise ValueError("Too few training samples")
            q = rng.permutation(idx)
            while np.any(q == idx):
                q = rng.permutation(idx)
            p[idx] = q
        result.append(p)
    return result


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def cmp_pair(tdata, sdata, subject, seed):
    for key in ("train_y", "val_y", "train_uids", "val_uids"):
        np.testing.assert_array_equal(tdata[key], sdata[key])
    y = tdata["train_y"].reshape(-1).astype(int)
    v = tdata["val_y"].reshape(-1).astype(int)
    assert len(y) == 29 and len(v) == 14
    assert set(np.unique(y)) == {0, 1} and set(np.unique(v)) == {0, 1}
    assert len(set(tdata["train_uids"].tolist()) & set(tdata["val_uids"].tolist())) == 0
    assert len(set(tdata["train_uids"].tolist())) == 29
    assert len(set(tdata["val_uids"].tolist())) == 14
    pt = prob(tdata["val_main_logits"])
    kt, vt = gram(tdata["train_features"], tdata["val_features"])
    ks, vs = gram(sdata["train_features"], sdata["val_features"])
    st = ridge(kt, vt, y)
    ss = ridge(ks, vs, y)
    joint = ridge((kt + ks) / 2, (vt + vs) / 2, y)
    same = ridge((ks + ks) / 2, (vs + vs) / 2, y)
    np.testing.assert_allclose(same, ss, atol=1e-10, rtol=1e-10)
    sh_t, sh_s = [], []
    for p in perms(y, subject, seed):
        sh_t.append(ridge((kt[np.ix_(p, p)] + ks) / 2, (vt[:, p] + vs) / 2, y))
        sh_s.append(ridge((kt + ks[np.ix_(p, p)]) / 2, (vt + vs[:, p]) / 2, y))
    sh_t, sh_s = np.asarray(sh_t), np.asarray(sh_s)
    out = {}
    out["probe_teacher"] = ba(v, st > 0)
    out["probe_student"] = ba(v, ss > 0)
    out["probe_joint"] = ba(v, joint > 0)
    out["probe_mean"] = ba(v, (st + ss) > 0)
    out["probe_joint_minus_best"] = out["probe_joint"] - max(out["probe_teacher"], out["probe_student"])
    out["probe_shuffle_teacher"] = float(np.mean([ba(v, z > 0) for z in sh_t]))
    out["probe_shuffle_student"] = float(np.mean([ba(v, z > 0) for z in sh_s]))
    for a, b in (("joint", "teacher"), ("joint", "student"), ("joint", "mean"),
                 ("joint", "shuffle_teacher"), ("joint", "shuffle_student")):
        out["probe_" + a + "_minus_" + b] = out["probe_" + a] - out["probe_" + b]
    for name, key in (("fused", "val_fused_logits"), ("main", "val_main_logits")):
        ps = prob(sdata[key])
        tc = pt.argmax(axis=1) == v
        sc = ps.argmax(axis=1) == v
        fc = ((pt + ps) / 2).argmax(axis=1) == v
        pref = name + "_"
        out[pref + "teacher_ba"] = ba(v, pt.argmax(axis=1))
        out[pref + "student_ba"] = ba(v, ps.argmax(axis=1))
        out[pref + "fusion_ba"] = ba(v, ((pt + ps) / 2).argmax(axis=1))
        out[pref + "fusion_minus_teacher"] = out[pref + "fusion_ba"] - out[pref + "teacher_ba"]
        out[pref + "fusion_minus_student"] = out[pref + "fusion_ba"] - out[pref + "student_ba"]
        out[pref + "fusion_minus_best"] = out[pref + "fusion_ba"] - max(out[pref + "teacher_ba"], out[pref + "student_ba"])
        out[pref + "oracle_minus_best"] = 100 * np.mean([np.mean((tc | sc)[v == c]) for c in (0, 1)]) - max(out[pref + "teacher_ba"], out[pref + "student_ba"])
        for label, mask in (("both_correct", tc & sc), ("teacher_only", tc & ~sc),
                            ("student_only", sc & ~tc), ("both_wrong", ~tc & ~sc),
                            ("oracle", tc | sc), ("fusion_corrects_student", fc & ~sc),
                            ("fusion_harms_student", ~fc & sc),
                            ("fusion_corrects_teacher", fc & ~tc),
                            ("fusion_harms_teacher", ~fc & tc)):
            out[pref + label] = float(mask.mean() * 100)
            out[pref + label + "_count"] = int(mask.sum())
        out[pref + "student_error_correctable"] = float(100 * (tc & ~sc).sum() / (~sc).sum()) if (~sc).sum() else np.nan
        out[pref + "teacher_error_correctable"] = float(100 * (sc & ~tc).sum() / (~tc).sum()) if (~tc).sum() else np.nan
    return out


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summary(rows):
    metrics = [k for k in rows[0] if k not in ("subject", "seed", "teacher", "student")]
    groups = {"overall": rows}
    for field, values in (("teacher", TEACHERS), ("student", STUDENTS), ("seed", SEEDS)):
        for val in values:
            groups[field + ":" + str(val)] = [r for r in rows if r[field] == val]
    for a in TEACHERS:
        for b in STUDENTS:
            groups["pair:" + a + "/" + b] = [r for r in rows if r["teacher"] == a and r["student"] == b]
    result = []
    for group, records in groups.items():
        for metric in metrics:
            vals = []
            for sub in range(1, 10):
                per_seed = []
                for seed in SEEDS:
                    selected = [r[metric] for r in records if r["subject"] == sub and r["seed"] == seed]
                    selected = [v for v in selected if np.isfinite(v)]
                    if selected:
                        per_seed.append(float(np.mean(selected)))
                if per_seed:
                    vals.append(float(np.mean(per_seed)))
            n = len(vals)
            mean = float(np.mean(vals)) if n else float("nan")
            half = float(t.ppf(.975, n - 1) * np.std(vals, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
            result.append(dict(group=group, metric=metric, mean=mean, ci_low=mean-half, ci_high=mean+half,
                               n_subjects=n, positive=sum(v > 1e-9 for v in vals),
                               tie=sum(abs(v) <= 1e-9 for v in vals), negative=sum(v < -1e-9 for v in vals)))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--reports", type=Path, required=True)
    args = parser.parse_args()
    args.reports.mkdir(parents=True, exist_ok=False)
    rows, sources = [], []
    for sub in range(1, 10):
        for seed in SEEDS:
            root = args.features / ("s%d_seed%d" % (sub, seed))
            cache = {}
            for model in TEACHERS + STUDENTS:
                path = root / (model + ".npz")
                sources.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                cache[model] = load(path)
            for teacher in TEACHERS:
                for student in STUDENTS:
                    row = dict(subject=sub, seed=seed, teacher=teacher, student=student)
                    row.update(cmp_pair(cache[teacher], cache[student], sub, seed))
                    rows.append(row)
    write_csv(args.reports / "metric_records.csv", rows)
    write_csv(args.reports / "summary.csv", summary(rows))
    with (args.reports / "source_audit.json").open("w", encoding="utf-8") as f:
        json.dump(dict(pairs=len(rows), sources=sources, duplicate_block_check="passed",
                       shuffle_repeats=50, ridge_lambda=1, scope="calibration_inner_only",
                       shuffle="train donor rows only, within class, derangements; validation aligned"), f, indent=2)
    print("Completed", len(rows), "pairs", flush=True)


if __name__ == "__main__":
    main()
