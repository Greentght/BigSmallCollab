"""Verify matched inner-validation predictions and diagnostics for temporal controls."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

BASE = Path("/data1/llx/BigSmallcollab/results/bidir")
FIVE = BASE / "wcc_five_arm_001_9pair_3seed_v1"
GLOBAL = BASE / "wcc_global_controls_001_9pair_3seed_v1"
NEW = BASE / "wcc_temporal_regularization_001_9pair_3seed_v2"
TEACHERS = ("mirepnet", "cbramod", "neurogpt")
STUDENTS = ("ifnet", "eegnet", "adfcnn")
SUBJECTS = (1, 2, 3, 4, 5, 6, 7, 8, 9)
SEEDS = (666, 667, 668)
ARMS = ("A_native", "B_global", "F_pooled", "I_temporal_ce", "J_pooled_ce",
        "K_consistency", "L_hard_gated")
SHARED = {"A_native", "I_temporal_ce", "J_pooled_ce", "K_consistency"}
HEADS = ("main", "aux", "fused")


def no_outer(value):
    if isinstance(value, dict):
        for k, v in value.items():
            if k.lower().startswith("test_"):
                raise ValueError(f"Prohibited outer-test field {k}")
            no_outer(v)
    elif isinstance(value, list):
        for v in value:
            no_outer(v)


def parse_key(r):
    arm = r["arm"]
    t = str(r["teacher"]).lower()
    s = str(r["student"]).lower()
    u = int(str(r["subject"]).lstrip("sS"))
    z = int(r["seed"])
    h = r["head"]
    if "shared" in r and bool(r["shared"]) != (arm in SHARED):
        raise ValueError(f"Incorrect shared flag {arm}")
    return t, s, u, z, arm, h


def expected_path_and_key(key):
    t, s, u, z, a, h = key
    group = f"s{u}_seed{z}"
    if a == "A_native":
        return FIVE / "native" / "BNCI2014001" / group / s / "predictions.npz", "output"
    if a == "B_global":
        return FIVE / "runs" / "BNCI2014001" / group / t / "predictions.npz", f"{s}_{a}_{h}"
    if a == "F_pooled":
        return GLOBAL / "runs" / "BNCI2014001" / group / t / "predictions.npz", f"{s}_{a}_{h}"
    return NEW / "runs" / "BNCI2014001" / group / ("none" if a in SHARED else t) / "predictions.npz", f"{s}_{a}_{h}"


def softmax(x, axis):
    x = x - x.max(axis=axis, keepdims=True)
    v = np.exp(x)
    return v / v.sum(axis=axis, keepdims=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    payload = json.loads(raw)
    no_outer(payload)
    legacy_raw = (GLOBAL / "summary_input.json").read_bytes()
    if hashlib.sha256(legacy_raw).hexdigest() != "74fc3a14a8b06c97cdc7f2788fd342ad66e4854d58ba4f8bbee5c146dd621bb9":
        raise ValueError("Legacy input SHA256 mismatch")
    legacy = json.loads(legacy_raw)
    no_outer(legacy)
    rows = ([r for r in legacy["runs"] if r["arm"] in ARMS[:3]] +
            [r for r in payload["runs"] if r["arm"] in ARMS[3:]])
    expected = {(t, s, u, z, a, h) for a in ARMS
                for t in (("shared",) if a in SHARED else TEACHERS)
                for s in STUDENTS for u in SUBJECTS for z in SEEDS
                for h in (("main",) if a == "A_native" else HEADS)}
    seen, archives, uid_groups, train_hashes, val_hashes = set(), {}, {}, {}, {}
    details, collapse, counts = [], [], Counter()
    max_ba, max_acc = 0.0, 0.0
    for row in rows:
        key = parse_key(row)
        t, s, u, z, a, h = key
        if key not in expected or key in seen:
            raise ValueError(f"Unexpected or duplicate {key}")
        seen.add(key)
        if row.get("dataset", payload["meta"].get("dataset")) != "BNCI2014001" or row.get("scope", payload["meta"].get("scope")) != "inner_validation":
            raise ValueError(f"Wrong dataset or scope {key}")
        path, pred_key = expected_path_and_key(key)
        if Path(row["prediction_path"]).resolve() != path.resolve() or row["prediction_key"] != pred_key:
            raise ValueError(f"Unexpected prediction source {key}")
        if path not in archives:
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path, allow_pickle=False) as data:
                arrays = {k: data[k].copy() for k in data.files if k == "y" or k == "uids" or
                          k.startswith(tuple(s + "_" for s in STUDENTS)) or k == "output"}
            labels = np.asarray(arrays["y"]).reshape(-1)
            uids = [str(v) for v in np.asarray(arrays["uids"]).reshape(-1).tolist()]
            if len(labels) != 14 or len(uids) != 14 or len(set(uids)) != 14:
                raise ValueError(f"Invalid labels or UIDs {path}")
            if any(np.sum(labels == c) != 7 for c in (0, 1)):
                raise ValueError(f"Unbalanced validation labels {path}")
            archives[path] = sha, arrays, labels, uids
        sha, arrays, labels, uids = archives[path]
        if sha != row["prediction_sha256"]:
            raise ValueError(f"SHA256 mismatch {key}")
        group = u, z
        mapping = dict(zip(uids, labels.tolist()))
        if group in uid_groups and uid_groups[group] != mapping:
            raise ValueError(f"Paired UID or label mismatch {key}")
        uid_groups[group] = mapping
        for field, store in (("uid_train_sha", train_hashes), ("uid_val_sha", val_hashes)):
            value = row[field]
            if not isinstance(value, str) or len(value) != 64 or (group in store and store[group] != value):
                raise ValueError(f"Paired {field} mismatch {key}")
            store[group] = value
        scores = arrays[pred_key]
        if scores.shape != (14, 2) or not np.all(np.isfinite(scores)):
            raise ValueError(f"Invalid score shape or values {key}: {scores.shape}")
        pred = scores.argmax(axis=1)
        ba = 50 * sum(float(np.mean(pred[labels == c] == c)) for c in (0, 1))
        acc = 100 * float(np.mean(pred == labels))
        be = abs(ba - float(row["balanced_accuracy_percent"]))
        ae = abs(acc - float(row["accuracy_percent"]))
        max_ba, max_acc = max(max_ba, be), max(max_acc, ae)
        if not np.isfinite(be + ae) or max(be, ae) > 1e-9:
            raise ValueError(f"Metric mismatch {key} {be} {ae}")
        counts[a, h] += 1
        details.append({"key": key, "ba": ba, "acc": acc})
        if a == "K_consistency" and h == "aux":
            windows = arrays[f"{s}_{a}_windows"]
            if windows.shape != (14, 2, 4) or not np.all(np.isfinite(windows)):
                raise ValueError(f"Invalid window shape {key}: {windows.shape}")
            p = softmax(windows / 4.0, axis=1)[:, 0, :]
            pm = p.mean(axis=1)
            collapse.append({"student": s, "subject": u, "seed": z,
                             "p0_std_across_trials": float(pm.std()),
                             "p0_mean": float(pm.mean()),
                             "mean_window_abs_deviation": float(np.abs(p - pm[:, None]).mean()),
                             "class0_prediction_fraction": float(np.mean(pred == 0))})
    missing = expected - seen
    if missing:
        raise ValueError(f"Missing {len(missing)} keys: {sorted(missing)[:10]}")
    result = {"status": "PASS", "scope": "inner_validation", "rows": len(rows),
              "archives": len(archives), "subject_seed_groups": len(uid_groups),
              "max_ba_error_pp": max_ba, "max_accuracy_error_pp": max_acc,
              "counts": {f"{a}|{h}": n for (a, h), n in sorted(counts.items())},
              "input_sha256": hashlib.sha256(raw).hexdigest(), "collapse": collapse}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "collapse"}, sort_keys=True))


if __name__ == "__main__":
    main()
