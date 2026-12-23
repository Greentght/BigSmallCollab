#!/usr/bin/env python3
"""Build calibration-only summary_input.json and cross-arm provenance audit."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path("/data1/llx/BigSmallcollab/results/bidir/wcc_five_arm_001_9pair_3seed_v1")
DATASET = "BNCI2014001"
TEACHERS = ("cbramod", "mirepnet", "neurogpt")
STUDENTS = ("ifnet", "eegnet", "adfcnn")
SEEDS = (666, 667, 668)
SUBJECTS = tuple(range(1, 10))
ARMS = {
    "A_native": "Independent native student CE, shared by teacher.",
    "B_global": "Teacher four-window probabilities aggregated with entropy gates to one trial distribution, gate mass retained and broadcast equally over four windows.",
    "C_shuffled": "D temporal WCC with a fixed UID+seed no-fixed-point window derangement; teacher logits and matching gates move together.",
    "D_temporal": "Aligned per-window teacher temporal WCC with native CE.",
    "E_self": "Independent same-architecture CE donor with a detached train-label-only temporal probe, pooled to four windows; WCC receiver and fusion recipe.",
}


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def close_metric(actual, expected, where):
    require(math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=1e-5),
            f"metric mismatch {where}: {actual} vs {expected}")


def score(y, logits):
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    logits = np.asarray(logits)
    require(logits.ndim == 2 and logits.shape[0] == len(y), "invalid prediction array shape")
    pred = logits.argmax(axis=1)
    classes = sorted(np.unique(y).tolist())
    recalls = [float(np.mean(pred[y == c] == c) * 100.0) for c in classes]
    return {
        "accuracy_percent": float(np.mean(pred == y) * 100.0),
        "balanced_accuracy_percent": float(np.mean(recalls)),
        "per_class_recall_percent": recalls,
        "class_labels": classes,
    }


def verify_completion(folder: Path):
    completion = read_json(folder / "completion.json")
    expected = {name: sha_file(folder / name) for name in ("evaluation.json", "predictions.npz")}
    require(completion == expected, f"completion SHA mismatch: {folder}")


def load_npz(path: Path):
    # This file is restricted to inner-validation labels, UIDs, and predictions.
    return np.load(path, allow_pickle=False)


def assert_metrics(metric, computed, where):
    close_metric(metric["accuracy_percent"], computed["accuracy_percent"], where + " accuracy")
    close_metric(metric["balanced_accuracy_percent"], computed["balanced_accuracy_percent"], where + " BA")
    if "per_class_recall_percent" in metric:
        require(len(metric["per_class_recall_percent"]) == len(computed["per_class_recall_percent"]), where + " recall count")
        for i, (a, b) in enumerate(zip(metric["per_class_recall_percent"], computed["per_class_recall_percent"])):
            close_metric(a, b, where + f" recall[{i}]")


def trace_subset(**items):
    return {k: v for k, v in items.items() if v is not None}


def common_row_fields(record, teacher, student, arm, head, prediction_path, prediction_key, prediction_sha, metrics, source_kind, reuse, trace_ids):
    train_uids = record["train_uids"]
    val_uids = record["val_uids"]
    class_counts = record["class_counts"]
    return {
        "dataset": record["dataset"],
        "scope": "inner_validation",
        "teacher": teacher,
        "student": student,
        "subject": int(record["subject"]),
        "seed": int(record["seed"]),
        "arm": arm,
        "head": head,
        "shared": arm in ("A_native", "E_self"),
        "balanced_accuracy_percent": metrics["balanced_accuracy_percent"],
        "accuracy_percent": metrics["accuracy_percent"],
        "per_class_recall_percent": metrics["per_class_recall_percent"],
        "prediction_key": prediction_key,
        "prediction_path": str(prediction_path),
        "prediction_sha256": prediction_sha,
        "uid_train_sha": record["train_uid_sha256"],
        "uid_val_sha": record["val_uid_sha256"],
        "train_n": len(train_uids),
        "val_n": len(val_uids),
        "class_counts": class_counts,
        "run_identity": sha_json({
            "record_identity": record["identity"], "teacher": teacher, "student": student,
            "subject": record["subject"], "seed": record["seed"], "arm": arm, "head": head,
        }),
        "record_identity": record["identity"],
        "recipe_sha": record["source_manifest_sha256"],
        "trace_ids": trace_ids,
        "source_kind": source_kind,
        "reuse": reuse,
    }


def main():
    require(ROOT.is_dir(), f"missing result root: {ROOT}")
    require(read_json(ROOT / "queue_bcd.json").get("complete") == 81, "BCD queue not complete")
    require(not read_json(ROOT / "queue_bcd.json").get("failed"), "BCD queue has failures")
    require(read_json(ROOT / "queue_self.json").get("complete") == 81, "Self queue not complete")
    require(not read_json(ROOT / "queue_self.json").get("failed"), "Self queue has failures")

    rows = []
    audit = {
        "scope": "inner_validation",
        "queue": {},
        "record_coverage": {"bcd_groups": 0, "native_records": 0, "self_records": 0},
        "artifact_checks": 0,
        "prediction_arrays_checked": 0,
        "fold_checks": 0,
        "shared_checks": 0,
        "cross_teacher_checks": 0,
        "cross_teacher_trace_difference_counts": {},
        "cross_teacher_trace_difference_examples": [],
        "max_fold_error": 0.0,
        "coverage_by_arm_head": {},
        "identity_violations": [],
    }
    for qname in ("queue_bcd.json", "queue_self.json"):
        q = read_json(ROOT / qname)
        audit["queue"][qname] = {k: q.get(k) for k in ("complete", "total", "remaining", "failed", "elapsed_seconds")}
        require(q.get("complete") == q.get("total") == 81 and q.get("remaining") == 0 and not q.get("failed"),
                f"queue not fully successful: {qname}")

    seen_shared_native = {}
    seen_shared_self = {}
    group_records = {}
    self_records = {}

    # Validate and summarize each teacher group, deriving all metrics from inner-val NPZs.
    for subject in SUBJECTS:
        for seed in SEEDS:
            combo = f"s{subject}_seed{seed}"
            for teacher in TEACHERS:
                folder = ROOT / "runs" / DATASET / combo / teacher
                verify_completion(folder)
                rec = read_json(folder / "evaluation.json")
                require(rec["scope"] == "inner_validation", f"scope mismatch: {folder}")
                require((rec["dataset"], rec["teacher"], rec["subject"], rec["seed"]) == (DATASET, teacher, subject, seed),
                        f"group identity mismatch: {folder}")
                require(len(rec["train_uids"]) == 29 and len(rec["val_uids"]) == 14, f"unexpected fold sizes: {folder}")
                require(len(set(rec["train_uids"])) == 29 and len(set(rec["val_uids"])) == 14, f"duplicate UIDs: {folder}")
                require(set(rec["train_uids"]).isdisjoint(rec["val_uids"]), f"train/val overlap: {folder}")
                require(rec["artifact_sha256"] == sha_file(folder / "predictions.npz"), f"group prediction SHA mismatch: {folder}")
                require(rec["artifact_path"] == str(folder / "predictions.npz"), f"group artifact path mismatch: {folder}")
                group_records[(teacher, subject, seed)] = rec
                audit["record_coverage"]["bcd_groups"] += 1
                audit["artifact_checks"] += 1
                teacher_trace = rec["teacher_trace"]
                require(teacher_trace["probe_fit_scope"] == "inner_train_labels_only", f"teacher probe fit scope mismatch: {folder}")
                require(teacher_trace["updates"] > 0, f"teacher probe has no updates: {folder}")
                require(teacher_trace["target_sha256"], f"teacher target SHA missing: {folder}")
                npz_path = folder / "predictions.npz"
                with load_npz(npz_path) as z:
                    y = np.asarray(z["y"], dtype=np.int64)
                    uids = z["uids"].astype(str).tolist()
                    require(y.shape == (14,), f"validation label count mismatch: {folder}")
                    require(uids == rec["val_uids"], f"group validation UID order mismatch: {folder}")
                    expected_counts = {str(int(c)): int(np.sum(y == c)) for c in np.unique(y)}
                    require(expected_counts == rec["class_counts"]["validation"], f"group val class counts mismatch: {folder}")
                    audit["prediction_arrays_checked"] += 1
                    for student in STUDENTS:
                        st = rec["students"][student]
                        native = st["native"]
                        native_path = Path(native["artifact_path"])
                        require(native_path.is_file(), f"native artifact missing: {native_path}")
                        require(native["artifact_sha256"] == sha_file(native_path), f"native SHA mismatch: {native_path}")
                        with load_npz(native_path) as nz:
                            ny = np.asarray(nz["y"], dtype=np.int64)
                            nuids = nz["uids"].astype(str).tolist()
                            native_logits = np.asarray(nz["output"])
                        require(np.array_equal(ny, y) and nuids == uids, f"native fold mismatch: {teacher}/{student}/{combo}")
                        native_key = f"{student}_A_native_native"
                        require(native_key in z.files, f"missing A key: {native_key}")
                        a_logits = np.asarray(z[native_key])
                        require(np.array_equal(a_logits, native_logits), f"group A != shared native artifact: {teacher}/{student}/{combo}")
                        a_metric = score(y, a_logits)
                        assert_metrics(native["metrics"], a_metric, f"A {teacher}/{student}/{combo}")
                        native_batch_size = int(st.get("start_trace", {}).get("native_batch_size", 0))
                        require(native_batch_size > 0, f"missing Native batch size: {teacher}/{student}/{combo}")
                        require(native["trace"]["updates"] == math.ceil(29 / native_batch_size) * 100,
                                f"Native update count inconsistent with 100 epochs: {teacher}/{student}/{combo}")
                        seen_key = (student, subject, seed)
                        nat_identity = {
                            "artifact_sha256": native["artifact_sha256"],
                            "train_uid_sha256": rec["train_uid_sha256"],
                            "val_uid_sha256": rec["val_uid_sha256"],
                            "initial_model_sha256": native["trace"]["initial_model_sha256"],
                            "stream_end": native["trace"]["stream_end"],
                            "train_sha": native["trace"]["train_sha"],
                            "val_sha": native["trace"]["val_sha"],
                            "updates": native["trace"]["updates"],
                        }
                        if seen_key in seen_shared_native:
                            require(nat_identity == seen_shared_native[seen_key], f"Native A not shared across teachers: {seen_key}")
                        else:
                            seen_shared_native[seen_key] = nat_identity
                            row = common_row_fields(
                                rec, "shared", student, "A_native", "main", native_path,
                                "output", native["artifact_sha256"], a_metric, native["source_kind"], native.get("reuse"),
                                trace_subset(
                                    native_initial_model_sha256=native["trace"].get("initial_model_sha256"),
                                    native_stream_end=native["trace"].get("stream_end"),
                                    train_tensor_sha256=native["trace"].get("train_sha"),
                                    val_tensor_sha256=native["trace"].get("val_sha"),
                                    updates=native["trace"].get("updates"),
                                    batch_size=st.get("start_trace", {}).get("native_batch_size"),
                                    batch_order_sha256=rec.get("order_sha256"),
                                ),
                            )
                            rows.append(row)
                            audit["record_coverage"]["native_records"] += 1
                        # The group NPZ keys must agree with the JSON metrics for all B/C/D heads.
                        for arm in ("B_global", "C_shuffled", "D_temporal"):
                            arm_trace = st["arms"][arm]
                            batch_size = int(arm_trace["optimizer"]["batch_size"])
                            require(arm_trace["updates"] == math.ceil(29 / batch_size) * 100,
                                    f"update count inconsistent with 100 epochs: {teacher}/{student}/{combo}/{arm}")
                            require(arm_trace["train_sha"] == native["trace"]["train_sha"], f"train tensor differs from A: {teacher}/{student}/{combo}/{arm}")
                            require(arm_trace["val_sha"] == native["trace"]["val_sha"], f"val tensor differs from A: {teacher}/{student}/{combo}/{arm}")
                            require(arm_trace["initial_model_sha256"] == native["trace"]["initial_model_sha256"], f"initialization differs from A: {teacher}/{student}/{combo}/{arm}")
                            require(arm_trace["head_init"] == st["arms"]["D_temporal"]["head_init"], f"aux head init differs across arms: {teacher}/{student}/{combo}/{arm}")
                            require(arm_trace["stream_end"] == st["arms"]["D_temporal"]["stream_end"], f"RNG stream end differs across arms: {teacher}/{student}/{combo}/{arm}")
                            require(arm_trace["optimizer"] == st["arms"]["D_temporal"]["optimizer"], f"optimizer differs across arms: {teacher}/{student}/{combo}/{arm}")
                            require(arm_trace["alpha"] == 0.5 and arm_trace["kd_weight"] == 0.5, f"loss weights mismatch: {teacher}/{student}/{combo}/{arm}")
                            require(arm_trace["temperature"] == 4.0 and arm_trace["use_entropy_gate"], f"KD temperature/gate mismatch: {teacher}/{student}/{combo}/{arm}")
                            if arm in ("B_global", "D_temporal"):
                                require(arm_trace.get("permutation_sha256") is None, f"unexpected shuffle in {arm}")
                            else:
                                require(arm_trace.get("permutation_sha256"), f"shuffle permutation missing: {teacher}/{student}/{combo}")
                            require(arm_trace["max_abs_fold_error"] < 1e-4, f"fold mismatch exceeds tolerance: {teacher}/{student}/{combo}/{arm}")
                            audit["max_fold_error"] = max(audit["max_fold_error"], float(arm_trace["max_abs_fold_error"]))
                            audit["fold_checks"] += 1
                            for head in ("main", "aux", "fused"):
                                key = f"{student}_{arm}_{head}"
                                require(key in z.files, f"missing prediction key: {key}")
                                metrics = score(y, z[key])
                                assert_metrics(st["metrics"][arm][head], metrics, f"{teacher}/{student}/{combo}/{arm}/{head}")
                                trace_ids = trace_subset(
                                    group_identity=rec["identity"],
                                    teacher_target_sha256=teacher_trace.get("target_sha256"),
                                    teacher_targets_sha256=rec.get("teacher_targets_sha256"),
                                    teacher_initial_model_sha256=teacher_trace.get("initial_model_sha256"),
                                    teacher_order_sha256=teacher_trace.get("order_sha256"),
                                    teacher_probe_initial_sha256=teacher_trace.get("probe_initial_sha"),
                                    receiver_initial_model_sha256=arm_trace.get("initial_model_sha256"),
                                    auxiliary_head_init_sha256=arm_trace.get("head_init"),
                                    receiver_stream_end_sha256=arm_trace.get("stream_end"),
                                    train_tensor_sha256=arm_trace.get("train_sha"),
                                    val_tensor_sha256=arm_trace.get("val_sha"),
                                    batch_order_sha256=rec.get("order_sha256"),
                                    permutation_sha256=arm_trace.get("permutation_sha256"),
                                    fold_error=arm_trace.get("max_abs_fold_error"),
                                    updates=arm_trace.get("updates"),
                                    optimizer=arm_trace.get("optimizer"),
                                    temperature=arm_trace.get("temperature"),
                                    alpha=arm_trace.get("alpha"),
                                    kd_weight=arm_trace.get("kd_weight"),
                                )
                                rows.append(common_row_fields(
                                    rec, teacher, student, arm, head, npz_path, key,
                                    rec["artifact_sha256"], metrics, "trained_here", None, trace_ids,
                                ))

    # Self-WCC: one independently trained donor/receiver per student x subject x seed.
    for subject in SUBJECTS:
        for seed in SEEDS:
            combo = f"s{subject}_seed{seed}"
            for student in STUDENTS:
                folder = ROOT / "self" / DATASET / combo / student
                verify_completion(folder)
                rec = read_json(folder / "evaluation.json")
                require(rec["scope"] == "inner_validation" and rec["arm"] == "E_self", f"Self scope/arm mismatch: {folder}")
                require((rec["dataset"], rec["student"], rec["subject"], rec["seed"]) == (DATASET, student, subject, seed),
                        f"Self identity mismatch: {folder}")
                require(len(rec["train_uids"]) == 29 and len(rec["val_uids"]) == 14, f"Self fold sizes mismatch: {folder}")
                require(rec["donor_trace"]["detach_verified"] is True, f"Self donor detach not verified: {folder}")
                require(rec["donor_trace"]["validation_labels_used_for_probe_fit"] is False, f"validation labels entered probe fit: {folder}")
                require(rec["donor_trace"]["probe_fit_scope"] == "inner_train_labels_only", f"Self probe fit scope mismatch: {folder}")
                require(rec["donor_trace"]["target_transform"] == "adaptive_avg_pool1d native probe maps to 4 WCC windows", f"Self target transform mismatch: {folder}")
                batch_size = int(rec["receiver_trace"]["optimizer"]["batch_size"])
                require(rec["receiver_trace"]["updates"] == math.ceil(29 / batch_size) * 100 and
                        rec["receiver_trace"]["alpha"] == 0.5 and rec["receiver_trace"]["kd_weight"] == 0.5,
                        f"Self receiver recipe mismatch: {folder}")
                require(rec["receiver_trace"]["initial_model_sha256"] == rec["receiver_start_trace"]["initial_model_sha256"],
                        f"Self receiver start replay mismatch: {folder}")
                require(rec["receiver_trace"]["train_sha"] == rec["receiver_start_trace"]["train_sha"] and
                        rec["receiver_trace"]["val_sha"] == rec["receiver_start_trace"]["val_sha"],
                        f"Self input hashes differ from start replay: {folder}")
                require(rec["receiver_trace"]["max_abs_fold_error"] < 1e-4, f"Self fold mismatch exceeds tolerance: {folder}")
                audit["max_fold_error"] = max(audit["max_fold_error"], float(rec["receiver_trace"]["max_abs_fold_error"]))
                audit["fold_checks"] += 1
                npz_path = folder / "predictions.npz"
                require(rec["artifact_sha256"] == sha_file(npz_path), f"Self NPZ hash mismatch: {folder}")
                require(rec["artifact_path"] == str(npz_path), f"Self NPZ path mismatch: {folder}")
                with load_npz(npz_path) as z:
                    y = np.asarray(z["y"], dtype=np.int64)
                    uids = z["uids"].astype(str).tolist()
                    require(y.shape == (14,) and uids == rec["val_uids"], f"Self validation rows/UIDs mismatch: {folder}")
                    audit["prediction_arrays_checked"] += 1
                    for head in ("main", "aux", "fused"):
                        key = f"E_self_{head}"
                        metrics = score(y, z[key])
                        assert_metrics(rec["metrics"][head], metrics, f"E/{student}/{combo}/{head}")
                        row = common_row_fields(
                            rec, "shared", student, "E_self", head, npz_path, key,
                            rec["artifact_sha256"], metrics, "trained_here", None,
                            trace_subset(
                                self_identity=rec["identity"],
                                donor_initial_model_sha256=rec["donor_trace"].get("donor_initial_model_sha256"),
                                donor_seed=rec["donor_trace"].get("donor_seed"),
                                donor_probe_initial_sha256=rec["donor_trace"].get("probe_initial_sha"),
                                donor_probe_seed=rec["donor_trace"].get("probe_seed"),
                                donor_target_sha256=rec["donor_trace"].get("target_sha256"),
                                donor_order_sha256=rec["donor_trace"].get("order_sha256"),
                                donor_runner_sha256=rec["donor_trace"].get("self_runner_sha256"),
                                target_transform=rec["donor_trace"].get("target_transform"),
                                detach_verified=rec["donor_trace"].get("detach_verified"),
                                receiver_initial_model_sha256=rec["receiver_trace"].get("initial_model_sha256"),
                                auxiliary_head_init_sha256=rec["receiver_trace"].get("head_init"),
                                receiver_stream_end_sha256=rec["receiver_trace"].get("stream_end"),
                                train_tensor_sha256=rec["receiver_trace"].get("train_sha"),
                                val_tensor_sha256=rec["receiver_trace"].get("val_sha"),
                                batch_order_sha256=rec.get("order_sha256"),
                                fold_error=rec["receiver_trace"].get("max_abs_fold_error"),
                                updates=rec["receiver_trace"].get("updates"),
                                optimizer=rec["receiver_trace"].get("optimizer"),
                                temperature=rec["receiver_trace"].get("temperature"),
                                alpha=rec["receiver_trace"].get("alpha"),
                                kd_weight=rec["receiver_trace"].get("kd_weight"),
                            ),
                        )
                        rows.append(row)
                seen_shared_self[(student, subject, seed)] = rec
                audit["record_coverage"]["self_records"] += 1

    # Cross-teacher identity/fold and A/E shared-count checks.
    for student in STUDENTS:
        for subject in SUBJECTS:
            for seed in SEEDS:
                k = (student, subject, seed)
                require(k in seen_shared_native and k in seen_shared_self, f"missing shared A/E: {k}")
                n = seen_shared_native[k]
                e = seen_shared_self[k]
                require(e["shared_key"] == "student x subject x seed", f"unexpected E shared key: {k}")
                require(e["train_uid_sha256"] == n["train_uid_sha256"] and e["val_uid_sha256"] == n["val_uid_sha256"],
                        f"A/E UID fold mismatch: {k}")
                require(e["receiver_trace"]["initial_model_sha256"] == n["initial_model_sha256"], f"A/E initial model mismatch: {k}")
                require(e["receiver_trace"]["train_sha"] == n["train_sha"] and e["receiver_trace"]["val_sha"] == n["val_sha"],
                        f"A/E input mismatch: {k}")
                require(e["receiver_trace"]["head_init"], f"missing E auxiliary head initialization: {k}")
                audit["shared_checks"] += 1
                # All three teachers use the same fixed subject/seed split, Native artifact,
                # and receiver initialization/order for the same student.
                refs = [group_records[(teacher, subject, seed)] for teacher in TEACHERS]
                base = refs[0]
                for other in refs[1:]:
                    require(other["train_uid_sha256"] == base["train_uid_sha256"] and other["val_uid_sha256"] == base["val_uid_sha256"],
                            f"teacher groups differ in UID split: {k}")
                    require(other["train_uids"] == base["train_uids"] and other["val_uids"] == base["val_uids"],
                            f"teacher groups differ in UID order: {k}")
                    if other["order_sha256"] != base["order_sha256"]:
                        field = "teacher_order_sha256"
                        audit["cross_teacher_trace_difference_counts"][field] = audit["cross_teacher_trace_difference_counts"].get(field, 0) + 1
                        if len(audit["cross_teacher_trace_difference_examples"]) < 20:
                            audit["cross_teacher_trace_difference_examples"].append({"key": k, "field": field})
                    for arm in ("B_global", "C_shuffled", "D_temporal"):
                        a = base["students"][student]["arms"][arm]
                        b = other["students"][student]["arms"][arm]
                        for key in ("initial_model_sha256", "head_init", "train_sha", "val_sha", "stream_end", "updates", "optimizer"):
                            if a[key] != b[key]:
                                field = f"{arm}.{key}"
                                audit["cross_teacher_trace_difference_counts"][field] = audit["cross_teacher_trace_difference_counts"].get(field, 0) + 1
                                if len(audit["cross_teacher_trace_difference_examples"]) < 20:
                                    audit["cross_teacher_trace_difference_examples"].append({"key": k, "field": field})
                audit["cross_teacher_checks"] += 1

    require(audit["record_coverage"] == {"bcd_groups": 81, "native_records": 81, "self_records": 81},
            f"record coverage mismatch: {audit['record_coverage']}")
    require(len(rows) == 2511, f"unexpected summary row count: {len(rows)}")
    for row in rows:
        require(row["scope"] == "inner_validation" and row["val_n"] == 14 and row["train_n"] == 29,
                "invalid row scope/fold")
        key = (row["arm"], row["head"])
        audit["coverage_by_arm_head"][f"{key[0]}:{key[1]}"] = audit["coverage_by_arm_head"].get(f"{key[0]}:{key[1]}", 0) + 1
    expected = {
        "A_native:main": 81,
        **{f"E_self:{h}": 81 for h in ("main", "aux", "fused")},
        **{f"{arm}:{h}": 243 for arm in ("B_global", "C_shuffled", "D_temporal") for h in ("main", "aux", "fused")},
    }
    require(audit["coverage_by_arm_head"] == expected, f"arm/head coverage mismatch: {audit['coverage_by_arm_head']}")

    payload = {
        "meta": {
            "schema_version": "wcc_five_arm_summary_input_v1",
            "dataset": DATASET,
            "scope": "inner_validation",
            "artifact_root": str(ROOT),
            "source_root": "/home/lixinli/BigSmallCollab",
            "teachers": list(TEACHERS),
            "students": list(STUDENTS),
            "subjects": list(SUBJECTS),
            "seeds": list(SEEDS),
            "train_n": 29,
            "val_n": 14,
            "arms": ARMS,
            "summary_row_count": len(rows),
            "coverage_by_arm_head": audit["coverage_by_arm_head"],
            "metrics_recomputed_from_inner_validation_predictions": True,
            "prediction_scope": "The attached arrays contain only inner-validation labels, UIDs, and predictions.",
        },
        "runs": rows,
    }
    out = ROOT / "summary_input.json"
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(out)
    audit["summary_input_path"] = str(out)
    audit["summary_input_sha256"] = sha_file(out)
    audit["summary_rows"] = len(rows)
    audit_path = ROOT / "summary_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({
        "summary_input": str(out),
        "summary_input_sha256": audit["summary_input_sha256"],
        "rows": len(rows),
        "coverage_by_arm_head": audit["coverage_by_arm_head"],
        "audit": str(audit_path),
        "audit_checks": audit,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
