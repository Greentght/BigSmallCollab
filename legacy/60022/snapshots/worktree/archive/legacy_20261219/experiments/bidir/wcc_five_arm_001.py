"""Calibration-only five-arm BNCI2014001 WCC experiment."""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
             "BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[_key] = "1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import csv
import fcntl
import hashlib
import itertools
import json
import math
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from collab.all45_nocam_vs_kd import ensemble_scores, take
from collab.direct_fc_kd import effective_kd_weight
from collab.unified_pack4_probe import UnifiedPack4TeacherProbe
from collab.window_class_cam_kd import WindowClassCAMKDLoss
from experiments.bidir import ce_rng_replay as replay
from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import wcc_final_protocol as protocol
from experiments.bidir import wcc_head_controls as old
from experiments.bidir.run_wcc_final import _setup_device, fold as fold_head, receiver
from experiments.bidir.wcc_final_preprocessing import prepare_input as prepare_teacher_input
from experiments.storage import BNCI14001_SOURCE_ROOT, RESULTS_ROOT, require_external_output

DATASET = "BNCI2014001"
ROOT = require_external_output(RESULTS_ROOT / "bidir/wcc_five_arm_001_9pair_3seed_v1")
TEACHERS = ("cbramod", "mirepnet", "neurogpt")
STUDENTS = ("ifnet", "eegnet", "adfcnn")
SEEDS = (666, 667, 668)
SELF_DONOR_OFFSET = 5000003
OLD_PROTOCOL_SHA = "6d24269a105df7c7b58051966ec609fe13321982c9a908143ca59007ab2b2739"
CURRENT_PROTOCOL_SHA = "545a18a2a36e49f234aae9864e737e70da55ce67d1c4ad7d9979438ccb290fc7"
MANIFEST_PATH = ROOT / "manifest.json"
PILOT_PATH = ROOT / "pilot_verified.json"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    tmp.replace(path)


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + str(os.getpid()) + ".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def digest(value):
    return fixed.digest(value)


def entry(frozen, teacher, student):
    return frozen["parameters"][DATASET][teacher + "_" + student][protocol.ARM]


def opt_config(record):
    return dict(
        optimizer=record["optimizer_type"], lr=float(record["lr"]),
        weight_decay=float(record["weight_decay"]), batch_size=int(record["batch_size"]),
        optimizer_eps=float(record["optimizer_eps"]),
        optimizer_betas=list(record["optimizer_betas"]),
        clip_grad_norm=float(record["clip_grad_norm"]),
        label_smoothing=float(record["label_smoothing"]),
    )


def validate_frozen(frozen):
    check(frozen["protocol"] == fixed.load_protocol(), "Few-shot protocol differs from frozen protocol")
    protocol.validate_parameter_rules(frozen["parameters"])
    check(DATASET in frozen["parameters"] and frozen["total_jobs"] > 0, "Frozen WCC config is incomplete")
    for name in TEACHERS:
        rec = frozen["weights"][name]
        check(protocol.content_sha(rec["path"]) == rec["sha256"], "Teacher weight hash differs: " + name)
    for student in STUDENTS:
        rows = [entry(frozen, t, student) for t in TEACHERS]
        check(all(x["student"] == rows[0]["student"] for x in rows), "Student optimizer differs by teacher")
        check(all(x["module"] == rows[0]["module"] for x in rows), "Receiver recipe differs by teacher")
    for teacher in TEACHERS:
        rows = [entry(frozen, teacher, s) for s in STUDENTS]
        check(all(x["teacher"] == rows[0]["teacher"] for x in rows), "Teacher optimizer differs by student")
        def teacher_module(value):
            result = dict(value)
            result.pop("head_lr_mult", None)
            return result
        check(all(teacher_module(x["module"]) == teacher_module(rows[0]["module"]) for x in rows),
              "Teacher probe recipe differs by student")


def manifest(frozen, persist=True):
    validate_frozen(frozen)
    files = (
        "experiments/bidir/wcc_five_arm_001.py",
        "experiments/bidir/wcc_head_controls.py",
        "experiments/bidir/ce_rng_replay.py",
        "experiments/bidir/fixed_fewshot.py",
        "experiments/bidir/wcc_final_protocol.py",
        "experiments/bidir/run_wcc_final.py",
        "experiments/bidir/wcc_final_preprocessing.py",
        "collab/unified_pack4_probe.py",
        "collab/window_class_cam_kd.py",
        "collab/temporal_cam.py",
        "collab/wcc_final_adfcnn.py",
        "collab/all45_nocam_vs_kd.py",
        "collab/direct_fc_kd.py",
    )
    doc = dict(
        name="wcc_five_arm_001_9pair_3seed_v1",
        scope="inner_validation_only", dataset=DATASET, task="two_class",
        subjects=list(range(1, 10)), seeds=list(SEEDS),
        teachers=list(TEACHERS), students=list(STUDENTS),
        arms=["A_native", "B_global", "C_shuffled", "D_temporal", "E_self"],
        split=dict(
            source="frozen calibration_uids only",
            inner_validation="last floor(n/3) per class in calibration UID order",
            train_n=29, val_n=14,
            raw_access="mmap X.npy, gather only whitelisted calibration UID rows; labels read only after UID match",
            preprocessing_fit="training fold only; validation transformed only",
        ),
        recipe=dict(
            epochs=100, base="native CE + 4-window detached head; alpha=0.5",
            B="T-softmax across windows weighted by T=1 entropy gate, one trial distribution broadcast to four windows; preserve total gate mass uniformly",
            C="fixed UID+seed keyed no-fixed-point window derangement; target logits and corresponding gates move together",
            D="original aligned per-window WCC",
            E="independent same-architecture CE donor with detached time probe trained only on inner train labels",
            teacher_probe="UnifiedPack4 shared linear; T=4; entropy gate; train labels only",
            loss="native CE + scheduled T^2 entropy-gated KL; no class weights for this MI task",
            adfcnn_receiver="branch_aligned_interval_overlap_v1",
        ),
        protocol=dict(
            seeds=list(frozen["protocol"]["seeds"]),
            calibration_fraction=frozen["protocol"]["calibration_fraction"],
            sample_rate=frozen["protocol"]["sample_rate"],
            time_seconds=frozen["protocol"]["time_seconds"],
            cpu_threads=1, loader_workers=0, tf32=False,
        ),
        parameters={t + "_" + s: entry(frozen, t, s) for t in TEACHERS for s in STUDENTS},
        frozen_sha256=fixed.sha(protocol.ROOT / "frozen.json"),
        teacher_weight_sha256={t: frozen["weights"][t]["sha256"] for t in TEACHERS},
        code_sha256={n: fixed.sha(fixed.ROOT / n) for n in files},
        runtime=dict(torch=str(torch.__version__), numpy=str(np.__version__)),
    )
    if persist:
        ROOT.mkdir(parents=True, exist_ok=True)
        if MANIFEST_PATH.exists():
            previous = protocol.read(MANIFEST_PATH)
            if previous != doc:
                completed = list(ROOT.rglob("completion.json"))
                check(not completed, "Five-arm manifest cannot change after a completed artifact exists")
                archive = ROOT / ("manifest.preflight_" + fixed.sha(MANIFEST_PATH)[:12] + ".json")
                if not archive.exists():
                    write_json(archive, previous)
                write_json(MANIFEST_PATH, doc)
        else:
            write_json(MANIFEST_PATH, doc)
    return doc


def get_frozen():
    frozen = protocol.read(protocol.ROOT / "frozen.json")
    validate_frozen(frozen)
    return frozen


def inner_split(frozen, subject, seed):
    """Read only source rows named by frozen calibration UIDs."""
    check(subject in range(1, 10) and seed in SEEDS, "Outside authorized subject/seed")
    rec = frozen["splits"][f"{DATASET}:{subject - 1}:{seed}"]
    uids = list(rec["calibration_uids"])
    check(len(uids) == len(set(uids)) == int(rec["n_cal"]), "Bad calibration UID list")
    src_manifest = BNCI14001_SOURCE_ROOT / "manifest.json"
    src_sha = fixed.sha(src_manifest)
    check(src_sha == rec["source_manifest_sha256"], "Source manifest hash differs")
    allow = set(uids)
    found = {}
    with (BNCI14001_SOURCE_ROOT / "trials.csv").open(newline="") as stream:
        for row_index, row in enumerate(csv.DictReader(stream)):
            uid = row.get("trial_uid", "")
            if uid not in allow:
                continue
            subj = int(row.get("subject_zero_based", row.get("subject", -1)))
            if "subject_zero_based" not in row and subj > 0:
                subj -= 1
            check(subj == subject - 1 and row.get("session") == "0train",
                  "Calibration UID points outside the selected subject/session")
            # Read label only after the row matches the frozen calibration UID whitelist.
            found[uid] = (row_index, int(row["label_id"]))
    check(set(found) == allow, "Frozen calibration UIDs do not map exactly")
    xmap = np.load(BNCI14001_SOURCE_ROOT / "X.npy", mmap_mode="r", allow_pickle=False)
    check(xmap.ndim == 3 and xmap.shape[1] == 22 and xmap.shape[2] >= 1000,
          "Unexpected wide source shape")
    raw = np.stack([np.asarray(xmap[found[u][0], :, :1000]) for u in uids])
    y = np.asarray([found[u][1] for u in uids], dtype=np.int64)
    check(len(y) == 43 and set(np.unique(y).tolist()) == {0, 1}, "Expected 43 two-class calibration trials")
    it, iv = old.holdout(y)
    train_uids = [uids[int(i)] for i in it]
    val_uids = [uids[int(i)] for i in iv]
    check(len(it) == 29 and len(iv) == 14, "Expected 29/14 calibration inner split")
    split = dict(
        x_cal_raw=raw[it], y_cal=y[it], x_test_raw=raw[iv], y_test=y[iv],
    )
    counts = {
        "calibration": {str(int(c)): int(np.sum(y == c)) for c in np.unique(y)},
        "train": {str(int(c)): int(np.sum(split["y_cal"] == c)) for c in np.unique(y)},
        "validation": {str(int(c)): int(np.sum(split["y_test"] == c)) for c in np.unique(y)},
    }
    return dict(
        split=split, train_uids=train_uids, val_uids=val_uids,
        source_manifest_sha256=src_sha,
        calibration_uid_sha256=fixed.uid_hash(uids),
        train_uid_sha256=fixed.uid_hash(train_uids),
        val_uid_sha256=fixed.uid_hash(val_uids), class_counts=counts,
    )


def make_orders(inputs, seed, frozen, device):
    gen = torch.Generator(device="cpu").manual_seed(seed + int(frozen["protocol"]["shuffle_seed_offset"]))
    orders = [torch.randperm(len(inputs["split"]["y_cal"]), generator=gen).to(device) for _ in range(100)]
    return orders, fixed.array_sha(torch.stack(orders).cpu().numpy())


def student_ref(frozen, student, subject, seed):
    key = protocol.ref_key("neurogpt_" + student, DATASET, subject - 1, seed)
    return frozen["references"][key]["ce"][student]


def teacher_ref(frozen, teacher, subject, seed):
    key = protocol.ref_key(teacher + "_ifnet", DATASET, subject - 1, seed)
    return frozen["references"][key]["ce"][teacher]


def build_student(frozen, student, subject, seed, split, device):
    adapter, net, rng, trace = replay.build(
        student, DATASET, split, 2, seed, device, student_ref(frozen, student, subject, seed),
        frozen["protocol"],
    )
    train, val, _prep = fixed.prepare_input(student, DATASET, split, adapter)
    trace.update(train_sha=fixed.array_sha(train.numpy()), val_sha=fixed.array_sha(val.numpy()))
    return adapter, net, rng, train.to(device), val.to(device), trace


def optimizer(model, cfg):
    cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[cfg["optimizer"]]
    opt = cls(model.parameters(), lr=cfg["lr"], betas=tuple(cfg["optimizer_betas"]),
              eps=cfg["optimizer_eps"], weight_decay=cfg["weight_decay"])
    opt.param_groups[0]["base_lr"] = cfg["lr"]
    return opt


def stream_digest(rng):
    return fixed.digest({
        k: fixed.array_sha(v.cpu().numpy()) if torch.is_tensor(v) else v
        for k, v in rng.save().items()
    })


def metric(y, scores):
    y = np.asarray(y)
    p = np.asarray(scores).argmax(1)
    recall = [float(np.mean(p[y == c] == c) * 100) for c in sorted(np.unique(y))]
    return dict(
        accuracy_percent=float(np.mean(p == y) * 100),
        balanced_accuracy_percent=float(np.mean(recall)),
        per_class_recall_percent=recall,
    )


def code_reuse_audit():
    path = old.ROOT / "manifest.json"
    if not path.is_file():
        return None
    previous = protocol.read(path)
    if previous.get("scope") != "inner_validation":
        return None
    code = previous.get("code", {})
    mismatched = {
        name for name, sha in code.items()
        if not (fixed.ROOT / name).is_file() or fixed.sha(fixed.ROOT / name) != sha
    }
    if mismatched != {"experiments/bidir/wcc_final_protocol.py"}:
        return None
    if code.get("experiments/bidir/wcc_final_protocol.py") != OLD_PROTOCOL_SHA:
        return None
    if fixed.sha(fixed.ROOT / "experiments/bidir/wcc_final_protocol.py") != CURRENT_PROTOCOL_SHA:
        return None
    if previous.get("source_frozen_sha256", [None])[0] != fixed.sha(protocol.ROOT / "frozen.json"):
        return None
    return dict(
        manifest_sha256=fixed.digest(previous),
        allowed_code_delta=dict(
            path="experiments/bidir/wcc_final_protocol.py",
            old_sha256=OLD_PROTOCOL_SHA, current_sha256=CURRENT_PROTOCOL_SHA,
            meaning="frozen/validation acceptance and audit-only code",
        ),
    )


def old_run(subject, seed):
    return old.ROOT / "runs" / DATASET / f"s{subject}_seed{seed}"


def completed_old_record(folder):
    if not (folder / "completion.json").is_file():
        return None
    try:
        completion = protocol.read(folder / "completion.json")
        expected = {n: fixed.sha(folder / n) for n in ("evaluation.json", "predictions.npz")}
        if completion != expected:
            return None
        audit = code_reuse_audit()
        if audit is None:
            return None
        rec = protocol.read(folder / "evaluation.json")
        if (rec.get("manifest") != audit["manifest_sha256"]
                or rec.get("job") is None
                or rec.get("scope") not in (None, "inner_validation")):
            return None
        return rec, audit, expected["predictions.npz"]
    except (OSError, ValueError, KeyError):
        return None


def old_native_candidate(subject, seed, student, inputs, start, order_sha, frozen):
    folder = old_run(subject, seed)
    completed = completed_old_record(folder)
    if completed is None:
        return None
    rec, audit, pred_sha = completed
    if (rec["job"] != [DATASET, subject, seed]
            or rec.get("source") != inputs["source_manifest_sha256"]
            or rec.get("train") != inputs["train_uids"]
            or rec.get("val") != inputs["val_uids"]
            or rec.get("orders_sha") != order_sha):
        return None
    student_rec = rec.get("students", {}).get(student, {})
    start_rec = student_rec.get("trace", {})
    arm = student_rec.get("arms", {}).get("native", {})
    expected_updates = 100 * math.ceil(29 / opt_config(entry(frozen, "neurogpt", student)["student"])["batch_size"])
    if (start_rec.get("initial_model_sha256") != start[-1].get("initial_model_sha256")
            or start_rec.get("train_sha") != start[-1]["train_sha"]
            or start_rec.get("val_sha") != start[-1]["val_sha"]
            or arm.get("head_init") is not None or arm.get("head_lr") is not None
            or int(arm.get("updates", -1)) != expected_updates):
        return None
    with np.load(folder / "predictions.npz", allow_pickle=False) as z:
        y, uids, scores = z["y"], z["uids"].astype(str), z[student + "_native"]
    if not np.array_equal(y, inputs["split"]["y_test"]) or uids.tolist() != inputs["val_uids"]:
        return None
    return dict(
        scores=scores.copy(), trace=arm, start_trace=start_rec,
        source_path=str(folder / "predictions.npz"), source_sha256=pred_sha,
        evaluation_sha256=fixed.sha(folder / "evaluation.json"),
        old_manifest_sha256=audit["manifest_sha256"],
        allowed_code_delta=audit["allowed_code_delta"],
    )


def save_result(folder, identity, evaluation, arrays):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "completion.json").exists():
        check(valid_result(folder, identity), "Existing output is corrupt or has different identity")
        return
    save_npz(folder / "predictions.npz", **arrays)
    evaluation["artifact_path"] = str(folder / "predictions.npz")
    evaluation["artifact_sha256"] = fixed.sha(folder / "predictions.npz")
    write_json(folder / "evaluation.json", evaluation)
    write_json(folder / "completion.json", {
        n: fixed.sha(folder / n) for n in ("evaluation.json", "predictions.npz")
    })


def valid_result(folder, identity):
    folder = Path(folder)
    if not (folder / "completion.json").is_file():
        return False
    check(protocol.read(folder / "completion.json") == {
        n: fixed.sha(folder / n) for n in ("evaluation.json", "predictions.npz")
    }, "Completion hash mismatch")
    rec = protocol.read(folder / "evaluation.json")
    check(rec.get("identity") == identity, "Run identity mismatch")
    return True


def native_dir(student, subject, seed):
    return ROOT / "native" / DATASET / f"s{subject}_seed{seed}" / student


def train_native(student, start, cfg, orders, y, device):
    adapter, original, original_rng, train, val, start_trace = start
    net, rng = deepcopy(original), deepcopy(original_rng)
    opt = optimizer(net, cfg)
    updates = 0
    started = time.monotonic()
    for ep, order in enumerate(orders):
        net.train()
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)):
                logits = adapter.forward(net, train[idx])[1]
            loss = F.cross_entropy(logits, y[idx], label_smoothing=cfg["label_smoothing"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip_grad_norm"], error_if_nonfinite=True)
            opt.step()
            updates += 1
        old.cross.cosine(opt, ep + 1, 100)
    torch.cuda.synchronize(device)
    net.eval()
    parts = []
    with torch.no_grad():
        for chunk in val.split(cfg["batch_size"]):
            parts.append(adapter.forward(net, chunk)[1])
    trace = dict(
        initial_model_sha256=start_trace["initial_model_sha256"],
        train_sha=start_trace["train_sha"], val_sha=start_trace["val_sha"],
        updates=updates, head_init=None, head_lr=None,
        stream_end=stream_digest(rng), train_seconds=time.monotonic() - started,
    )
    return torch.cat(parts).cpu().numpy(), trace


def native_identity(student, subject, seed, inputs, start, order_sha, frozen):
    cfg = opt_config(entry(frozen, "neurogpt", student)["student"])
    return digest(dict(
        dataset=DATASET, student=student, subject=subject, seed=seed,
        train_uid_sha256=inputs["train_uid_sha256"], val_uid_sha256=inputs["val_uid_sha256"],
        initial_model_sha256=start[-1]["initial_model_sha256"],
        train_sha=start[-1]["train_sha"], val_sha=start[-1]["val_sha"],
        order_sha256=order_sha, optimizer=cfg,
    ))


def select_native(frozen, student, subject, seed, inputs, start, orders, order_sha, b_trace, device):
    folder = native_dir(student, subject, seed)
    identity = native_identity(student, subject, seed, inputs, start, order_sha, frozen)
    if (folder / "completion.json").is_file():
        check(valid_result(folder, identity), "Existing native artifact differs")
        with np.load(folder / "predictions.npz", allow_pickle=False) as z:
            scores = z["output"].copy()
        rec = protocol.read(folder / "evaluation.json")
        check(rec["trace"]["stream_end"] == b_trace["stream_end"], "Native/WCC RNG stream mismatch")
        return scores, rec
    candidate = old_native_candidate(subject, seed, student, inputs, start, order_sha, frozen)
    cfg = opt_config(entry(frozen, "neurogpt", student)["student"])
    if candidate is not None and candidate["trace"].get("stream_end") == b_trace["stream_end"]:
        scores, trace = candidate["scores"], candidate["trace"]
        source_kind = "reused_inner_validation"
        reuse = dict(
            source_path=candidate["source_path"], source_sha256=candidate["source_sha256"],
            evaluation_sha256=candidate["evaluation_sha256"],
            old_manifest_sha256=candidate["old_manifest_sha256"],
            allowed_code_delta=candidate["allowed_code_delta"],
        )
    else:
        labels = torch.as_tensor(inputs["split"]["y_cal"], dtype=torch.long, device=device)
        scores, trace = train_native(student, start, cfg, orders, labels, device)
        check(trace["stream_end"] == b_trace["stream_end"], "Native CE did not pair with WCC RNG stream")
        source_kind, reuse = "trained_here", None
    evaluation = dict(
        identity=identity, dataset=DATASET, subject=subject, seed=seed, student=student,
        arm="A_native", scope="inner_validation",
        train_uids=inputs["train_uids"], val_uids=inputs["val_uids"],
        train_uid_sha256=inputs["train_uid_sha256"], val_uid_sha256=inputs["val_uid_sha256"],
        source_manifest_sha256=inputs["source_manifest_sha256"],
        calibration_uid_sha256=inputs["calibration_uid_sha256"],
        class_counts=inputs["class_counts"], initial_model_sha256=start[-1]["initial_model_sha256"],
        input_sha256=dict(train=start[-1]["train_sha"], val=start[-1]["val_sha"]),
        order_sha256=order_sha, optimizer=cfg, trace=trace,
        source_kind=source_kind, reuse=reuse,
        metrics=metric(inputs["split"]["y_test"], scores),
    )
    save_result(folder, identity, evaluation, dict(
        y=inputs["split"]["y_test"], uids=np.asarray(inputs["val_uids"], dtype=str), output=scores,
    ))
    return scores, evaluation


def train_teacher(frozen, teacher, subject, seed, inputs, orders, order_sha, device):
    raw = entry(frozen, teacher, "ifnet")
    ref = teacher_ref(frozen, teacher, subject, seed)
    adapter, net, rng, init = replay.build(
        teacher, DATASET, inputs["split"], 2, seed, device, ref, frozen["protocol"]
    )
    train, val, prep = prepare_teacher_input(teacher, DATASET, inputs["split"], adapter)
    train, val = train.to(device), val.to(device)
    cfg, mod = opt_config(raw["teacher"]), raw["module"]
    probe_seed = seed + int(mod["probe_head_seed_offset"]) + int(frozen["protocol"]["model_seed_offsets"][teacher])
    probe = UnifiedPack4TeacherProbe(
        net, teacher, 2, train.shape[1], probe_seed, target_steps=int(mod["target_steps"])
    ).to(device)
    probe_init = fixed.state_hash(probe)
    probe_lr = float(mod["probe_lr"]) * max(1.0, float(mod["low_shot_lr_ref_trials"]) / len(inputs["split"]["y_cal"]))
    probe_opt = torch.optim.AdamW(probe.parameters(), lr=probe_lr, weight_decay=float(mod["probe_wd"]))
    probe_opt.param_groups[0]["base_lr"] = probe_lr
    opt = optimizer(net, cfg)
    labels = torch.as_tensor(inputs["split"]["y_cal"], dtype=torch.long, device=device)
    targets = torch.empty((100, len(labels), 2, int(mod["target_steps"])), device=device)
    updates, started = 0, time.monotonic()
    for ep, order in enumerate(orders):
        net.train()
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)):
                logits = adapter.forward(net, train[idx])[1]
            pooled, maps = probe.take(len(idx))
            targets[ep, idx] = maps.detach()
            F.cross_entropy(logits, labels[idx], label_smoothing=cfg["label_smoothing"]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip_grad_norm"], error_if_nonfinite=True)
            opt.step()
            probe_opt.zero_grad(set_to_none=True)
            F.cross_entropy(pooled, labels[idx]).backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), float(mod["probe_clip"]), error_if_nonfinite=True)
            probe_opt.step()
            updates += 1
        old.cross.cosine(opt, ep + 1, 100)
        old.cross.cosine(probe_opt, ep + 1, 100)
    torch.cuda.synchronize(device)
    trace = dict(
        initial_model_sha256=init["initial_model_sha256"],
        probe_initial_sha=probe_init, probe_lr=probe_lr, probe_seed=probe_seed,
        updates=updates, train_sha=fixed.array_sha(train.cpu().numpy()),
        val_sha=fixed.array_sha(val.cpu().numpy()), preprocessing=prep,
        target_sha256=fixed.array_sha(targets.detach().cpu().numpy()),
        order_sha256=order_sha, train_seconds=time.monotonic() - started,
        probe_fit_scope="inner_train_labels_only",
    )
    probe.close()
    return targets, trace


def window_derangements(uids, seed):
    possible = [p for p in itertools.permutations(range(4)) if all(p[i] != i for i in range(4))]
    value = np.empty((len(uids), 4), dtype=np.int64)
    for i, uid in enumerate(uids):
        h = hashlib.sha256((str(seed) + "\0" + uid + "\0C_shuffled").encode()).digest()
        value[i] = possible[int.from_bytes(h[:8], "big") % len(possible)]
    check(all(all(row[j] != j for j in range(4)) for row in value.tolist()), "C has a fixed window")
    return value


def global_kd(teacher_logits, student_maps, temperature, use_gate):
    k, t = teacher_logits.shape[1], float(temperature)
    p_t = F.softmax(teacher_logits / t, dim=1)
    p_one = F.softmax(teacher_logits, dim=1)
    entropy = -(p_one * p_one.clamp_min(1e-12).log()).sum(dim=1)
    gate = ((1.0 - entropy / math.log(k)).clamp(0.0, 1.0)
            if use_gate else torch.ones_like(entropy))
    mass = gate.sum(dim=-1)
    aggregate = (p_t * gate.unsqueeze(1)).sum(dim=-1) / mass.clamp_min(1e-8).unsqueeze(1)
    aggregate = torch.where((mass > 1e-8).unsqueeze(1), aggregate,
                            torch.full_like(aggregate, 1.0 / k))
    s4 = F.adaptive_avg_pool1d(student_maps, 4)
    log_s = F.log_softmax(s4 / t, dim=1)
    target = aggregate.unsqueeze(-1).expand_as(s4)
    bins = F.kl_div(log_s, target, reduction="none").sum(dim=1) * (t ** 2)
    weights = (mass / 4.0).unsqueeze(1).expand_as(bins)
    return (weights * bins).sum() / (weights.sum() + 1e-8)


def train_receiver(frozen, teacher, student, arm, subject, seed, inputs,
                   start, orders, targets, order_sha, device, permutation=None):
    cfg, mod = opt_config(entry(frozen, teacher, student)["student"]), entry(frozen, teacher, student)["module"]
    adapter, original, original_rng, train, val, init = start
    net, rng = deepcopy(original), deepcopy(original_rng)
    opt = optimizer(net, cfg)
    head_seed = seed + int(frozen["protocol"]["model_seed_offsets"][student]) + int(mod["head_seed_offset"])
    head = receiver(net, student, "cam", 2, head_seed,
                    input_samples=train.shape[-1], target_steps=int(mod["target_steps"])).to(device)
    head_init = fixed.state_hash(head)
    head_lr = cfg["lr"] * float(mod["head_lr_mult"]) * max(
        1.0, float(mod["low_shot_lr_ref_trials"]) / len(inputs["split"]["y_cal"])
    )
    opt.add_param_group(dict(params=head.parameters(), lr=head_lr, base_lr=head_lr))
    clip = [p for group in opt.param_groups for p in group["params"] if p.requires_grad]
    criterion = WindowClassCAMKDLoss(mod["temperature"], mod["target_steps"], mod["use_entropy_gate"])
    labels = torch.as_tensor(inputs["split"]["y_cal"], dtype=torch.long, device=device)
    updates, started = 0, time.monotonic()
    for ep, order in enumerate(orders):
        net.train()
        kd_weight = effective_kd_weight(ep + 1, mod["kd_weight"], mod["warmup_epochs"], mod["ramp_epochs"])
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)):
                native = adapter.forward(net, train[idx])[1]
            auxiliary, maps = take(head, len(idx))
            ce = F.cross_entropy(native, labels[idx], label_smoothing=cfg["label_smoothing"])
            kd = None
            if kd_weight:
                target_maps = targets[ep, idx]
                if arm == "B_global":
                    kd = global_kd(target_maps, maps, mod["temperature"], mod["use_entropy_gate"])
                else:
                    if arm == "C_shuffled":
                        p = torch.as_tensor(permutation[idx.detach().cpu().numpy()], dtype=torch.long, device=device)
                        gather = p[:, None, :].expand(-1, target_maps.shape[1], -1)
                        target_maps = torch.gather(target_maps, 2, gather)
                    kd, _ = criterion(target_maps, maps, compute_diagnostics=False)
            loss = ce if kd is None else ce + kd_weight * kd
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clip, cfg["clip_grad_norm"], error_if_nonfinite=True)
            opt.step()
            updates += 1
        old.cross.cosine(opt, ep + 1, 100)
    torch.cuda.synchronize(device)
    trace = dict(
        initial_model_sha256=init["initial_model_sha256"], train_sha=init["train_sha"],
        val_sha=init["val_sha"], head_init=head_init, head_lr=head_lr,
        updates=updates, first_step=1, stream_end=stream_digest(rng),
        train_seconds=time.monotonic() - started,
        active_parameters=sum(p.numel() for p in clip), optimizer=cfg,
        kd_weight=mod["kd_weight"], warmup_epochs=mod["warmup_epochs"],
        ramp_epochs=mod["ramp_epochs"], temperature=mod["temperature"],
        use_entropy_gate=mod["use_entropy_gate"], alpha=mod["alpha"], arm=arm,
        permutation_sha256=fixed.array_sha(permutation) if arm == "C_shuffled" else None,
    )
    net.eval()
    head.eval()
    folded = fold_head(net, head, student, "cam", float(mod["alpha"]))
    parts = {k: [] for k in ("main", "aux", "fused")}
    max_err = 0.0
    with torch.no_grad():
        for chunk in val.split(cfg["batch_size"]):
            main = adapter.forward(net, chunk)[1]
            aux, _ = take(head, len(chunk))
            fused = ensemble_scores(main, aux, student, float(mod["alpha"]))
            folded_scores = adapter.forward(folded, chunk)[1]
            err = float((fused - folded_scores).abs().max().item())
            max_err = max(max_err, err)
            check(err < 1e-4 and torch.equal(fused.argmax(1), folded_scores.argmax(1)),
                  "Main/fusion fold check failed: " + student + "/" + arm)
            parts["main"].append(main)
            parts["aux"].append(aux)
            parts["fused"].append(fused)
    head.close()
    trace["max_abs_fold_error"] = max_err
    return {k: torch.cat(v).cpu().numpy() for k, v in parts.items()}, trace


def old_dual_candidate(teacher, student, subject, seed, inputs, start, order_sha, teacher_trace, paired_trace):
    if teacher != "neurogpt":
        return None
    folder = old_run(subject, seed)
    completed = completed_old_record(folder)
    if completed is None:
        return None
    rec, audit, pred_sha = completed
    if (rec["job"] != [DATASET, subject, seed]
            or rec.get("source") != inputs["source_manifest_sha256"]
            or rec.get("train") != inputs["train_uids"]
            or rec.get("val") != inputs["val_uids"]
            or rec.get("orders_sha") != order_sha):
        return None
    ot = rec.get("teacher", {})
    for key in ("target_sha256", "probe_initial_sha", "initial_model_sha256", "train_sha", "val_sha"):
        if ot.get(key) != teacher_trace.get(key):
            return None
    if abs(float(ot.get("probe_lr", -1)) - float(teacher_trace["probe_lr"])) > 1e-15:
        return None
    osr = rec.get("students", {}).get(student, {}).get("trace", {})
    if (osr.get("initial_model_sha256") != start[-1]["initial_model_sha256"]
            or osr.get("train_sha") != start[-1]["train_sha"]
            or osr.get("val_sha") != start[-1]["val_sha"]):
        return None
    arm = rec.get("students", {}).get(student, {}).get("arms", {}).get("dual", {})
    for key in ("head_init", "head_lr", "stream_end", "updates"):
        if arm.get(key) != paired_trace.get(key):
            return None
    if float(arm.get("max_abs_fold_error", 1.0)) >= 1e-4:
        return None
    with np.load(folder / "predictions.npz", allow_pickle=False) as z:
        y, uids = z["y"], z["uids"].astype(str)
        scores = dict(main=z[student + "_dual_main"].copy(),
                      aux=z[student + "_dual_aux"].copy(),
                      fused=z[student + "_dual"].copy())
    if not np.array_equal(y, inputs["split"]["y_test"]) or uids.tolist() != inputs["val_uids"]:
        return None
    return dict(
        scores=scores, old_trace=arm, source_path=str(folder / "predictions.npz"),
        source_sha256=pred_sha, evaluation_sha256=fixed.sha(folder / "evaluation.json"),
        old_manifest_sha256=audit["manifest_sha256"], allowed_code_delta=audit["allowed_code_delta"],
    )


def native_dir(student, subject, seed):
    return ROOT / "native" / DATASET / f"s{subject}_seed{seed}" / student


def native_identity(frozen, student, subject, seed, inputs, start, order_sha):
    return digest(dict(
        dataset=DATASET, student=student, subject=subject, seed=seed,
        train_uid_sha256=inputs["train_uid_sha256"], val_uid_sha256=inputs["val_uid_sha256"],
        initial_model_sha256=start[-1]["initial_model_sha256"],
        train_sha=start[-1]["train_sha"], val_sha=start[-1]["val_sha"],
        order_sha256=order_sha, optimizer=opt_config(entry(frozen, "neurogpt", student)["student"]),
    ))


def select_native(frozen, student, subject, seed, inputs, start, orders, order_sha, paired_trace, device):
    folder = native_dir(student, subject, seed)
    identity = native_identity(frozen, student, subject, seed, inputs, start, order_sha)
    if (folder / "completion.json").exists():
        check(valid_result(folder, identity), "Native run identity changed")
        with np.load(folder / "predictions.npz", allow_pickle=False) as z:
            scores = z["output"].copy()
        rec = protocol.read(folder / "evaluation.json")
        check(rec["trace"]["stream_end"] == paired_trace["stream_end"], "Native paired RNG differs")
        return scores, rec
    candidate = old_native_candidate(subject, seed, student, inputs, start, order_sha, frozen)
    cfg = opt_config(entry(frozen, "neurogpt", student)["student"])
    if candidate is not None and candidate["trace"].get("stream_end") == paired_trace["stream_end"]:
        scores, trace, source_kind = candidate["scores"], candidate["trace"], "reused_inner_validation"
        reuse = {k: candidate[k] for k in (
            "source_path", "source_sha256", "evaluation_sha256", "old_manifest_sha256",
            "allowed_code_delta",
        )}
    else:
        labels = torch.as_tensor(inputs["split"]["y_cal"], dtype=torch.long, device=device)
        scores, trace = train_native(student, start, cfg, orders, labels, device)
        check(trace["stream_end"] == paired_trace["stream_end"], "Native training did not pair with WCC")
        source_kind, reuse = "trained_here", None
    evaluation = dict(
        identity=identity, dataset=DATASET, subject=subject, seed=seed,
        student=student, arm="A_native", scope="inner_validation",
        train_uids=inputs["train_uids"], val_uids=inputs["val_uids"],
        train_uid_sha256=inputs["train_uid_sha256"], val_uid_sha256=inputs["val_uid_sha256"],
        source_manifest_sha256=inputs["source_manifest_sha256"],
        calibration_uid_sha256=inputs["calibration_uid_sha256"], class_counts=inputs["class_counts"],
        input_sha256=dict(train=start[-1]["train_sha"], val=start[-1]["val_sha"]),
        initial_model_sha256=start[-1]["initial_model_sha256"], order_sha256=order_sha,
        optimizer=cfg, trace=trace, source_kind=source_kind, reuse=reuse,
        metrics=metric(inputs["split"]["y_test"], scores),
    )
    save_result(folder, identity, evaluation, dict(
        y=inputs["split"]["y_test"], uids=np.asarray(inputs["val_uids"], dtype=str), output=scores,
    ))
    return scores, evaluation


def group_dir(teacher, subject, seed):
    return ROOT / "runs" / DATASET / f"s{subject}_seed{seed}" / teacher


def teacher_cache_dir(teacher, subject, seed):
    return ROOT / "teacher_targets" / DATASET / f"s{subject}_seed{seed}" / teacher


def get_teacher_targets(frozen, teacher, subject, seed, inputs, orders, order_sha, device):
    folder = teacher_cache_dir(teacher, subject, seed)
    folder.mkdir(parents=True, exist_ok=True)
    identity = digest(dict(
        manifest=fixed.sha(MANIFEST_PATH), dataset=DATASET, teacher=teacher,
        subject=subject, seed=seed, train_uid_sha256=inputs["train_uid_sha256"],
        val_uid_sha256=inputs["val_uid_sha256"], order_sha256=order_sha,
        source_manifest_sha256=inputs["source_manifest_sha256"],
    ))
    if (folder / "completion.json").exists():
        check(protocol.read(folder / "completion.json") == {
            n: fixed.sha(folder / n) for n in ("evaluation.json", "targets.npz")
        }, "Teacher target cache hash mismatch")
        ev = protocol.read(folder / "evaluation.json")
        check(ev.get("identity") == identity, "Teacher target cache identity changed")
        with np.load(folder / "targets.npz", allow_pickle=False) as z:
            target_array = z["targets"]
        check(target_array.shape == (100, 29, 2, 4), "Teacher cache has unexpected shape")
        check(fixed.array_sha(target_array) == ev["trace"]["target_sha256"], "Teacher cache target SHA mismatch")
        return torch.as_tensor(target_array, dtype=torch.float32, device=device), ev["trace"]
    targets, trace = train_teacher(frozen, teacher, subject, seed, inputs, orders, order_sha, device)
    target_array = targets.detach().cpu().numpy()
    check(fixed.array_sha(target_array) == trace["target_sha256"], "Teacher target cache materialization changed")
    save_npz(folder / "targets.npz", targets=target_array)
    evaluation = dict(
        identity=identity, dataset=DATASET, teacher=teacher, subject=subject, seed=seed,
        scope="inner_train_targets_only", train_uid_sha256=inputs["train_uid_sha256"],
        val_uid_sha256=inputs["val_uid_sha256"],
        source_manifest_sha256=inputs["source_manifest_sha256"], order_sha256=order_sha,
        trace=trace, artifact_path=str(folder / "targets.npz"),
        artifact_sha256=fixed.sha(folder / "targets.npz"),
    )
    write_json(folder / "evaluation.json", evaluation)
    write_json(folder / "completion.json", {
        n: fixed.sha(folder / n) for n in ("evaluation.json", "targets.npz")
    })
    return targets, trace


def run_group(frozen, teacher, subject, seed, gpu, pilot=False):
    device = _setup_device(gpu)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    inputs = inner_split(frozen, subject, seed)
    orders, order_sha = make_orders(inputs, seed, frozen, device)
    folder = group_dir(teacher, subject, seed)
    folder.mkdir(parents=True, exist_ok=True)
    identity = digest(dict(
        manifest=fixed.sha(MANIFEST_PATH), dataset=DATASET, teacher=teacher,
        subject=subject, seed=seed, train_uid_sha256=inputs["train_uid_sha256"],
        val_uid_sha256=inputs["val_uid_sha256"], order_sha256=order_sha,
    ))
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if valid_result(folder, identity):
            return
        targets, teacher_trace = get_teacher_targets(
            frozen, teacher, subject, seed, inputs, orders, order_sha, device
        )
        arrays = dict(y=inputs["split"]["y_test"], uids=np.asarray(inputs["val_uids"], dtype=str))
        student_records = {}
        for student in STUDENTS:
            start = build_student(frozen, student, subject, seed, inputs["split"], device)
            permutation = window_derangements(inputs["train_uids"], seed)
            traces, predictions = {}, {}
            # B and C share the same teacher trajectory, receiver start, order and dropout stream.
            for arm in ("B_global", "C_shuffled"):
                scores, tr = train_receiver(
                    frozen, teacher, student, arm, subject, seed, inputs,
                    start, orders, targets, order_sha, device,
                    permutation=permutation if arm == "C_shuffled" else None,
                )
                predictions[arm], traces[arm] = scores, tr
            native_scores, native_eval = select_native(
                frozen, student, subject, seed, inputs, start, orders, order_sha,
                traces["B_global"], device,
            )
            predictions["A_native"] = {"native": native_scores}
            old_dual = old_dual_candidate(
                teacher, student, subject, seed, inputs, start, order_sha,
                teacher_trace, traces["B_global"],
            )
            if old_dual is None:
                scores, tr = train_receiver(
                    frozen, teacher, student, "D_temporal", subject, seed, inputs,
                    start, orders, targets, order_sha, device,
                )
                predictions["D_temporal"], traces["D_temporal"] = scores, tr
            else:
                predictions["D_temporal"] = old_dual["scores"]
                traces["D_temporal"] = dict(
                    reused=True, source_path=old_dual["source_path"],
                    source_sha256=old_dual["source_sha256"],
                    evaluation_sha256=old_dual["evaluation_sha256"],
                    old_manifest_sha256=old_dual["old_manifest_sha256"],
                    allowed_code_delta=old_dual["allowed_code_delta"],
                    target_sha256=teacher_trace["target_sha256"], old_trace=old_dual["old_trace"],
                )
            for arm, head_scores in predictions.items():
                for head, score in head_scores.items():
                    arrays[student + "_" + arm + "_" + head] = score
            student_records[student] = dict(
                start_trace=start[-1], native=dict(
                    artifact_path=native_eval["artifact_path"],
                    artifact_sha256=native_eval["artifact_sha256"],
                    source_kind=native_eval["source_kind"], reuse=native_eval.get("reuse"),
                    trace=native_eval["trace"],
                    metrics=metric(inputs["split"]["y_test"], native_scores),
                ),
                arms=traces,
                metrics={
                    arm: {head: metric(inputs["split"]["y_test"], values)
                          for head, values in head_scores.items()}
                    for arm, head_scores in predictions.items()
                },
            )
        check(np.isfinite(targets.detach().cpu().numpy()).all(), "Nonfinite teacher targets")
        evaluation = dict(
            identity=identity, dataset=DATASET, teacher=teacher, subject=subject, seed=seed,
            scope="inner_validation", train_uids=inputs["train_uids"], val_uids=inputs["val_uids"],
            train_uid_sha256=inputs["train_uid_sha256"], val_uid_sha256=inputs["val_uid_sha256"],
            source_manifest_sha256=inputs["source_manifest_sha256"],
            calibration_uid_sha256=inputs["calibration_uid_sha256"],
            class_counts=inputs["class_counts"], order_sha256=order_sha,
            teacher_trace=teacher_trace, teacher_targets_sha256=teacher_trace["target_sha256"],
            students=student_records, shared_native="student x subject x seed",
            shared_self="student x subject x seed",
        )
        save_result(folder, identity, evaluation, arrays)
        if pilot:
            write_json(PILOT_PATH, dict(
                identity=identity, teacher=teacher, subject=subject, seed=seed,
                teacher_target_sha256=teacher_trace["target_sha256"],
                completed_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            ))
    del targets
    torch.cuda.empty_cache()


def train_native(student, start, cfg, orders, labels, device):
    adapter, original, original_rng, train, val, init = start
    net, rng = deepcopy(original), deepcopy(original_rng)
    opt = optimizer(net, cfg)
    updates, started = 0, time.monotonic()
    for ep, order in enumerate(orders):
        net.train()
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)):
                logits = adapter.forward(net, train[idx])[1]
            F.cross_entropy(logits, labels[idx], label_smoothing=cfg["label_smoothing"]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip_grad_norm"], error_if_nonfinite=True)
            opt.step()
            updates += 1
        old.cross.cosine(opt, ep + 1, 100)
    torch.cuda.synchronize(device)
    net.eval()
    vals = []
    with torch.no_grad():
        for chunk in val.split(cfg["batch_size"]):
            vals.append(adapter.forward(net, chunk)[1])
    return torch.cat(vals).cpu().numpy(), dict(
        initial_model_sha256=init["initial_model_sha256"], train_sha=init["train_sha"],
        val_sha=init["val_sha"], updates=updates, head_init=None, head_lr=None,
        stream_end=stream_digest(rng), train_seconds=time.monotonic() - started,
    )


def train_self_donor(frozen, student, subject, seed, inputs, orders, order_sha, device):
    cfg, mod = opt_config(entry(frozen, "neurogpt", student)["student"]), entry(frozen, "neurogpt", student)["module"]
    donor_seed = seed + SELF_DONOR_OFFSET + int(frozen["protocol"]["model_seed_offsets"][student])
    adapter, donor, rng, init = fixed.build_model(
        student, DATASET, inputs["split"]["x_cal_raw"].shape[1], 2,
        donor_seed, device, frozen["protocol"],
    )
    train, _val, _prep = fixed.prepare_input(student, DATASET, inputs["split"], adapter)
    train = train.to(device)
    probe_seed = donor_seed + int(mod["probe_head_seed_offset"])
    head = receiver(donor, student, "cam", 2, probe_seed,
                    input_samples=train.shape[-1], target_steps=int(mod["target_steps"])).to(device)
    probe_init = fixed.state_hash(head)
    opt = optimizer(donor, cfg)
    probe_lr = float(mod["probe_lr"]) * max(1.0, float(mod["low_shot_lr_ref_trials"]) / len(inputs["split"]["y_cal"]))
    probe_opt = torch.optim.AdamW(head.parameters(), lr=probe_lr, weight_decay=float(mod["probe_wd"]))
    probe_opt.param_groups[0]["base_lr"] = probe_lr
    labels = torch.as_tensor(inputs["split"]["y_cal"], dtype=torch.long, device=device)
    targets = torch.empty((100, len(labels), 2, int(mod["target_steps"])), device=device)
    updates, started = 0, time.monotonic()
    for ep, order in enumerate(orders):
        donor.train()
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use():
                logits = adapter.forward(donor, train[idx])[1]
            feature = getattr(head, "_feature", None)
            check(feature is not None, "Self probe did not capture donor features")
            head._feature = feature.detach()
            pooled, maps = take(head, len(idx))
            targets[ep, idx] = maps.detach()
            F.cross_entropy(logits, labels[idx], label_smoothing=cfg["label_smoothing"]).backward()
            torch.nn.utils.clip_grad_norm_(donor.parameters(), cfg["clip_grad_norm"], error_if_nonfinite=True)
            opt.step()
            donor.zero_grad(set_to_none=True)
            probe_opt.zero_grad(set_to_none=True)
            F.cross_entropy(pooled, labels[idx]).backward()
            check(all(p.grad is None for p in donor.parameters()), "Self probe gradient reached donor backbone")
            torch.nn.utils.clip_grad_norm_(head.parameters(), float(mod["probe_clip"]), error_if_nonfinite=True)
            probe_opt.step()
            updates += 1
        old.cross.cosine(opt, ep + 1, 100)
        old.cross.cosine(probe_opt, ep + 1, 100)
    torch.cuda.synchronize(device)
    trace = dict(
        donor_initial_model_sha256=init["initial_model_sha256"], donor_seed=donor_seed,
        probe_initial_sha=probe_init, probe_seed=probe_seed, probe_lr=probe_lr,
        updates=updates, train_sha=fixed.array_sha(train.cpu().numpy()),
        target_sha256=fixed.array_sha(targets.detach().cpu().numpy()),
        order_sha256=order_sha, train_seconds=time.monotonic() - started,
        probe_fit_scope="inner_train_labels_only", detach_verified=True,
        validation_labels_used_for_probe_fit=False,
    )
    head.close()
    return targets, trace


def self_dir(student, subject, seed):
    return ROOT / "self" / DATASET / f"s{subject}_seed{seed}" / student


def run_self(frozen, student, subject, seed, gpu):
    check(PILOT_PATH.is_file(), "Wait for the named-tmux pilot before E arm")
    device = _setup_device(gpu)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    inputs = inner_split(frozen, subject, seed)
    orders, order_sha = make_orders(inputs, seed, frozen, device)
    folder = self_dir(student, subject, seed)
    folder.mkdir(parents=True, exist_ok=True)
    identity = digest(dict(
        manifest=fixed.sha(MANIFEST_PATH), student=student, dataset=DATASET,
        subject=subject, seed=seed, train_uid_sha256=inputs["train_uid_sha256"],
        val_uid_sha256=inputs["val_uid_sha256"], order_sha256=order_sha, arm="E_self",
    ))
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if valid_result(folder, identity):
            return
        start = build_student(frozen, student, subject, seed, inputs["split"], device)
        donor_targets, donor_trace = train_self_donor(
            frozen, student, subject, seed, inputs, orders, order_sha, device
        )
        scores, trace = train_receiver(
            frozen, "neurogpt", student, "E_self", subject, seed, inputs,
            start, orders, donor_targets, order_sha, device,
        )
        nf = native_dir(student, subject, seed)
        nid = native_identity(frozen, student, subject, seed, inputs, start, order_sha)
        check(valid_result(nf, nid), "E task requires completed shared A artifact")
        n_eval = protocol.read(nf / "evaluation.json")
        check(n_eval["trace"]["stream_end"] == trace["stream_end"],
              "E receiver dropout stream differs from shared native arm")
        arrays = dict(y=inputs["split"]["y_test"], uids=np.asarray(inputs["val_uids"], dtype=str))
        arrays.update({"E_self_" + h: s for h, s in scores.items()})
        evaluation = dict(
            identity=identity, dataset=DATASET, subject=subject, seed=seed,
            student=student, arm="E_self", scope="inner_validation",
            train_uids=inputs["train_uids"], val_uids=inputs["val_uids"],
            train_uid_sha256=inputs["train_uid_sha256"], val_uid_sha256=inputs["val_uid_sha256"],
            source_manifest_sha256=inputs["source_manifest_sha256"],
            calibration_uid_sha256=inputs["calibration_uid_sha256"],
            class_counts=inputs["class_counts"], order_sha256=order_sha,
            receiver_start_trace=start[-1], donor_trace=donor_trace, receiver_trace=trace,
            shared_key="student x subject x seed",
            metrics={h: metric(inputs["split"]["y_test"], s) for h, s in scores.items()},
        )
        save_result(folder, identity, evaluation, arrays)
    del donor_targets
    torch.cuda.empty_cache()


def verify(subject, seed):
    frozen = get_frozen()
    inputs = inner_split(frozen, subject, seed)
    device = torch.device("cpu")
    orders, order_sha = make_orders(inputs, seed, frozen, device)
    result = {}
    for student in STUDENTS:
        start = build_student(frozen, student, subject, seed, inputs["split"], device)
        candidate = old_native_candidate(subject, seed, student, inputs, start, order_sha, frozen)
        result[student] = dict(
            old_native_reusable=candidate is not None,
            initial_model_sha256=start[-1]["initial_model_sha256"],
            train_sha=start[-1]["train_sha"], val_sha=start[-1]["val_sha"],
        )
    return dict(
        dataset=DATASET, subject=subject, seed=seed, scope="inner_validation",
        train_n=29, val_n=14, class_counts=inputs["class_counts"],
        train_uid_sha256=inputs["train_uid_sha256"],
        val_uid_sha256=inputs["val_uid_sha256"],
        source_manifest_sha256=inputs["source_manifest_sha256"],
        order_sha256=order_sha, students=result,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("verify", "group", "self"), required=True)
    parser.add_argument("--teacher", choices=TEACHERS)
    parser.add_argument("--student", choices=STUDENTS)
    parser.add_argument("--subject", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.mode == "verify":
        print(json.dumps(verify(args.subject, args.seed), ensure_ascii=False, sort_keys=True), flush=True)
        return
    frozen = get_frozen()
    manifest(frozen)
    if args.mode == "group":
        check(args.teacher is not None, "group requires --teacher")
        run_group(frozen, args.teacher, args.subject, args.seed, args.gpu, args.pilot)
    else:
        check(args.student is not None, "self requires --student")
        run_self(frozen, args.student, args.subject, args.seed, args.gpu)
    print("completed", args.mode, args.teacher or args.student, args.subject, args.seed, flush=True)


if __name__ == "__main__":
    main()
