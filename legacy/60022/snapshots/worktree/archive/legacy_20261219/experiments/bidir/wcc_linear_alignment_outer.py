"""Outer-test evaluation for the frozen WCC Linear alignment controls."""
import os
for _key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
             "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[_key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import fcntl
import math
from copy import deepcopy
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.bidir import wcc_linear_alignment_inner as inner
from experiments.bidir import wcc_head_controls as controls
from experiments.storage import RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output

NAME = "wcc_linear_alignment_outer_v1"
ROOT = require_external_output(RESULTS_ROOT / "bidir" / NAME)
REPORT = require_report_output(REPORTS_ROOT / NAME / "report.md").parent
PROJECT = inner.f.ROOT
SEEDS = tuple(controls.SEEDS)
DATASETS = ("BNCI2014001", "BNCI2014008", "Nakanishi2015")
COUNTS = {"BNCI2014001": 9, "BNCI2014008": 8, "Nakanishi2015": 10}
ARMS = ("A", "B", "C")
ALPHA_REGISTRY = {
    "BNCI2014001": {
        "A": [0.8, 0.8, 0.8, 0.8, 0.9, 0.7, 0.9, 0.8, 0.9],
        "B": [0.8, 0.7, 0.8, 0.8, 0.7, 0.7, 0.6, 0.8, 0.8],
        "C": [0.8] * 9,
    },
    "BNCI2014008": {
        "A": [0.0] * 8,
        "B": [0.2] * 8,
        "C": [0.0] * 8,
    },
    "Nakanishi2015": {
        "A": [0.6, 0.7, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.7, 0.6],
        "B": [0.5] * 10,
        "C": [0.7] * 10,
    },
}
ALPHA_EVIDENCE = {
    "report": "实验报告/WCC_Linear后对齐调参_20261217/三组同等融合选择复核.md",
    "report_sha256": "739961e93192208a27bc261c276ebcc6db7946ea2830ac468cfa2a6ab8f876ad",
    "subject_seed_csv": "实验报告/WCC_Linear后对齐调参_20261217/同等融合_逐人逐种子.csv",
    "subject_seed_csv_sha256": "6b161d960751e99b32b955eb9d2c0de736664b7ae9e6a91afd1445be652cf84a",
    "selection": "原校准集内按人留一选辅助头 alpha；外测全程冻结",
}
METHODS = {
    "teacher": "NeuroGPT teacher CE",
    "only_student_ce": "IFNet native single-head Only Student CE",
    "A": "dual-head CE without teacher",
    "B": "pre-window KxT distillation",
    "C": "post-segment distillation",
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def jobs():
    return [(ds, subject, seed) for ds in DATASETS
            for subject in range(1, COUNTS[ds] + 1) for seed in SEEDS]


def folder(job):
    ds, subject, seed = job
    return ROOT / "runs" / ds / ("s%d_seed%d" % (subject, seed))


def context():
    mi_frozen, erp_frozen, original, inner_doc = inner.context()
    inner_identity = inner.f.digest(inner_doc)
    for job in inner.jobs():
        check(inner.valid(job, inner_identity), "Original matching inner-validation record missing: %r" % (job,))
    source = {
        "mi_frozen_sha256": inner.f.sha(controls.mi.ROOT / "frozen.json"),
        "erp_frozen_sha256": inner.f.sha(controls.erp.ROOT / "frozen.json"),
        "original_linear_manifest_sha256": inner.f.sha(inner.l.ROOT / "manifest.json"),
        "original_linear_inner_identity": inner_identity,
    }
    files = {}
    for relative in (
        "experiments/bidir/wcc_linear_alignment_outer.py",
        "experiments/bidir/queue_wcc_linear_alignment_outer.py",
        "experiments/bidir/report_wcc_linear_alignment_outer.py",
    ):
        path = PROJECT / relative
        check(path.is_file(), "Missing source file required by outer manifest: " + relative)
        files[relative] = inner.f.sha(path)
    doc = dict(
        name=NAME,
        scope="outer_test_frozen_evaluation",
        datasets=list(DATASETS),
        subjects=COUNTS,
        seeds=list(SEEDS),
        jobs=[list(job) for job in jobs()],
        epochs=100,
        training="full calibration split, frozen original WCC inner recipes, independent per-arm replay",
        test_protocol={
            "BNCI2014001": "selected session 0train; original fixed 30% calibration / 70% same-session held-out split by seed; expected 43 calibration and 101 outer-test trials",
            "BNCI2014008": "original fixed 5% calibration; test is remaining selected-session trials",
            "Nakanishi2015": "original fixed 80% calibration; test is remaining source trials",
        },
        methods=METHODS,
        alpha_registry=ALPHA_REGISTRY,
        alpha_evidence=ALPHA_EVIDENCE,
        primary_inference="(1-alpha_LOO)*main_logits + alpha_LOO*aux_logits for A/B/C; Only Student CE uses native main logits",
        secondary_inference="same saved outer predictions with uniform alpha=0.5 for A/B/C",
        no_outer_test_selection=True,
        source=source,
        original_inner_identity=inner_identity,
        inner_protocol=inner_doc,
        code=files,
        torch=str(torch.__version__),
        numpy=str(np.__version__),
    )
    return mi_frozen, erp_frozen, original, inner_doc, doc


def initialize():
    *_, doc = context()
    ROOT.mkdir(parents=True, exist_ok=True)
    for relative in ("logs", "runs"):
        (ROOT / relative).mkdir(parents=True, exist_ok=True)
    path = ROOT / "manifest.json"
    if path.exists():
        check(inner.read(path) == doc, "Outer manifest changed; preserve results and inspect")
    else:
        inner.f.write_json(path, doc)
    inner.f.write_json(ROOT / "alpha_registry.json", {
        "registry": ALPHA_REGISTRY,
        "uniform_secondary_alpha": 0.5,
        "evidence": ALPHA_EVIDENCE,
    })
    print("prepared", ROOT, inner.f.digest(doc), len(jobs()), flush=True)


def outer_split(job, mi_frozen, erp_frozen):
    ds, subject, seed = job
    if ds in controls.mi.DATASETS:
        source, split, calibration_uids, test_uids = inner.f.data_for(
            ds, subject - 1, seed, mi_frozen["protocol"])
        frozen = mi_frozen["splits"][f"{ds}:{subject - 1}:{seed}"]
        check(calibration_uids == frozen["calibration_uids"], "MI calibration UID order mismatch")
        check(inner.f.uid_hash(calibration_uids) == frozen["train_uid_sha256"],
              "MI calibration UID hash mismatch")
        check(inner.f.uid_hash(test_uids) == frozen["test_uid_sha256"],
              "MI outer-test UID hash mismatch")
        check(source.source_manifest_sha256 == frozen["source_manifest_sha256"],
              "MI source manifest mismatch")
        out = dict(
            x_cal_raw=split["x_cal_raw"], y_cal=split["y_cal"],
            x_test_raw=split["x_test_raw"], y_test=split["y_test"],
            train=list(calibration_uids), val=list(test_uids),
            source=source.source_manifest_sha256,
        )
        check(len(out["y_cal"]) == 43 and len(out["y_test"]) == 101,
              "MI split count differs from frozen 43/101 protocol")
    else:
        entry = erp_frozen["parameters"]["datasets"][ds]
        source = controls.erp.load_source(ds, selected_session=entry["selected_session"])
        record = next(
            item for item in controls.erp.split_dataset_fewshot(source, entry["fraction"])
            if int(item["subject_id"]) == subject
        )
        train_mask = record["train_mask"]
        test_mask = record["test_mask"]
        all_uids = np.asarray(source.metadata.trial_uid).astype(str)
        calibration_uids = all_uids[train_mask].tolist()
        test_uids = all_uids[test_mask].tolist()
        frozen = erp_frozen["splits"][f"{ds}:{subject}"]
        check(source.manifest_sha256 == erp_frozen["sources"][ds]["manifest_sha256"],
              "ERP/SSVEP source manifest mismatch")
        check(controls.erp.digest(calibration_uids) == frozen["cal_uid_sha256"],
              "ERP/SSVEP calibration UID hash mismatch")
        check(controls.erp.digest(test_uids) == frozen["test_uid_sha256"],
              "ERP/SSVEP outer-test UID hash mismatch")
        out = dict(
            x_cal_raw=source.eeg_data[train_mask], y_cal=source.labels[train_mask],
            x_test_raw=source.eeg_data[test_mask], y_test=source.labels[test_mask],
            train=calibration_uids, val=test_uids, source=source.manifest_sha256,
        )
    check(len(out["train"]) == len(set(out["train"])) == len(out["y_cal"]),
          "Calibration UIDs/labels invalid")
    check(len(out["val"]) == len(set(out["val"])) == len(out["y_test"]),
          "Outer-test UIDs/labels invalid")
    check(not (set(out["train"]) & set(out["val"])), "Calibration and outer test overlap")
    return out


def alpha_for(dataset, subject, arm):
    return float(ALPHA_REGISTRY[dataset][arm][subject - 1])


def single_head_ce(entry, start, device, orders, y, weight):
    cfg = entry["student"]
    original, forward, original_rng, train, test, initial_trace = start
    net, rng = deepcopy(original), deepcopy(original_rng)
    opt = controls.optimizer(net, cfg)
    clip = list(net.parameters())
    trace = dict(initial_model_sha=inner.f.state_hash(net), updates=0)
    started = time.monotonic()
    for epoch, order in enumerate(orders):
        net.train()
        for indices in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(indices)):
                logits = forward(net, train[indices])
            loss = F.cross_entropy(
                logits, y[indices], weight=weight, label_smoothing=cfg["label_smoothing"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                clip, cfg["clip_grad_norm"], error_if_nonfinite=True)
            opt.step()
            trace["updates"] += 1
        controls.cross.cosine(opt, epoch + 1, 100)
    torch.cuda.synchronize(device)
    trace["train_seconds"] = time.monotonic() - started
    trace["initial_build"] = initial_trace
    net.eval()
    scores = []
    with torch.no_grad():
        for chunk in test.split(cfg["batch_size"]):
            scores.append(forward(net, chunk).cpu())
    return torch.cat(scores), trace


def run(job, ctx, device):
    mi_frozen, erp_frozen, original, inner_doc, doc = ctx
    ds, subject, seed = job
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    split = outer_split(job, mi_frozen, erp_frozen)
    y = torch.tensor(split["y_cal"], dtype=torch.long, device=device)
    classes = len(np.unique(split["y_cal"]))
    class_weight_np = controls.erp.class_weights(
        split["y_cal"], classes, ds == "BNCI2014008")
    weight = None if class_weight_np is None else torch.tensor(
        class_weight_np, device=device, dtype=torch.float)
    protocol = mi_frozen["protocol"] if ds in controls.mi.DATASETS else erp_frozen["parameters"]
    generator = torch.Generator().manual_seed(seed + protocol["shuffle_seed_offset"])
    orders = [torch.randperm(len(y), generator=generator).to(device) for _ in range(100)]
    entry = original["parameters"]["tasks"][ds]["ifnet"]["dual"]

    teacher_targets, teacher_logits, teacher_aggregate, teacher_trace = inner.l.teacher(
        job, mi_frozen, erp_frozen, split, device, entry, orders, y,
        classes, weight)
    start = controls.build(job, mi_frozen, erp_frozen, split, "ifnet", classes, device)
    seed_head = seed + protocol["model_seed_offsets"]["ifnet"] + entry["module"]["head_seed_offset"]

    ce_logits, ce_trace = single_head_ce(entry, start, device, orders, y, weight)
    score_a, trace_a = inner.student(
        "ce", entry, start, device, seed_head, orders, y, weight, teacher_targets, teacher_aggregate)
    score_b, trace_b = inner.l.student(
        "learned", entry, start, device, seed_head, orders, y, weight, teacher_targets, teacher_aggregate)
    score_c, trace_c = inner.student(
        "post", entry, start, device, seed_head, orders, y, weight, teacher_targets, teacher_aggregate)
    check(len({trace_a["initial_aggregate_sha"], trace_b["initial_aggregate_sha"],
               trace_c["initial_aggregate_sha"]}) == 1, "Auxiliary aggregate initializations diverged")

    arrays = {
        "y": np.asarray(split["y_test"], dtype=np.int64),
        "uids": np.asarray(split["val"], dtype=str),
        "teacher_main": teacher_logits.detach().cpu().numpy(),
        "only_student_ce_main": ce_logits.numpy(),
    }
    traces = {"only_student_ce": ce_trace}
    for name, scores, trace in (("A", score_a, trace_a), ("B", score_b, trace_b), ("C", score_c, trace_c)):
        for head in ("main", "aux", "fusion"):
            arrays[name + "_" + head] = scores[head].detach().cpu().numpy()
        traces[name] = trace
    check(all(np.isfinite(value).all() for key, value in arrays.items() if key != "uids"),
          "Nonfinite outer-test predictions")
    expected = inner.f.digest(doc)
    result = dict(
        job=list(job), identity=expected, dataset=ds, subject=subject, seed=seed,
        source=split["source"], train=split["train"], test=split["val"],
        train_uid_sha=inner.f.digest(split["train"]), test_uid_sha=inner.f.digest(split["val"]),
        n_calibration=len(split["train"]), n_test=len(split["val"]),
        classes=classes, class_weights=None if class_weight_np is None else class_weight_np.tolist(),
        order_sha=inner.f.array_sha(torch.stack(orders).cpu().numpy()),
        teacher=teacher_trace, student_initial=start[-1], arms=traces,
        alpha_loo={name: alpha_for(ds, subject, name) for name in ARMS},
        alpha_uniform_0p5=0.5,
    )
    out = folder(job)
    out.mkdir(parents=True, exist_ok=True)
    temporary = out / "predictions.tmp.npz"
    np.savez_compressed(temporary, **arrays)
    temporary.replace(out / "predictions.npz")
    inner.f.write_json(out / "evaluation.json", result)
    inner.f.write_json(out / "completion.json", {
        key: inner.f.sha(out / key) for key in ("evaluation.json", "predictions.npz")
    })


def valid(job, identity):
    out = folder(job)
    if not (out / "completion.json").exists():
        check(not (out / "evaluation.json").exists(), "Evaluation exists without completion identity")
        return False
    check(inner.read(out / "completion.json") == {
        key: inner.f.sha(out / key) for key in ("evaluation.json", "predictions.npz")
    }, "Corrupt outer-test result")
    record = inner.read(out / "evaluation.json")
    check(record["identity"] == identity and record["job"] == list(job),
          "Outer-test result identity mismatch")
    with np.load(out / "predictions.npz", allow_pickle=False) as arrays:
        check(len(arrays["uids"]) == record["n_test"] and len(set(arrays["uids"].astype(str))) == record["n_test"],
              "Outer-test prediction UID mismatch")
        check(arrays["y"].shape == (record["n_test"],), "Outer-test label shape mismatch")
    return True


def worker(gpu, indices):
    ctx = context()
    doc = ctx[-1]
    check(inner.read(ROOT / "manifest.json") == doc, "Outer manifest drift")
    identity = inner.f.digest(doc)
    device = controls.wcc._setup_device(gpu)
    torch.empty(1, device=device)
    for index in indices:
        job = jobs()[index]
        out = folder(job)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not valid(job, identity):
                print("start", job, "gpu", gpu, flush=True)
                started = time.monotonic()
                run(job, ctx, device)
                check(valid(job, identity), "Missing outer-test completion record")
                print("done", job, "seconds", round(time.monotonic() - started, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--worker", type=int, nargs="+")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--folder")
    args = parser.parse_args()
    if args.prepare:
        initialize()
    elif args.worker is not None:
        check(args.folder == str(ROOT), "Invalid output folder")
        worker(args.gpu, args.worker)
    else:
        parser.error("Specify --prepare or --worker")
