"""Within-calibration NeuroGPT controls. One shared, in-memory online teacher per group."""
from __future__ import annotations

import os

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
    "BIGSMALLCOLLAB_CPU_THREADS",
):
    os.environ[key] = "1"

import argparse
from copy import deepcopy
import fcntl
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from collab.all45_nocam_vs_kd import classifier, ensemble_scores, take
from collab.direct_fc_kd import effective_kd_weight
from collab.unified_pack4_probe import UnifiedPack4TeacherProbe
from collab.window_class_cam_kd import WindowClassCAMKDLoss
from experiments.bidir import ce_rng_replay as replay, fixed_fewshot as f
from experiments.bidir import wcc_final_protocol as mi, run_wcc_final as wcc
from experiments.bidir import p300_ssvep_wcc_v4_protocol as erp, run_p300_ssvep_wcc_v4 as cross
from experiments.storage import (
    RESULTS_ROOT,
    REPORTS_ROOT,
    require_external_output,
    require_report_output,
)

NAME = "wcc_neurogpt_head_controls_inner_v1"
ROOT = require_external_output(RESULTS_ROOT / "bidir" / NAME)
REPORT = require_report_output(REPORTS_ROOT / NAME / "report.md").parent
CONFIG = f.ROOT / "configs/methods/wcc_neurogpt_head_controls.yaml"
COUNTS = {**mi.DATASETS, **erp.DATASETS}
STUDENTS = mi.STUDENTS
SEEDS = mi.SEEDS
TEACHER = "neurogpt"
ARMS = {
    "native": ("native", False, "base"),
    "temporal": ("temporal", False, "base"),
    "temporal_wcc_lr": ("temporal", False, "wcc"),
    "single": ("temporal", True, "wcc"),
    "dual": ("native", True, "wcc"),
    "kd_copy": ("none", True, "wcc"),
}
read = mi.read


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def jobs():
    return [(d, s, z) for d, n in COUNTS.items() for s in range(1, n + 1) for z in SEEDS]


def directory(job):
    ds, sub, seed = job
    return ROOT / "runs" / ds / f"s{sub}_seed{seed}"


def holdout(y):
    """Preserve supplied order inside each class. Never reselect the split by score."""
    labels = np.asarray(y)
    val = np.zeros(len(y), dtype=bool)
    for k in np.unique(labels):
        rows = np.flatnonzero(labels == k)
        check(len(rows) >= 3, "Insufficient calibration class")
        val[rows[-(len(rows) // 3) :]] = True
    return np.flatnonzero(~val), np.flatnonzero(val)


def recipes(m, e):
    # Materialize one explicit entry per condition. Source YAMLs do not supply
    # any missing defaults at run time.
    cfg = dict(
        epochs=100,
        seeds=list(SEEDS),
        teacher=TEACHER,
        holdout="last_floor_third_per_class",
        adfcnn_receiver="branch_aligned_interval_overlap_v1",
        tasks={},
    )
    for ds in COUNTS:
        entries = {}
        for student in STUDENTS:
            if ds in mi.DATASETS:
                src = m["parameters"][ds][TEACHER + "_" + student][mi.ARM]
                teacher, native = src["teacher"], src["student"]
                module = dict(src["module"])
                for k in (
                    "teacher_probe_type",
                    "student_head_lr_mult",
                    "probe_scheduler",
                    "adfcnn_receiver",
                ):
                    module.pop(k)
                check(teacher["epochs"] == native["epochs"] == 100, "epoch drift")

                def optim(record):
                    return dict(
                        optimizer=record["optimizer_type"],
                        **{
                            k: record[k]
                            for k in (
                                "lr",
                                "weight_decay",
                                "batch_size",
                                "optimizer_eps",
                                "optimizer_betas",
                                "clip_grad_norm",
                                "label_smoothing",
                            )
                        },
                    )

                teacher, native = optim(teacher), optim(native)
            else:

                def optim(record):
                    return dict(
                        **record,
                        optimizer_eps=e["optimizer_eps"],
                        optimizer_betas=e["optimizer_betas"],
                        clip_grad_norm=e["clip_grad_norm"],
                        label_smoothing=e["label_smoothing"],
                    )

                teacher = optim(e["methods"]["teacher_ce"]["models"][TEACHER])
                native = optim(e["methods"]["student_ce"]["models"][student])
                module = dict(e["module"], head_lr_mult=e["student_head_lr_mult"][student])
            entries[student] = {
                arm: dict(
                    ce=ce, kd=kd, temporal_rate=rate, student=native, teacher=teacher, module=module
                )
                for arm, (ce, kd, rate) in ARMS.items()
            }
        cfg["tasks"][ds] = entries
    return cfg


def context():
    m = read(mi.ROOT / "frozen.json")
    x = read(erp.ROOT / "frozen.json")
    cfg = f.parameter_yaml(CONFIG)
    check(
        m["parameters"] == f.parameter_yaml(mi.PARAMETERS) and m["protocol"] == f.load_protocol(),
        "MI source parameters or protocol changed",
    )
    mi.validate_parameter_rules(m["parameters"])
    check(x["parameters"] == erp.settings(), "Transfer parameters changed")
    check(cfg == recipes(m, x["parameters"]), "Controls differ from fixed training recipes")
    for name in (TEACHER, "cbramod"):
        weights = m["weights"][name]
        check(
            mi.content_sha(weights["path"]) == weights["sha256"] == x["weights"][name]["sha256"],
            "Weight drift",
        )
    files = set(m["code_sha256"]) | set(x["code"]) | {str(Path(__file__).resolve().relative_to(f.ROOT))}
    manifest = dict(
        parameters=cfg,
        config_sha256=f.sha(CONFIG),
        source_frozen_sha256=[f.sha(p.ROOT / "frozen.json") for p in (mi, erp)],
        code={k: f.sha(f.ROOT / k) for k in sorted(files)},
        torch=str(torch.__version__),
        numpy=str(np.__version__),
        jobs=[list(j) for j in jobs()],
        scope="inner_validation",
    )
    return m, x, cfg, manifest


def initialize():
    ROOT.mkdir(parents=True, exist_ok=True)
    m, x, cfg, doc = context()
    path = ROOT / "manifest.json"
    if path.exists():
        check(read(path) == doc, "Existing controls run changed")
    else:
        f.write_json(path, doc)
    print(ROOT, f.digest(doc), len(jobs()), flush=True)


def inputs(job, m, x):
    ds, sub, seed = job
    if ds in mi.DATASETS:
        src, split, ids, _ = f.data_for(ds, sub - 1, seed, m["protocol"])
        raw, y = split["x_cal_raw"], split["y_cal"]
        rec = m["splits"][f"{ds}:{sub-1}:{seed}"]
        check(
            ids == rec["calibration_uids"]
            and f.uid_hash(ids) == rec["train_uid_sha256"]
            and src.source_manifest_sha256 == rec["source_manifest_sha256"],
            "MI calibration source changed",
        )
        source = src.source_manifest_sha256
    else:
        entry = x["parameters"]["datasets"][ds]
        src = erp.load_source(ds, selected_session=entry["selected_session"])
        mask = next(
            a["train_mask"]
            for a in erp.split_dataset_fewshot(src, entry["fraction"])
            if int(a["subject_id"]) == sub
        )
        ids = src.metadata.trial_uid[mask].tolist()
        raw, y = src.eeg_data[mask], src.labels[mask]
        source = src.manifest_sha256
        check(
            source == x["sources"][ds]["manifest_sha256"]
            and erp.digest(ids) == x["splits"][f"{ds}:{sub}"]["cal_uid_sha256"],
            "ERP/SSVEP calibration source changed",
        )
    check(len(ids) == len(set(ids)) == len(y), "duplicate or missing UID")
    it, iv = holdout(y)
    return dict(
        x_cal_raw=raw[it],
        y_cal=y[it],
        x_test_raw=raw[iv],
        y_test=y[iv],
        train=np.array(ids)[it].tolist(),
        val=np.array(ids)[iv].tolist(),
        source=source,
    )


def build(job, m, x, split, name, k, device):
    ds, sub, z = job
    if ds in mi.DATASETS:
        pair = TEACHER + "_" + ("ifnet" if name == TEACHER else name)
        ref = m["references"][mi.ref_key(pair, ds, sub - 1, z)]["ce"][name]
        adapter, model, rng, trace = replay.build(name, ds, split, k, z, device, ref, m["protocol"])
        mi.validate_initial_trace(trace, name, ref)
        train, val, _ = f.prepare_input(name, ds, split, adapter)

        def forward(net, batch):
            return adapter.forward(net, batch)[1]

    else:
        e = x["parameters"]
        model, forward = cross.build(name, ds, z, device, e)
        rng = replay.IsolatedStream(
            f.ModelRNG(z + e["model_seed_offsets"][name] + e["model_dropout_seed_offset"], device)
        )
        train, val = [erp.preprocess(split[q], name, ds, e) for q in ("x_cal_raw", "x_test_raw")]
        trace = dict(initial_model_sha256=cross.state_hash(model))
        spec = dict(dataset=ds, subject=sub, seed=z)
        ref = erp.run_folder(spec, name, "teacher_ce" if name == TEACHER else "student_ce")
        check(
            trace["initial_model_sha256"] == read(ref / "evaluation.json")["initial_model_sha256"],
            "initial hash changed",
        )
    trace.update(train_sha=f.array_sha(train.numpy()), val_sha=f.array_sha(val.numpy()))
    return model, forward, rng, train.to(device), val.to(device), trace


def optimizer(model, c):
    opt = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam}[c["optimizer"]](
        model.parameters(),
        lr=c["lr"],
        betas=c["optimizer_betas"],
        eps=c["optimizer_eps"],
        weight_decay=c["weight_decay"],
    )
    opt.param_groups[0]["base_lr"] = c["lr"]
    return opt


def teacher(job, m, x, split, device, entry, orders, y, k, weight):
    ds, sub, z = job
    cfg, mod = entry["teacher"], entry["module"]
    net, forward, rng, train, val, trace = build(job, m, x, split, TEACHER, k, device)
    spec = dict(dataset=ds, subject=sub, seed=z)
    if ds in mi.DATASETS:
        probe = UnifiedPack4TeacherProbe(
            net,
            TEACHER,
            k,
            train.shape[1],
            z + mod["probe_head_seed_offset"] + m["protocol"]["model_seed_offsets"][TEACHER],
            target_steps=4,
        )
    else:
        probe = cross.make_probe(net, TEACHER, spec, x["parameters"])
    probe.to(device)
    opt = optimizer(net, cfg)
    lr = mod["probe_lr"] * max(1.0, mod["low_shot_lr_ref_trials"] / len(y))
    popt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=mod["probe_wd"])
    popt.param_groups[0]["base_lr"] = lr
    trace.update(probe_initial_sha=f.state_hash(probe), probe_lr=lr)
    targets = torch.empty((len(orders), len(y), k, 4), device=device)
    for ep, order in enumerate(orders):
        net.train()
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)):
                logits = forward(net, train[idx])
            pooled, maps = probe.take(len(idx))
            targets[ep, idx] = maps.detach()
            F.cross_entropy(
                logits, y[idx], weight=weight, label_smoothing=cfg["label_smoothing"]
            ).backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), cfg["clip_grad_norm"], error_if_nonfinite=True
            )
            opt.step()
            popt.zero_grad(set_to_none=True)
            F.cross_entropy(pooled, y[idx], weight=weight).backward()
            torch.nn.utils.clip_grad_norm_(
                probe.parameters(), mod["probe_clip"], error_if_nonfinite=True
            )
            popt.step()
        for o in (opt, popt):
            cross.cosine(o, ep + 1, 100)
    probe.close()
    net.eval()
    with torch.no_grad():
        scores = torch.cat([forward(net, chunk) for chunk in val.split(cfg["batch_size"])])
    trace["target_sha256"] = f.array_sha(targets.cpu().numpy())
    return targets, scores, trace


def objective(ce, kd, w):
    if kd is None or not w:
        return ce
    return w * kd if ce is None else ce + w * kd


def student(name, entry, start, device, head_seed, orders, y, weight, targets):
    cfg, mod = entry["student"], entry["module"]
    k = targets.shape[2]
    original, forward, original_rng, train, val, _ = start
    net, rng = deepcopy(original), deepcopy(original_rng)
    opt = optimizer(net, cfg)
    head = None
    lr = cfg["lr"]
    if entry["ce"] != "native" or entry["kd"]:
        head = wcc.receiver(net, name, "cam", k, head_seed, train.shape[-1], mod["target_steps"]).to(
            device
        )
        if entry["temporal_rate"] == "wcc":
            lr = lr * mod["head_lr_mult"] * max(1.0, mod["low_shot_lr_ref_trials"] / len(y))
        opt.add_param_group(dict(params=head.parameters(), lr=lr, base_lr=lr))
    if entry["ce"] != "native":
        # Keep the forward graph and dropout calls identical; discard this readout.
        classifier(net, name).requires_grad_(False)
    trace = dict(
        head_lr=lr if head is not None else None,
        head_init=f.state_hash(head) if head is not None else None,
        updates=0,
        first_step=None,
    )
    clip = [v for g in opt.param_groups for v in g["params"] if v.requires_grad]
    criterion = WindowClassCAMKDLoss(mod["temperature"], mod["target_steps"], mod["use_entropy_gate"])
    trace["active_parameters"] = sum(v.numel() for v in clip)
    then = time.monotonic()
    for ep, order in enumerate(orders):
        net.train()
        w = effective_kd_weight(ep + 1, mod["kd_weight"], mod["warmup_epochs"], mod["ramp_epochs"])
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)):
                native = forward(net, train[idx])
            aux, maps = take(head, len(idx)) if head is not None else (None, None)
            ce = kd = None
            if entry["ce"] != "none":
                logits = native if entry["ce"] == "native" else aux
                ce = F.cross_entropy(
                    logits, y[idx], weight=weight, label_smoothing=cfg["label_smoothing"]
                )
            if entry["kd"] and w:
                kd, _ = criterion(targets[ep, idx], maps, compute_diagnostics=False)
            loss = objective(ce, kd, w)
            if loss is None:
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clip, cfg["clip_grad_norm"], error_if_nonfinite=True)
            opt.step()
            trace["updates"] += 1
            if trace["first_step"] is None:
                trace["first_step"] = ep + 1
        cross.cosine(opt, ep + 1, 100)
    torch.cuda.synchronize(device)
    trace["train_seconds"] = time.monotonic() - then
    trace["stream_end"] = f.digest(
        {k: f.array_sha(v.cpu().numpy()) if torch.is_tensor(v) else v for k, v in rng.save().items()}
    )
    net.eval()
    if head is not None:
        head.eval()
    alpha = mod["alpha"]
    dual = entry["ce"] == "native" and entry["kd"]
    merged = wcc.fold(net, head, name, "cam", alpha) if dual else None
    parts = {}
    with torch.no_grad():
        for chunk in val.split(cfg["batch_size"]):
            z = forward(net, chunk)
            a, _ = take(head, len(chunk)) if head is not None else (None, None)
            if dual:
                avg = ensemble_scores(z, a, name, alpha)
                fold = merged(chunk)
                diff = (fold - avg).abs().max().item()
                check(
                    diff < 1e-4 and torch.equal(avg.argmax(1), fold.argmax(1)),
                    f"fold mismatch {diff} {name}",
                )
                trace["max_abs_fold_error"] = max(trace.get("max_abs_fold_error", 0.0), diff)
                scores = dict(dual_main=z, dual_aux=a, dual=fold)
            else:
                scores = {"output": z if head is None else a}
            for key, v in scores.items():
                parts.setdefault(key, []).append(v)
    if head is not None:
        head.close()
    return {k: torch.cat(v) for k, v in parts.items()}, trace


def run(job, ctx, device):
    ds, sub, z = job
    m, x, cfg, doc = ctx
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    split = inputs(job, m, x)
    k = len(np.unique(split["y_cal"]))
    y = torch.tensor(split["y_cal"], dtype=torch.long, device=device)
    w = erp.class_weights(split["y_cal"], k, ds in ("BNCI2014008", "BNCI2014009"))
    weight = None if w is None else torch.tensor(w, device=device, dtype=torch.float)
    protocol = m["protocol"] if ds in mi.DATASETS else x["parameters"]
    g = torch.Generator().manual_seed(z + protocol["shuffle_seed_offset"])
    orders = [torch.randperm(len(y), generator=g).to(device) for _ in range(100)]
    entries = cfg["tasks"][ds]
    targets, pred, tr = teacher(job, m, x, split, device, entries["ifnet"]["dual"], orders, y, k, weight)
    arrays = dict(y=split["y_test"], uids=np.array(split["val"]), teacher=pred.cpu().numpy())
    result = dict(
        job=list(job),
        manifest=f.digest(doc),
        source=split["source"],
        train=split["train"],
        val=split["val"],
        class_weights=None if w is None else w.tolist(),
        cudnn_tf32=torch.backends.cudnn.allow_tf32,
        orders_sha=f.array_sha(torch.stack(orders).cpu().numpy()),
        teacher=tr,
        students={},
        device=torch.cuda.get_device_name(device),
        cpu_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),
        loader_workers=0,
    )
    for name in STUDENTS:
        seed = (
            z
            + protocol["model_seed_offsets"][name]
            + entries[name]["dual"]["module"]["head_seed_offset"]
        )
        start = build(job, m, x, split, name, k, device)
        traces = {}
        scores = {}
        for arm, entry in entries[name].items():
            cur, traces[arm] = student(name, entry, start, device, seed, orders, y, weight, targets)
            if "output" in cur:
                scores[arm] = cur["output"]
            else:
                scores.update(cur)
        check(len({v["stream_end"] for v in traces.values()}) == 1, "Inconsistent dropout streams")
        check(
            len({v["head_init"] for v in traces.values() if v["head_init"]}) == 1,
            "Temporal initialization drift",
        )
        scores["two_copies"] = ensemble_scores(
            scores["native"], scores["kd_copy"], name, entries[name]["dual"]["module"]["alpha"]
        )
        result["students"][name] = dict(trace=start[-1], arms=traces)
        for key, v in scores.items():
            arrays[name + "_" + key] = v.cpu().numpy()
        del start
    check(all(np.isfinite(v).all() for k, v in arrays.items() if k != "uids"), "Nonfinite validation")
    out = directory(job)
    np.savez_compressed(out / "predictions.npz", **arrays)
    f.write_json(out / "evaluation.json", result)
    f.write_json(
        out / "completion.json",
        {key: f.sha(out / key) for key in ("evaluation.json", "predictions.npz")},
    )


def valid(job, identity):
    out = directory(job)
    if not (out / "completion.json").exists():
        check(not (out / "evaluation.json").exists(), "Missing completion record")
        return False
    check(
        read(out / "completion.json")
        == {key: f.sha(out / key) for key in ("evaluation.json", "predictions.npz")},
        "Corrupt completion",
    )
    rec = read(out / "evaluation.json")
    check(rec["job"] == list(job) and rec["manifest"] == identity, "Changed job")
    return True


def worker(gpu, subset):
    device = wcc._setup_device(gpu)
    torch.empty(1, device=device)
    ctx = context()
    check(ctx[-1] == read(ROOT / "manifest.json"), "Worker files changed")
    identity = f.digest(ctx[-1])
    for job in subset:
        out = directory(job)
        out.mkdir(exist_ok=True, parents=True)
        with (out / "run.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not valid(job, identity):
                print("start", job, flush=True)
                run(job, ctx, device)
                check(valid(job, identity), "missing completion")
                print("done", job, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--folder")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--jobs", type=int, nargs="+")
    args = parser.parse_args()
    if args.prepare:
        initialize()
    else:
        check(Path(args.folder).resolve() == ROOT, "Invalid reservation")
        worker(args.gpu, [jobs()[i] for i in args.jobs] if args.jobs else jobs())
