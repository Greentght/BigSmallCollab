"""Calibration-only F/G/H controls for the retained five-arm WCC run."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
          "BIGSMALLCOLLAB_CPU_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[k] = "1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import argparse
import copy
import fcntl
import hashlib
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from collab.all45_nocam_vs_kd import classifier, ensemble_scores, take
from collab.direct_fc_kd import effective_kd_weight
from collab.unified_pack4_probe import UnifiedPack4TeacherProbe
from experiments.bidir import wcc_five_arm_001 as old
from experiments.bidir import ce_rng_replay as replay
from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import wcc_final_protocol as protocol
from experiments.bidir.run_wcc_final import _setup_device, receiver, fold as fold_cam
from experiments.storage import RESULTS_ROOT, require_external_output

ROOT = require_external_output(RESULTS_ROOT / "bidir/wcc_global_controls_001_9pair_3seed_v1")
ARMS = ("F_pooled", "G_global_fc", "H_direct_fc")
MAX_WINDOW_ATOL = 1e-4
MEAN_WINDOW_ATOL = 1e-6
FILES = ("experiments/bidir/run_wcc_global_controls_001.py",
         "experiments/bidir/queue_wcc_global_controls_001.py",
         "experiments/bidir/wcc_five_arm_001.py", "experiments/bidir/ce_rng_replay.py",
         "experiments/bidir/fixed_fewshot.py", "experiments/bidir/run_wcc_final.py",
         "experiments/bidir/wcc_final_preprocessing.py", "collab/temporal_cam.py",
         "collab/wcc_final_adfcnn.py", "collab/unified_pack4_probe.py",
         "collab/window_class_cam_kd.py", "collab/all45_nocam_vs_kd.py",
         "collab/direct_fc_kd.py")
MANIFEST = ROOT / "manifest.json"

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def folder(teacher, subject, seed):
    return ROOT / "runs" / old.DATASET / f"s{subject}_seed{seed}" / teacher

def native_folder(teacher, subject, seed):
    return ROOT / "teacher_native_targets" / old.DATASET / f"s{subject}_seed{seed}" / teacher

def old_folder(teacher, subject, seed):
    return old.ROOT / "runs" / old.DATASET / f"s{subject}_seed{seed}" / teacher

def old_target_folder(teacher, subject, seed):
    return old.ROOT / "teacher_targets" / old.DATASET / f"s{subject}_seed{seed}" / teacher

def load_frozen(verify_weights=False):
    old_manifest = protocol.read(old.MANIFEST_PATH)
    frozen_path = protocol.ROOT / "frozen.json"
    check(fixed.sha(frozen_path) == old_manifest["frozen_sha256"], "Frozen configuration changed")
    frozen = protocol.read(frozen_path)
    if verify_weights:
        check(old.manifest(frozen, persist=False) == old_manifest, "Original run manifest/source/weights changed")
    else:
        for name, sha in old_manifest["code_sha256"].items():
            check(fixed.sha(fixed.ROOT / name) == sha, "Original code changed: " + name)
    return frozen

def manifest(frozen, persist=False):
    doc = dict(name="wcc_global_controls_001_9pair_3seed_v1", scope="inner_validation_only",
        dataset=old.DATASET, subjects=list(range(1, 10)), seeds=list(old.SEEDS),
        teachers=list(old.TEACHERS), students=list(old.STUDENTS), arms=list(ARMS),
        original_manifest_sha256=fixed.sha(old.MANIFEST_PATH),
        frozen_sha256=fixed.sha(protocol.ROOT / "frozen.json"),
        code_sha256={f: fixed.sha(fixed.ROOT / f) for f in FILES},
        recipe=dict(epochs=100, temperature=4., alpha=.5, gate="T1 entropy",
            F="B global target and mass, KL once after mean of four pooled student logits",
            G="B global target and mass, independent full native-classifier-input FC",
            H="G identical FC and mass, T4 native teacher logits from verified replay",
            fc_initialization="fold of initial temporal head, matching native-length mean at eval",
            teacher_replay_max_window_atol=MAX_WINDOW_ATOL, teacher_replay_mean_window_atol=MEAN_WINDOW_ATOL,
            split="original calibration-only 29/14; exact UID and order SHA checked",
            loss="native CE + scheduled 0.5*T^2 batch-normalized KL, original optimizer and clipping"))
    if MANIFEST.exists():
        check(protocol.read(MANIFEST) == doc, "New experiment manifest changed")
    elif persist:
        old.write_json(MANIFEST, doc)
    else:
        raise ValueError("New experiment manifest missing")
    return doc

def completed(path, names):
    if not (path / "completion.json").is_file():
        return False
    check(protocol.read(path / "completion.json") == {n: fixed.sha(path / n) for n in names},
          "Corrupt completion: " + str(path))
    return True

def complete(path, names):
    old.write_json(path / "completion.json", {n: fixed.sha(path / n) for n in names})

def teacher_replay(frozen, teacher, subject, seed, inputs, orders, order_sha, device):
    tf = old_target_folder(teacher, subject, seed)
    check(completed(tf, ("evaluation.json", "targets.npz")), "Original teacher cache incomplete")
    te = protocol.read(tf / "evaluation.json")
    check(te["scope"] == "inner_train_targets_only" and te["teacher"] == teacher and
          te["subject"] == subject and te["seed"] == seed, "Teacher cache identity mismatch")
    check(te["train_uid_sha256"] == inputs["train_uid_sha256"] and
          te["val_uid_sha256"] == inputs["val_uid_sha256"] and te["order_sha256"] == order_sha,
          "Teacher cache split/order mismatch")
    with np.load(tf / "targets.npz", allow_pickle=False) as z:
        original = z["targets"]
    check(original.shape == (100, 29, 2, 4) and fixed.array_sha(original) == te["trace"]["target_sha256"],
          "Original target array mismatch")
    out = native_folder(teacher, subject, seed)
    if completed(out, ("evaluation.json", "native_logits.npz")):
        rec = protocol.read(out / "evaluation.json")
        check(rec["scope"] == "inner_train_targets_only" and
              rec["manifest_sha256"] == fixed.sha(MANIFEST) and
              rec["original_target_sha256"] == te["trace"]["target_sha256"] and
              rec["train_uid_sha256"] == inputs["train_uid_sha256"] and rec["order_sha256"] == order_sha,
              "Native teacher cache identity mismatch")
        with np.load(out / "native_logits.npz", allow_pickle=False) as z:
            native = z["native_logits"]
        check(native.shape == (100, 29, 2) and fixed.array_sha(native) == rec["native_array_sha256"],
              "Native teacher cache array mismatch")
        return torch.as_tensor(original, device=device), torch.as_tensor(native, device=device), rec
    raw = old.entry(frozen, teacher, "ifnet")
    ref = old.teacher_ref(frozen, teacher, subject, seed)
    adapter, net, rng, init = replay.build(teacher, old.DATASET, inputs["split"], 2, seed, device,
                                           ref, frozen["protocol"])
    train, val, _ = old.prepare_teacher_input(teacher, old.DATASET, inputs["split"], adapter)
    train, val = train.to(device), val.to(device)
    cfg, mod = old.opt_config(raw["teacher"]), raw["module"]
    probe_seed = seed + int(mod["probe_head_seed_offset"]) + int(frozen["protocol"]["model_seed_offsets"][teacher])
    probe = UnifiedPack4TeacherProbe(net, teacher, 2, train.shape[1], probe_seed,
                                     target_steps=int(mod["target_steps"])).to(device)
    probe_init = fixed.state_hash(probe)
    probe_lr = float(mod["probe_lr"]) * max(1., float(mod["low_shot_lr_ref_trials"]) / 29)
    po = torch.optim.AdamW(probe.parameters(), lr=probe_lr, weight_decay=float(mod["probe_wd"]))
    po.param_groups[0]["base_lr"] = probe_lr
    opt = old.optimizer(net, cfg)
    y = torch.as_tensor(inputs["split"]["y_cal"], dtype=torch.long, device=device)
    maps_all = torch.empty((100, 29, 2, 4), device=device)
    native_all = torch.empty((100, 29, 2), device=device)
    trace = te["trace"]
    for k, v in (("initial_model_sha256", init["initial_model_sha256"]),
                 ("probe_initial_sha", probe_init), ("probe_seed", probe_seed), ("probe_lr", probe_lr),
                 ("train_sha", fixed.array_sha(train.cpu().numpy())),
                 ("val_sha", fixed.array_sha(val.cpu().numpy()))):
        check(trace[k] == v, "Teacher replay identity differs: " + k)
    updates = 0
    for ep, order in enumerate(orders):
        net.train()
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)):
                logits = adapter.forward(net, train[idx])[1]
            pooled, maps = probe.take(len(idx))
            maps_all[ep, idx] = maps.detach()
            native_all[ep, idx] = logits.detach()
            F.cross_entropy(logits, y[idx], label_smoothing=cfg["label_smoothing"]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip_grad_norm"], error_if_nonfinite=True)
            opt.step()
            po.zero_grad(set_to_none=True)
            F.cross_entropy(pooled, y[idx]).backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), float(mod["probe_clip"]), error_if_nonfinite=True)
            po.step()
            updates += 1
        old.old.cross.cosine(opt, ep + 1, 100)
        old.old.cross.cosine(po, ep + 1, 100)
    torch.cuda.synchronize(device)
    probe.close()
    replay_maps = maps_all.cpu().numpy()
    native = native_all.cpu().numpy()
    delta = np.abs(replay_maps.astype(np.float64) - original.astype(np.float64))
    maxerr, meanerr = float(delta.max()), float(delta.mean())
    sha = fixed.array_sha(replay_maps)
    check(updates == trace["updates"], "Teacher update count mismatch")
    check(np.isfinite(native).all() and maxerr <= MAX_WINDOW_ATOL and meanerr <= MEAN_WINDOW_ATOL,
          f"Teacher replay window mismatch max={maxerr:.9g} mean={meanerr:.9g} "
          f"original={trace['target_sha256']} replay={sha}")
    rec = dict(scope="inner_train_targets_only", teacher=teacher, subject=subject, seed=seed,
               manifest_sha256=fixed.sha(MANIFEST), original_target_sha256=trace["target_sha256"],
               replay_target_sha256=sha, exact_window_hash=(sha == trace["target_sha256"]),
               max_window_abs_error=maxerr, mean_window_abs_error=meanerr,
               native_array_sha256=fixed.array_sha(native), train_uid_sha256=inputs["train_uid_sha256"],
               val_uid_sha256=inputs["val_uid_sha256"], order_sha256=order_sha,
               initial_model_sha256=init["initial_model_sha256"], probe_initial_sha=probe_init,
               probe_seed=probe_seed, probe_lr=probe_lr, updates=updates,
               source_target_path=str(tf / "targets.npz"), source_target_file_sha256=te["artifact_sha256"])
    out.mkdir(parents=True, exist_ok=True)
    old.save_npz(out / "native_logits.npz", native_logits=native)
    old.write_json(out / "evaluation.json", rec)
    complete(out, ("evaluation.json", "native_logits.npz"))
    del net, opt, probe, po, maps_all, native_all
    return torch.as_tensor(original, device=device), torch.as_tensor(native, device=device), rec

class FullWidthFC(nn.Module):
    """Independent readout on the exact native classifier input."""
    def __init__(self, model, architecture, temporal):
        super().__init__()
        self.architecture = architecture
        native = classifier(model, architecture)
        check(native.bias is not None, "Native classifier must have bias for folding")
        weight = native.weight
        width = weight[0].numel()
        with torch.random.fork_rng(devices=[]):
            self.aux_fc = nn.Linear(width, weight.shape[0], bias=True)
        self.aux_fc.to(device=weight.device, dtype=weight.dtype)
        rw = temporal.readout.weight.detach().squeeze(-1)
        if architecture == "adfcnn":
            folded = rw[:, :, None] * temporal.c.detach()[None, None, :]
        else:
            check(width % rw.shape[1] == 0, "Temporal channels do not divide native width")
            length = width // rw.shape[1]
            folded = rw[:, :, None].expand(-1, -1, length) / length
        check(folded.numel() == weight.numel(), "Folded temporal width differs from native")
        with torch.no_grad():
            self.aux_fc.weight.copy_(folded.reshape_as(self.aux_fc.weight))
            self.aux_fc.bias.copy_(temporal.readout.bias.detach())
        self._feature = None
        self._handle = native.register_forward_pre_hook(self._capture)

    def _capture(self, _module, inputs):
        self._feature = inputs[0]

    def take(self, batch):
        value, self._feature = self._feature, None
        check(value is not None and value.shape[0] == batch, "Missing native classifier input")
        return self.aux_fc(value.reshape(batch, -1)), None

    def close(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._feature = None

def fold_full(model, head, architecture, alpha):
    check(not any(m.training for m in model.modules()), "Fold requires eval mode")
    native = classifier(model, architecture)
    folded = copy.deepcopy(model, {id(head): head})
    for m in folded.modules():
        m._forward_hooks.clear()
        m._forward_pre_hooks.clear()
        m._backward_hooks.clear()
    target = classifier(folded, architecture)
    with torch.no_grad():
        weight = native.weight.detach()
        if architecture == "ifnet":
            weight = torch.renorm(weight, p=2, dim=0, maxnorm=native.max_norm)
            target.max_norm = float("inf")
        target.weight.copy_((1-alpha)*weight + alpha*head.aux_fc.weight.detach().reshape_as(weight))
        target.bias.copy_((1-alpha)*native.bias.detach() + alpha*head.aux_fc.bias.detach())
    return folded.eval()

def global_target(logits, temperature):
    p = F.softmax(logits / temperature, dim=1)
    p1 = F.softmax(logits, dim=1)
    entropy = -(p1 * p1.clamp_min(1e-12).log()).sum(1)
    gate = (1 - entropy / math.log(logits.shape[1])).clamp(0, 1)
    mass = gate.sum(-1)
    q = (p * gate[:, None, :]).sum(-1) / mass.clamp_min(1e-8)[:, None]
    q = torch.where((mass > 1e-8)[:, None], q, torch.full_like(q, 1. / logits.shape[1]))
    return q, mass

def trial_kd(student_logits, q, mass, temperature):
    bins = F.kl_div(F.log_softmax(student_logits / temperature, dim=1), q, reduction="none").sum(1)
    return (mass * bins * temperature**2).sum() / (mass.sum() + 1e-8)

def init_head(net, student, seed, samples, adapter, train, device, kind):
    temporal = receiver(net, student, "cam", 2, seed, input_samples=samples, target_steps=4).to(device)
    if kind == "F_pooled":
        return temporal, dict(temporal_init_sha256=fixed.state_hash(temporal))
    full = FullWidthFC(net, student, temporal).to(device)
    before = fixed.state_hash(net)
    state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    mode = net.training
    net.eval()
    with torch.random.fork_rng(devices=[device.index]), torch.no_grad():
        adapter.forward(net, train[:min(4, len(train))])
        temp_score, maps = take(temporal, min(4, len(train)))
        fc_score, _ = take(full, min(4, len(train)))
        err = float((temp_score - fc_score).abs().max())
        pooled_err = float((F.adaptive_avg_pool1d(maps, 4).mean(-1) - fc_score).abs().max())
    net.load_state_dict(state)
    net.train(mode)
    check(fixed.state_hash(net) == before and err < 1e-5, f"Initial folded FC mismatch {student}: {err}")
    info = dict(temporal_init_sha256=fixed.state_hash(temporal),
                folded_fc_init_sha256=fixed.state_hash(full), initial_native_mean_max_error=err,
                initial_four_pooled_mean_max_difference=pooled_err)
    temporal.close()
    return full, info

def train_arm(frozen, teacher, student, arm, seed, inputs, start, orders, targets, native_targets, device, old_b):
    cfg, mod = old.opt_config(old.entry(frozen, teacher, student)["student"]), old.entry(frozen, teacher, student)["module"]
    adapter, original, original_rng, train, val, init = start
    net, rng = copy.deepcopy(original), copy.deepcopy(original_rng)
    opt = old.optimizer(net, cfg)
    head_seed = seed + int(frozen["protocol"]["model_seed_offsets"][student]) + int(mod["head_seed_offset"])
    head, init_info = init_head(net, student, head_seed, train.shape[-1], adapter, train, device, arm)
    check(init_info["temporal_init_sha256"] == old_b["head_init"], "Temporal initialization differs from B")
    head_lr = cfg["lr"] * float(mod["head_lr_mult"]) * max(
        1., float(mod["low_shot_lr_ref_trials"]) / len(inputs["split"]["y_cal"]))
    check(abs(head_lr - old_b["head_lr"]) < 1e-15, "Head LR differs from B")
    head_init = fixed.state_hash(head)
    opt.add_param_group(dict(params=head.parameters(), lr=head_lr, base_lr=head_lr))
    clip = [p for group in opt.param_groups for p in group["params"] if p.requires_grad]
    labels = torch.as_tensor(inputs["split"]["y_cal"], dtype=torch.long, device=device)
    updates, started = 0, time.monotonic()
    for ep, order in enumerate(orders):
        net.train()
        lam = effective_kd_weight(ep + 1, mod["kd_weight"], mod["warmup_epochs"], mod["ramp_epochs"])
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)):
                main = adapter.forward(net, train[idx])[1]
            aux, maps = take(head, len(idx))
            ce = F.cross_entropy(main, labels[idx], label_smoothing=cfg["label_smoothing"])
            if lam:
                q, mass = global_target(targets[ep, idx], mod["temperature"])
                if arm == "F_pooled":
                    aux_kd = F.adaptive_avg_pool1d(maps, 4).mean(-1)
                else:
                    aux_kd = aux
                if arm == "H_direct_fc":
                    q = F.softmax(native_targets[ep, idx] / float(mod["temperature"]), dim=1)
                loss = ce + lam * trial_kd(aux_kd, q, mass, float(mod["temperature"]))
            else:
                loss = ce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clip, cfg["clip_grad_norm"], error_if_nonfinite=True)
            opt.step()
            updates += 1
        old.old.cross.cosine(opt, ep + 1, 100)
    torch.cuda.synchronize(device)
    stream = old.stream_digest(rng)
    check(init["initial_model_sha256"] == old_b["initial_model_sha256"] and
          init["train_sha"] == old_b["train_sha"] and init["val_sha"] == old_b["val_sha"] and
          stream == old_b["stream_end"] and updates == old_b["updates"] and cfg == old_b["optimizer"],
          "Receiver initial/input/dropout/update identity differs from B")
    trace = dict(initial_model_sha256=init["initial_model_sha256"], train_sha=init["train_sha"],
        val_sha=init["val_sha"], head_init=head_init, head_lr=head_lr, stream_end=stream,
        updates=updates, optimizer=cfg, alpha=mod["alpha"], temperature=mod["temperature"],
        kd_weight=mod["kd_weight"], warmup_epochs=mod["warmup_epochs"], ramp_epochs=mod["ramp_epochs"],
        train_seconds=time.monotonic()-started, **init_info)
    if arm == "F_pooled":
        check(head_init == old_b["head_init"], "F temporal head differs from B")
    net.eval()
    head.eval()
    folded = fold_cam(net, head, student, "cam", float(mod["alpha"])) if arm == "F_pooled" else fold_full(
        net, head, student, float(mod["alpha"]))
    parts, maxerr = {k: [] for k in ("main", "aux", "fused")}, 0.
    with torch.no_grad():
        for chunk in val.split(cfg["batch_size"]):
            main = adapter.forward(net, chunk)[1]
            aux, _ = take(head, len(chunk))
            fused = ensemble_scores(main, aux, student, float(mod["alpha"]))
            out = adapter.forward(folded, chunk)[1]
            err = float((fused - out).abs().max())
            maxerr = max(maxerr, err)
            check(err < 1e-4 and torch.equal(fused.argmax(1), out.argmax(1)), "Folding mismatch")
            for k, v in (("main", main), ("aux", aux), ("fused", fused)):
                parts[k].append(v.cpu().numpy())
    trace["max_abs_fold_error"] = maxerr
    head.close()
    return {k: np.concatenate(v) for k, v in parts.items()}, trace

def run(teacher, subject, seed, gpu):
    device = _setup_device(gpu)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    frozen = load_frozen()
    manifest(frozen)
    inputs = old.inner_split(frozen, subject, seed)
    orders, order_sha = old.make_orders(inputs, seed, frozen, device)
    rf = old_folder(teacher, subject, seed)
    check(completed(rf, ("evaluation.json", "predictions.npz")), "Original run incomplete")
    ref = protocol.read(rf / "evaluation.json")
    check(ref["scope"] == "inner_validation" and ref["train_uids"] == inputs["train_uids"] and
          ref["val_uids"] == inputs["val_uids"] and ref["order_sha256"] == order_sha,
          "Original run split/order mismatch")
    out = folder(teacher, subject, seed)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if completed(out, ("evaluation.json", "predictions.npz")):
            return
        targets, native, teacher_trace = teacher_replay(frozen, teacher, subject, seed, inputs, orders, order_sha, device)
        check(ref["teacher_targets_sha256"] == teacher_trace["original_target_sha256"], "B teacher target differs")
        with np.load(rf / "predictions.npz", allow_pickle=False) as z:
            y, uids = z["y"].copy(), z["uids"].astype(str).copy()
        check(np.array_equal(y, inputs["split"]["y_test"]) and uids.tolist() == inputs["val_uids"],
              "Original inner validation predictions differ in identity")
        arrays, students = dict(y=y, uids=uids), {}
        for student in old.STUDENTS:
            start = old.build_student(frozen, student, subject, seed, inputs["split"], device)
            b = ref["students"][student]["arms"]["B_global"]
            arms = {}
            for arm in ARMS:
                scores, tr = train_arm(frozen, teacher, student, arm, seed, inputs, start, orders,
                                       targets, native, device, b)
                arms[arm] = dict(trace=tr, metrics={h: old.metric(y, v) for h, v in scores.items()})
                for h, v in scores.items():
                    arrays[f"{student}_{arm}_{h}"] = v
            check(arms["G_global_fc"]["trace"]["head_init"] == arms["H_direct_fc"]["trace"]["head_init"],
                  "G/H FC initialization differs")
            students[student] = arms
            del start
        ev = dict(scope="inner_validation", dataset=old.DATASET, teacher=teacher, subject=subject, seed=seed,
                  manifest_sha256=fixed.sha(MANIFEST), original_run_path=str(rf),
                  original_run_evaluation_sha256=fixed.sha(rf / "evaluation.json"),
                  train_uid_sha256=inputs["train_uid_sha256"], val_uid_sha256=inputs["val_uid_sha256"],
                  order_sha256=order_sha, teacher_replay=teacher_trace, students=students)
        old.save_npz(out / "predictions.npz", **arrays)
        ev["artifact_path"] = str(out / "predictions.npz")
        ev["artifact_sha256"] = fixed.sha(out / "predictions.npz")
        old.write_json(out / "evaluation.json", ev)
        complete(out, ("evaluation.json", "predictions.npz"))
        print("completed", teacher, subject, seed, flush=True)
    del targets, native
    torch.cuda.empty_cache()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", choices=old.TEACHERS, required=True)
    p.add_argument("--subject", type=int, choices=range(1, 10), required=True)
    p.add_argument("--seed", type=int, choices=old.SEEDS, required=True)
    p.add_argument("--gpu", type=int, required=True)
    a = p.parse_args()
    run(a.teacher, a.subject, a.seed, a.gpu)

if __name__ == "__main__":
    main()
