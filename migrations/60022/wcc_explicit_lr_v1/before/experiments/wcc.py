"""K×T transfer and the single post-Linear whole-trial KL control."""

import hashlib

import numpy as np
import torch
from torch.nn import functional as F

from collab.all45_nocam_vs_kd import receiver as historical_receiver
from collab.all45_nocam_vs_kd import take
from collab.direct_fc_kd import effective_kd_weight
from collab.readout import Aggregate, post_loss
from collab.unified_pack4_probe import UnifiedPack4TeacherProbe
from collab.wcc_final_adfcnn import BranchAlignedADFReceiver
from collab.window_class_cam_kd import WindowClassCAMKDLoss

from .native_core import Native, fixed
from .optimization import make_optimizer, end_epoch
from .registry import MI


def receiver(model, architecture, kind, classes, seed, input_samples=1000, target_steps=4):
    if architecture == "adfcnn":
        return BranchAlignedADFReceiver(model, classes, seed, input_samples, target_steps)
    return historical_receiver(model, architecture, kind, classes, seed)


def make_probe(t, n):
    p = t.p
    seed = t.seed + p["probe_head_seed_offset"]
    channels = t.split["x_cal_raw"].shape[1]
    tokens = None
    if t.d not in MI:
        samples = t.protocol["datasets"][t.d]["samples_250"]
        if n.name == "mirepnet":
            tokens = (samples - 99) // 15 + 1
        if n.name == "neurogpt":
            chunks = 2 if samples == 1000 else 1
            tokens = chunks * ((samples // chunks - 99) // 15 + 1)
    return UnifiedPack4TeacherProbe(
        n.net, n.name, t.classes, channels, seed, target_steps=p["target_steps"], seq_tokens=tokens
    ).to(t.device)


def aggregate(t):
    if t.method != "wcc_linear_post":
        return None
    with torch.random.fork_rng(devices=[]):
        return Aggregate(t.classes).to(t.device)


def teacher(t):
    n = Native(t, t.names[0])
    p = t.p
    probe = make_probe(t, n)
    agg = aggregate(t)
    params = list(probe.parameters()) + ([] if agg is None else list(agg.parameters()))
    lr = p["probe_lr"] * max(1.0, p["low_shot_lr_ref_trials"] / len(t.y))
    opt = make_optimizer(params, p["probe_optimizer"], lr=lr, weight_decay=p["probe_wd"])
    n.trace["probe_lr"] = lr
    series = []
    try:
        for epoch in range(1, n.epochs + 1):
            targets = torch.empty(len(t.y), t.classes, p["target_steps"], device=t.device)

            def objective(idx, z, ce):
                pooled, maps = probe.take(len(idx))
                maps = F.adaptive_avg_pool1d(maps, p["target_steps"])
                targets[idx] = maps.detach()
                # UnifiedPack4 captures detached teacher features.
                opt.zero_grad(set_to_none=True)
                logits = pooled if agg is None else agg(maps)
                F.cross_entropy(logits, t.y[idx], weight=t.weight).backward()
                torch.nn.utils.clip_grad_norm_(params, p["probe_clip"], error_if_nonfinite=True)
                opt.step()
                return ce

            n.epoch(epoch, objective)
            end_epoch(opt, p["probe_lr_schedule"], epoch, n.epochs)
            if agg is None:
                series.append(targets)
        if agg is not None:
            probe.eval()
            agg.eval().requires_grad_(False)
            _, final = n.scores(
                n.train, lambda b: F.adaptive_avg_pool1d(probe.take(b)[1], p["target_steps"])
            )
            series.append(final)
            n.trace["aggregate_sha256"] = fixed.state_hash(agg)
    finally:
        probe.close()
    n.trace.update(
        probe_sha256=fixed.state_hash(probe),
        targets_sha256=fixed.array_sha(torch.stack(series).cpu().numpy()),
    )
    return series, agg, n.scores(n.test)[0]


def heads(t):
    series, teacher_agg, pred = teacher(t)
    n = Native(t, t.names[1])
    p = t.p
    seed = t.seed + p["head_seed_offset"] + p["head_model_seed_offset"]
    if t.d not in MI and t.method == "wcc":
        # P300/SSVEP v4 used the original ADFCNN receiver.
        head = historical_receiver(n.net, n.name, "cam", t.classes, seed)
    else:
        head = receiver(n.net, n.name, "cam", t.classes, seed, n.train.shape[-1], p["target_steps"])
    head = head.to(t.device)
    agg = aggregate(t)
    params = list(head.parameters()) + ([] if agg is None else list(agg.parameters()))
    n.attach(
        params, n.cfg["lr"] * p["head_lr_mult"] * max(1.0, p["low_shot_lr_ref_trials"] / len(t.y))
    )
    crit = WindowClassCAMKDLoss(
        temperature=p["temperature"],
        target_steps=p["target_steps"],
        use_entropy_gate=p["use_entropy_gate"],
    )
    try:
        for epoch in range(1, n.epochs + 1):
            target = series[0 if agg is not None else epoch - 1]
            strength = effective_kd_weight(
                epoch, p["kd_weight"], p["warmup_epochs"], p["ramp_epochs"]
            )

            def objective(idx, z, ce):
                sample_weight = (t.weight[t.y[idx]]
                                 if t.d in ("BNCI2014008", "BNCI2014009") else None)
                aux, maps = take(head, len(idx))
                if agg is None:
                    kd, _ = crit(target[idx], maps, compute_diagnostics=False, sample_weight=sample_weight)
                else:
                    maps = F.adaptive_avg_pool1d(maps, p["target_steps"])
                    aux = agg(maps)
                    kd = post_loss(target[idx], maps, teacher_agg, agg, p["temperature"], sample_weight=sample_weight)
                if p["aux_ce_weight"]:
                    ce = ce + p["aux_ce_weight"] * F.cross_entropy(aux, t.y[idx], weight=t.weight)
                return ce + strength * kd

            n.epoch(epoch, objective)
        head.eval()
        n.trace["head_sha256"] = fixed.state_hash(head)
        if agg is not None:
            agg.eval()
            n.trace["aggregate_sha256"] = fixed.state_hash(agg)

        def extra(b):
            aux, maps = take(head, b)
            return aux if agg is None else agg(F.adaptive_avg_pool1d(maps, p["target_steps"]))

        def pair(x):
            return tuple(z.cpu().numpy() for z in n.scores(x, extra))

        return pair(n.train), pair(n.test), pred
    finally:
        head.close()


def run(t):
    return evaluate(t, heads)


def as_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def array_sha(value):
    value = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(str(value.dtype).encode())
    h.update(str(value.shape).encode())
    h.update(value.tobytes())
    return h.hexdigest()


def fit_scale(main_cal, aux_cal):
    main = as_numpy(main_cal)
    aux = as_numpy(aux_cal)
    if main.ndim != 2 or main.shape != aux.shape or not main.size:
        raise ValueError("Expected matching nonempty [trials, classes] calibration logits")
    if not np.isfinite(main).all() or not np.isfinite(aux).all():
        raise ValueError("Nonfinite calibration logits")
    sm = float(main.std(dtype=np.float64))
    sa = float(aux.std(dtype=np.float64))
    if not np.isfinite(sm) or not np.isfinite(sa) or sm <= 1e-12 or sa <= 1e-12:
        raise ValueError("Degenerate calibration scale")
    scale = sm / sa
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid scale direction")
    return dict(
        main_std=sm,
        aux_std=sa,
        scale=scale,
        ddof=0,
        axis="all calibration trials and classes",
        n_trials=len(main),
        n_classes=main.shape[1],
        main_sha=array_sha(main),
        aux_sha=array_sha(aux),
    )


def fuse(main, aux, statistics, alpha=0.5):
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("Invalid alpha")
    main = as_numpy(main)
    aux = as_numpy(aux)
    scale = float(statistics["scale"])
    if main.ndim != 2 or main.shape != aux.shape or main.shape[1] != statistics["n_classes"]:
        raise ValueError("Invalid evaluation logits shape")
    if (
        not np.isfinite(main).all()
        or not np.isfinite(aux).all()
        or not np.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError("Invalid evaluation logits or scale")
    return (1 - alpha) * main + alpha * scale * aux


def evaluate(t, heads):
    cal, (main, aux), teacher_pred = heads(t)
    results = {t.names[0]: teacher_pred, "main": main, "aux": aux}
    if t.method == "wcc":
        mode = t.plan["fusion"]["mode"]
        if mode != "raw_equal":
            raise ValueError("unverified WCC readout")
        t.trace["fusion"] = {"mode": mode}
        return dict(results, fused=(main + aux) * 0.5)
    stats = fit_scale(*cal)
    a = t.p["original_alpha"]
    t.trace["fusion"] = dict(mode="scaled_equal", **stats)
    return dict(
        results,
        fused=fuse(main, aux, stats),
        original_raw=(1 - a) * main + a * aux,
        original_scaled=fuse(main, aux, stats, a),
    )
