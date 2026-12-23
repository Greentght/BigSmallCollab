"""K×T transfer and the single post-Linear whole-trial KL control."""

import torch
from torch.nn import functional as F

from collab.all45_nocam_vs_kd import take
from collab.direct_fc_kd import effective_kd_weight
from collab.managed_readout import Aggregate, post_loss
from collab.unified_pack4_probe import UnifiedPack4TeacherProbe
from collab.window_class_cam_kd import WindowClassCAMKDLoss
from experiments.bidir.run_wcc_final import receiver

from .config import MI
from .native_core import Native, cosine, fixed
from .readouts import evaluate


def make_probe(t, n):
    p = t.p
    seed = t.seed + p["probe_head_seed_offset"] + t.protocol["model_seed_offsets"][n.name]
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
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=p["probe_wd"])
    opt.param_groups[0]["base_lr"] = lr
    n.trace["probe_lr"] = lr
    series = []
    try:
        for epoch in range(1, n.epochs + 1):
            targets = torch.empty(len(t.y), t.classes, 4, device=t.device)

            def objective(idx, z, ce):
                pooled, maps = probe.take(len(idx))
                maps = F.adaptive_avg_pool1d(maps, 4)
                targets[idx] = maps.detach()
                # UnifiedPack4 captures detached teacher features.
                opt.zero_grad(set_to_none=True)
                logits = pooled if agg is None else agg(maps)
                F.cross_entropy(logits, t.y[idx], weight=t.weight).backward()
                torch.nn.utils.clip_grad_norm_(params, p["probe_clip"], error_if_nonfinite=True)
                opt.step()
                return ce

            n.epoch(epoch, objective)
            cosine(opt, epoch, n.epochs)
            if agg is None:
                series.append(targets)
        if agg is not None:
            probe.eval()
            agg.eval().requires_grad_(False)
            _, final = n.scores(n.train, lambda b: F.adaptive_avg_pool1d(probe.take(b)[1], 4))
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
    seed = t.seed + p["head_seed_offset"] + t.protocol["model_seed_offsets"][n.name]
    head = receiver(n.net, n.name, "cam", t.classes, seed, n.train.shape[-1], p["target_steps"]).to(
        t.device
    )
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
                aux, maps = take(head, len(idx))
                if agg is None:
                    kd, _ = crit(target[idx], maps, compute_diagnostics=False)
                else:
                    maps = F.adaptive_avg_pool1d(maps, 4)
                    aux = agg(maps)
                    kd = post_loss(target[idx], maps, teacher_agg, agg, p["temperature"])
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
            return aux if agg is None else agg(F.adaptive_avg_pool1d(maps, 4))

        def pair(x):
            return tuple(z.cpu().numpy() for z in n.scores(x, extra))

        return pair(n.train), pair(n.test), pred
    finally:
        head.close()


def run(t):
    return evaluate(t, heads)
