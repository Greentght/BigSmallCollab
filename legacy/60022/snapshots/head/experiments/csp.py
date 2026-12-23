"""MI-001, arms A-F. Every donor snapshot precedes both native updates."""

import torch
from torch.nn import functional as F

from collab import csp
from collab.direct_fc_kd import effective_kd_weight

from .baselines import kl
from .native_core import Features, Native, fixed
from .registry import STUDENTS, TEACHERS


def weights(q, donor, baseline, eps):
    return ((q - donor) / (q + donor + eps)).clamp(0, 1) * (torch.minimum(q, donor) < baseline)


def run(t):
    p = t.p
    arm = p["default_arm"]
    if arm == "A":
        from .baselines import run as plain

        return plain(t)
    x = t.split["x_cal_raw"]
    state = csp.fit_csp(x, t.split["y_cal"])
    target = torch.as_tensor(csp.transform_csp(state, x), dtype=torch.float32, device=t.device)
    t.trace["csp_target_sha256"] = fixed.array_sha(target.cpu().numpy())
    nets = [Native(t, name) for name in t.names]
    capture = [Features(n) for n in nets]
    heads = []
    try:
        for n, f in zip(nets, capture):
            _, features = n.scores(n.train[: min(n.batch, len(n.train))], f.take)
            seed = (
                t.seed
                + p["head_seed_offset"]
                + (TEACHERS + STUDENTS).index(n.name) * p["head_seed_stride"]
            )
            head = csp.make_csp_head(features.shape[1], seed, t.device)
            n.attach(head.parameters(), n.cfg["lr"] * p["head_lr_mult"])
            heads.append(head)
        for ep in range(1, nets[0].epochs + 1):
            alpha = effective_kd_weight(ep, p["alpha_max"], p["warmup_epochs"], p["ramp_epochs"])
            snapshots = [
                n.scores(n.train, lambda size: h(f.take(size)))
                for n, h, f in zip(nets, heads, capture)
            ]
            quality = [csp._quality(*snap, target, t.y) for snap in snapshots]
            for i, n in enumerate(nets):
                q, baseline = quality[i]
                scale = (
                    weights(q, quality[1 - i][0], baseline, p["gate_epsilon"])
                    if arm == "F"
                    else torch.ones_like(q)
                )
                donor, dcsp = snapshots[1 - i]

                def objective(idx, z, ce):
                    out = heads[i](capture[i].take(len(idx)))
                    loss = ce + p["csp_weight"] * F.mse_loss(out, target[idx])
                    if arm not in ("E", "F", "D" if i == 0 else "C"):
                        return loss
                    divergence = kl(z, donor[idx], p["temperature"])
                    mse = (out - dcsp[idx]).square().reshape(-1, 2, 4).mean(2)
                    return loss + alpha * (
                        (scale[idx, 0] * divergence).mean()
                        + p["csp_weight"] * (scale[idx, 1:] * mse).mean()
                    )

                n.epoch(ep, objective)
    finally:
        for f in capture:
            f.close()
    return {n.name: n.scores(n.test)[0] for n in nets}
