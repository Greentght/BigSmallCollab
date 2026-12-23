"""Single model baselines, offline KL and frozen-feature fusion."""

import torch
from torch.nn import functional as F

from collab import fusion

from .config import MI
from .native_core import Features, Native


def kl(student, teacher, temp):
    return (
        F.kl_div(
            (student / temp).log_softmax(1), (teacher.detach() / temp).softmax(1), reduction="none"
        ).sum(1)
        * temp**2
    )


def run(t):
    results = {}
    target = None
    for name in t.names:
        n = Native(t, name)

        def objective(idx, z, ce):
            return ce + t.p["lam_kd"] * kl(z, target[idx], t.p["temperature"]).mean()

        for ep in range(1, n.epochs + 1):
            n.epoch(ep, objective if target is not None else None)
        if t.method == "kd_offline" and name == t.names[0]:
            target = n.scores(n.train)[0]
        if t.method.startswith("fusion_"):
            capture = Features(n) if t.method == "fusion_concat" and t.d not in MI else None
            try:
                getter = (
                    (capture.take if capture else n.native_features)
                    if t.method == "fusion_concat"
                    else None
                )
                a, b = [n.scores(x, getter) for x in (n.train, n.test)]
            finally:
                if capture:
                    capture.close()
            results[name] = (a[-1].cpu().numpy(), b[-1].cpu().numpy(), b[0])
        else:
            results[name] = n.scores(n.test)[0]
        del n
    if not t.method.startswith("fusion_"):
        return results
    u, v = results.values()
    args = (u[0], v[0], t.y.cpu().numpy(), u[1], v[1])
    if t.method == "fusion_concat":
        pred, info = fusion.train_concat_mlp(
            *args, t.classes, seed=t.seed, device=t.device, class_weight=t.weight, **t.p
        )
    else:
        pred, info = fusion.gate_conf_acc(*args, **t.p)
    t.trace["fusion"] = info
    return {**{k: v[2] for k, v in results.items()}, "fusion": torch.as_tensor(pred)}
