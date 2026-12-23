"""CG-TKD few-shot training using the shared native training and TKD teacher paths."""

import torch

from collab import cg_tkd
from collab.temporal_heads import ensemble_scores, fold, take
from collab.temporal_schedule import effective_kd_weight, student_objective
from collab.temporal_adfcnn import fold_branch_aligned_adfcnn
from .native_core import Native, fixed
from . import tkd


@torch.no_grad()
def folded_scores(n, head, main, aux):
    """Check the native folded classifier against the equal-weight readout."""
    head.eval()
    n.net.eval()
    if n.name == "adfcnn":
        merged = fold_branch_aligned_adfcnn(n.net, head, alpha=.5)
    else:
        merged = fold(n.net, head, n.name, alpha=.5)
    expected = ensemble_scores(main, aux, n.name, .5)
    actual = torch.cat([n.forward(merged, chunk) for chunk in n.test.split(n.batch)])
    error = float((actual - expected).abs().max())
    if error >= 1e-4 or not torch.equal(actual.argmax(1), expected.argmax(1)):
        raise ValueError(f"CG-TKD folding mismatch: {error}")
    return actual, error


def run(t):
    p = t.p
    if t.plan["fusion"]["mode"] != "raw_equal" or p["aux_ce_weight"] != 0:
        raise ValueError("Unverified CG-TKD readout or auxiliary supervision")
    # Only calibration rows enter CSP, scaling and LDA fitting.
    probabilities, folds, meta = cg_tkd.crossfit_csp(t.split["x_cal_raw"], t.split["y_cal"], t.seed)
    t.trace["csp_oof"] = dict(
        fit_scope="calibration_trials_only", folds=meta,
        fold_sha256=fixed.array_sha(folds), probability_sha256=fixed.array_sha(probabilities),
    )
    prob = torch.as_tensor(probabilities, dtype=torch.float32, device=t.device)
    series, teacher_pred = tkd.teacher(t)
    n = Native(t, t.names[1])
    seed = t.seed + p["head_seed_offset"] + p["head_model_seed_offset"]
    head = tkd.receiver(n.net, n.name, "cam", t.classes, seed, n.train.shape[-1], p["target_steps"]).to(t.device)
    n.attach(head.parameters(), p["aux_head_lr"])
    try:
        for epoch in range(1, n.epochs + 1):
            weight = effective_kd_weight(epoch, p["kd_weight"], p["warmup_epochs"], p["ramp_epochs"])
            target = series[epoch - 1]

            def objective(idx, z, ce):
                _, maps = take(head, len(idx))
                kd = cg_tkd.loss(target[idx], maps, t.y[idx], prob[idx],
                                temperature=p["temperature"], strength=p["csp_strength"])
                return student_objective(ce, kd, weight)

            n.epoch(epoch, objective)
        n.net.eval()
        head.eval()
        n.trace["head_sha256"] = fixed.state_hash(head)
        main, aux = n.scores(n.test, lambda size: take(head, size)[0])
        fused, error = folded_scores(n, head, main, aux)
        t.trace["fusion"] = dict(mode="raw_equal", alpha=.5, folded_max_abs_error=error)
        return {t.names[0]: teacher_pred, "main": main, "aux": aux, "fused": fused}
    finally:
        head.close()
