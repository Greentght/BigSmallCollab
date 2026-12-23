"""WCC-P few-shot training using the shared native training and WCC teacher paths."""

import torch

from collab import wcc_p
from collab.all45_nocam_vs_kd import ensemble_scores, fold, take
from collab.direct_fc_kd import effective_kd_weight, student_objective
from collab.wcc_final_adfcnn import fold_branch_aligned_adfcnn
from .native_core import Native, fixed
from . import wcc


@torch.no_grad()
def folded_scores(n, head, main, aux):
    """Check the native folded classifier against the equal-weight readout."""
    head.eval()
    n.net.eval()
    if n.name == "adfcnn":
        merged = fold_branch_aligned_adfcnn(n.net, head, alpha=.5)
    else:
        merged = fold(n.net, head, n.name, "cam", alpha=.5)
    expected = ensemble_scores(main, aux, n.name, .5)
    actual = torch.cat([n.forward(merged, chunk) for chunk in n.test.split(n.batch)])
    error = float((actual - expected).abs().max())
    if error >= 1e-4 or not torch.equal(actual.argmax(1), expected.argmax(1)):
        raise ValueError(f"WCC-P folding mismatch: {error}")
    return actual, error


def run(t):
    p = t.p
    if t.plan["fusion"]["mode"] != "raw_equal" or p["aux_ce_weight"] != 0:
        raise ValueError("Unverified WCC-P readout or auxiliary supervision")
    # Only calibration rows enter CSP, scaling and LDA fitting.
    probabilities, folds, meta = wcc_p.crossfit_csp(t.split["x_cal_raw"], t.split["y_cal"], t.seed)
    t.trace["csp_oof"] = dict(
        fit_scope="calibration_trials_only", folds=meta,
        fold_sha256=fixed.array_sha(folds), probability_sha256=fixed.array_sha(probabilities),
    )
    prob = torch.as_tensor(probabilities, dtype=torch.float32, device=t.device)
    series, _, teacher_pred = wcc.teacher(t)
    n = Native(t, t.names[1])
    seed = t.seed + p["head_seed_offset"] + p["head_model_seed_offset"]
    head = wcc.receiver(n.net, n.name, "cam", t.classes, seed, n.train.shape[-1], p["target_steps"]).to(t.device)
    lr = n.cfg["lr"] * p["head_lr_mult"] * max(1.0, p["low_shot_lr_ref_trials"] / len(t.y))
    n.attach(head.parameters(), lr)
    try:
        for epoch in range(1, n.epochs + 1):
            weight = effective_kd_weight(epoch, p["kd_weight"], p["warmup_epochs"], p["ramp_epochs"])
            target = series[epoch - 1]

            def objective(idx, z, ce):
                _, maps = take(head, len(idx))
                kd = wcc_p.loss(target[idx], maps, t.y[idx], prob[idx],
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
