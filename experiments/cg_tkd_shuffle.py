"""CG-TKD temporal-window shuffle control.

For each calibration trial, teacher windows and their final P weights are paired
under one fixed no-fixed-point derangement. The implementation applies the
inverse permutation to student windows, which is algebraically identical and
keeps the original CG-TKD weight calculation untouched.
"""

from __future__ import annotations

import hashlib
import itertools
import json

import numpy as np
import torch

from collab import cg_tkd
from collab.temporal_heads import take
from . import tkd
from .cg_tkd import folded_scores
from .native_core import Native, fixed
from collab.temporal_schedule import effective_kd_weight, student_objective

ALGORITHM = "SHA256(seed + NUL + UID + NUL + C_shuffled), first 8 bytes big endian modulo 9 lexicographic derangements"


def trial_permutations(seed, uids):
    uids = [str(x) for x in uids]
    derangements = [
        perm for perm in itertools.permutations(range(4))
        if all(index != value for index, value in enumerate(perm))
    ]
    if len(derangements) != 9 or not uids or len(set(uids)) != len(uids):
        raise ValueError("Invalid shuffle UID set")
    rows = []
    for uid in uids:
        raw = f"{int(seed)}\0{uid}\0C_shuffled".encode("utf-8")
        index = int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") % len(derangements)
        rows.append(derangements[index])
    return np.asarray(rows, dtype=np.int64)


def inverse_shuffle_student(maps, permutation):
    """Move student windows by inv(p); equals moving teacher targets and P weights by p."""
    pooled = torch.nn.functional.adaptive_avg_pool1d(maps, 4)
    if permutation.shape != (len(pooled), 4):
        raise ValueError("Invalid per-trial temporal permutation batch")
    inverse = torch.argsort(permutation, dim=1)
    return pooled.gather(2, inverse[:, None, :].expand(-1, pooled.shape[1], -1))


def run(t):
    p = t.p
    if t.plan["fusion"]["mode"] != "raw_equal" or p["aux_ce_weight"] != 0:
        raise ValueError("Unverified CG-TKD readout or auxiliary supervision")
    uids = list(t.trace.get("calibration_uids", []))
    if len(uids) != len(t.y):
        raise ValueError("Calibration UIDs do not match training trial order")
    perms = trial_permutations(t.seed, uids)
    permutation_payload = dict(seed=t.seed, train_uids=uids, permutation=perms.tolist())
    permutation_sha = hashlib.sha256(
        json.dumps(permutation_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    t.trace["window_shuffle"] = dict(
        algorithm=ALGORITHM,
        semantic_operation="teacher targets and final CG-TKD weights use the same permutation; inverse student gather preserves the exact scalar objective",
        permutation=perms.tolist(),
        permutation_sha256=permutation_sha,
        train_uids_sha256=hashlib.sha256(
            json.dumps(uids, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        seed=t.seed,
    )
    permutation = torch.as_tensor(perms, dtype=torch.long, device=t.device)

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
                shuffled_maps = inverse_shuffle_student(maps, permutation[idx])
                kd = cg_tkd.loss(target[idx], shuffled_maps, t.y[idx], prob[idx],
                                temperature=p["temperature"], strength=p["csp_strength"])
                return student_objective(ce, kd, weight)

            n.epoch(epoch, objective)
        n.net.eval()
        head.eval()
        n.trace["head_sha256"] = fixed.state_hash(head)
        t.trace["shuffle_student_mapping_sha256"] = hashlib.sha256(
            np.asarray(np.argsort(perms, axis=1), dtype=np.int64).tobytes()
        ).hexdigest()
        main, aux = n.scores(n.test, lambda size: take(head, size)[0])
        fused, error = folded_scores(n, head, main, aux)
        t.trace["fusion"] = dict(mode="raw_equal", alpha=.5, folded_max_abs_error=error)
        return {t.names[0]: teacher_pred, "main": main, "aux": aux, "fused": fused}
    finally:
        head.close()
