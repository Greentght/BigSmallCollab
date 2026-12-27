"""Offline logit KD against the frozen ten-epoch teacher export."""
from __future__ import annotations

import copy
import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .baselines import kl
from .mi import uid_hash, state_hash
from .native_core import Native
from .records import ARTIFACTS, REPORTS
from .registry import digest, file_sha, require, TEACHERS
from .optimization import make_optimizer


def validate_reference(recorded, plan, name):
    """Compare the archived MI CE recipe without altering its original identity."""
    old = copy.deepcopy(recorded)
    recorded_hash = old.pop("config_sha256")
    old.pop("source")
    require(
        recorded_hash == digest(old)
        and old["method"] == ("teacher_ft" if name in TEACHERS else "student_ce")
        and old["dataset"] == plan["dataset"]
        and old["key"] == name,
        "wrong CE source recipe",
    )
    prev = old["native"][name]
    cfg = copy.deepcopy(plan["native"][name])
    protocol = old["protocol"]
    schedule = cfg.pop("lr_schedule")
    require(
        schedule
        == dict(
            type=protocol.pop("scheduler"),
            update=protocol.pop("scheduler_update"),
            warmup_epochs=protocol.pop("warmup_epochs"),
            min_lr=0.0,
        ),
        "CE scheduler changed",
    )
    require(cfg.pop("weighted_ce") is False, "MI CE weights changed")
    # Previously supplied by the model definition, now covered by the verified
    # native recipe. The archived CE file cannot itself verify head dropout.
    cfg.pop("head_dropout", None)
    rng = cfg["randomness"]
    rng.pop("anchor_head_dropout", None)
    offsets = protocol.pop("model_seed_offsets")
    isolated = protocol.pop("randomness")
    dropout = protocol.pop("model_dropout_seed_offset")
    require(rng["shuffle_seed_offset"] == protocol.pop("shuffle_seed_offset"), "shuffle changed")
    if rng["implementation"] == isolated:
        require(
            rng["model_seed_offset"] == offsets[name]
            and rng["model_dropout_seed_offset"] == dropout,
            "isolated RNG changed",
        )
    protocol.pop("auxiliary_head_seed_offset")
    require(cfg == prev and protocol == plan["protocol"], "native CE or split changed")


@lru_cache(maxsize=1)
def baseline_index():
    folder = REPORTS / "mi_baselines_10_100_v1"
    path = folder / "folds.csv"
    checks = {
        f: h for h, f in (v.split() for v in (folder / "SHA256SUMS").read_text().splitlines())
    }
    require(file_sha(path) == checks[path.name], "baseline index hash mismatch")
    with path.open() as f:
        rows = list(csv.DictReader(f))
    recipes = json.loads((folder / "recipes.json").read_text())
    require(file_sha(folder / "recipes.json") == checks["recipes.json"], "recipe hash mismatch")
    # Only the frozen export index belongs here. Check compatibility against the
    # consuming pair at the point of use, never against the live CE defaults.
    out = {}
    for r in rows:
        if r["method"] not in ("teacher_ft", "student_ce"):
            continue
        d, m = r["dataset"], r["model"]
        key = (d, m, int(r["subject"]), int(r["seed"]))
        p = recipes[f"{r['method']}/{d}/{m}"]
        require(
            key not in out and p["config_sha256"] == r["config_sha256"], "duplicate or unbound CE"
        )
        out[key] = (r, p)
    require(len(out) == 846, "MI baseline coverage")
    return out


def load_arrays(path, expected_hash):
    require(file_sha(path) == expected_hash, f"Invalid artifact: {path}")
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


def match(task, name):
    p = task.plan
    require(
        p["protocol"]["split"] != "ordered_per_class_subject_30_70",
        "Ordered 5001 offline KD requires a matched teacher export; the frozen historical CE index uses the legacy split",
    )
    r, recipe = baseline_index()[task.d, name, p["subject"], task.seed]
    validate_reference(recipe, p, name)
    require(int(r["epochs"]) == (10 if name in TEACHERS else 100), "wrong CE budget")
    require(task.trace["source"] == r["source_manifest_sha256"], "source mismatch")
    for part, ids in (("train", "calibration_uids"), ("test", "test_uids")):
        require(uid_hash(task.trace[ids]) == r[part + "_uid_sha256"], "trial order mismatch")
    require(digest(task.split["y_test"].reshape(-1).tolist()) == r["label_sha"], "label mismatch")
    return r


def aligned(task, a):
    for side, tag, ids in (("train", "cal", "calibration_uids"), ("test", "test", "test_uids")):
        u = a.get(side + "_uids", a.get(side + "_uid"))
        require(u.tolist() == task.trace[ids], "export trial order mismatch")
        y = a[side + "_y"].reshape(-1)
        require(np.array_equal(y, task.split["y_" + tag].reshape(-1)), "export labels mismatch")
        h, z = a[side + "_h"], a[side + "_logits"]
        require(
            h.ndim == 2
            and len(h) == len(y)
            and z.shape == (len(y), task.classes)
            and np.isfinite(h).all()
            and np.isfinite(z).all(),
            "invalid features or logits",
        )
    return {k: a[k] for k in ("train_h", "test_h", "train_logits", "test_logits")}


def teacher_export(task, name):
    r = match(task, name)
    folder = Path(r["source"]).parent
    require(folder == ARTIFACTS / "runs" / r["run_id"], "unknown teacher path")
    a = aligned(task, load_arrays(folder / "ce_features.npz", r["export_sha256"]))
    return a, dict(
        run_id=r["run_id"], config_sha256=r["config_sha256"], export_sha256=r["export_sha256"]
    )

def fresh(base):
    """Clone a native initialization and its exact batch/dropout stream."""
    native = copy.copy(base)
    native.net = copy.deepcopy(base.net)
    native.stream = copy.deepcopy(base.stream)
    native.trace = copy.deepcopy(base.trace)
    native.generator = torch.Generator().set_state(base.generator.get_state())
    native.order_hash = base.order_hash.copy()
    native.opt = make_optimizer(
        native.net.parameters(),
        native.cfg,
        lr=native.cfg["lr"],
        weight_decay=native.cfg["weight_decay"],
        named_parameters=native.net.named_parameters(),
    )
    require(
        not base.opt.state and state_hash(native.net) == native.trace["initial_model_sha256"],
        "student was already updated",
    )
    return native


def fit_student(base, teacher_logits, params):
    native = fresh(base)
    target = torch.as_tensor(teacher_logits, device=native.t.device).detach()

    def objective(indices, logits, ce):
        return ce + params["lam_kd"] * kl(
            logits, target[indices], params["temperature"]
        ).mean()

    for epoch in range(1, native.epochs + 1):
        native.epoch(epoch, objective)
    return native.scores(native.test)[0], native.trace


def check_runtime(parameters):
    import scipy

    actual = dict(
        numpy=np.__version__,
        scipy=scipy.__version__,
        torch=str(torch.__version__),
        cudnn=torch.backends.cudnn.version(),
    )
    require(
        actual == parameters["runtime"],
        f"MI offline controls require {parameters['runtime']}, got {actual}",
    )
    return actual


def run(task):
    task.trace["runtime"] = check_runtime(task.p)
    teacher, student = task.names
    targets, reference = teacher_export(task, teacher)
    task.trace["teacher"] = reference
    predictions, details = fit_student(
        Native(task, student), targets["train_logits"], task.p
    )
    task.trace["models"][student] = details
    return {task.method: predictions}
