"""Frozen 10-epoch MI teachers, native 100-epoch students and offline controls."""

import copy
import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .baselines import kl
from .mi import uid_hash, array_sha, state_hash, initialization_rng
from .native_core import Features, Native
from .records import ARTIFACTS, REPORTS
from .registry import digest, file_sha, require, TEACHERS
from .optimization import make_optimizer, end_epoch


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


def group_export(task, name, method):
    """A requested group can never fall back to the legacy CE index or caches."""
    p, group = task.plan, task.trace["fresh_group"]
    run_id = f"{group}.{method}"
    folder = ARTIFACTS / "runs" / run_id
    done = json.loads((folder / "completed.json").read_text())
    trace = json.loads((folder / "trace.json").read_text())
    # Compare the actual producer's saved plan with the required local role.
    # Re-resolving a live CE file here would tie this experiment to another method.
    exported = json.loads((folder / "plan.json").read_text())
    expected = dict(
        method=method,
        dataset=task.d,
        key=name,
        native={name: p["native"][name]},
        params={},
        protocol=p["protocol"],
    )
    signature = digest(expected)
    expected.update(config_sha256=signature, subject=p["subject"], seed=task.seed)
    require(
        done["run_id"] == run_id
        and trace["fresh_group"] == group
        and bool(task.trace.get("source_code"))
        and trace.get("source_code") == task.trace["source_code"]
        and done["config_sha256"] == signature
        and digest({k: exported.get(k) for k in expected}) == digest(expected)
        and set(exported) == set(expected) | {"source", "source_config_sha256"},
        "fresh CE plan or source mismatch",
    )
    require(
        all(
            trace[k] == task.trace[k] for k in ("source", "arrays", "calibration_uids", "test_uids")
        )
        and done["data_sha256"] == digest(task.trace["arrays"]),
        "fresh CE split mismatch",
    )
    path = folder / "ce_features.npz"
    sha = trace["ce_export_sha256"]
    if task.method == "kd_offline":
        # KD has no reason to open the test arrays or a CE student's output.
        require(method == "teacher_ft" and file_sha(path) == sha, "invalid fresh KD teacher")
        with np.load(path, allow_pickle=False) as data:
            y = task.split["y_cal"].reshape(-1)
            logits = data["train_logits"]
            require(
                data["train_uids"].tolist() == task.trace["calibration_uids"]
                and np.array_equal(data["train_y"].reshape(-1), y)
                and logits.shape == (len(y), task.classes)
                and np.isfinite(logits).all(),
                "fresh KD targets do not match calibration data",
            )
        arrays = {"train_logits": logits}
    else:
        arrays = aligned(task, load_arrays(path, sha))
    return arrays, dict(run_id=run_id, config_sha256=done["config_sha256"], export_sha256=sha)


def teacher_export(task, name):
    r = match(task, name)
    folder = Path(r["source"]).parent
    require(folder == ARTIFACTS / "runs" / r["run_id"], "unknown teacher path")
    a = aligned(task, load_arrays(folder / "ce_features.npz", r["export_sha256"]))
    return a, dict(
        run_id=r["run_id"], config_sha256=r["config_sha256"], export_sha256=r["export_sha256"]
    )


def fresh(base):
    """Start with the exact native initialization, batch order and dropout counters."""
    n = copy.copy(base)
    n.net = copy.deepcopy(base.net)
    n.stream = copy.deepcopy(base.stream)
    n.trace = copy.deepcopy(base.trace)
    n.generator = torch.Generator().set_state(base.generator.get_state())
    n.order_hash = base.order_hash.copy()
    n.opt = make_optimizer(
        n.net.parameters(), n.cfg, lr=n.cfg["lr"], weight_decay=n.cfg["weight_decay"]
    )
    require(
        not base.opt.state and state_hash(n.net) == n.trace["initial_model_sha256"],
        "student was already updated",
    )
    return n


def fit_student(base, teacher_logits=None, params=None):
    n = fresh(base)
    obj = None
    if teacher_logits is not None:
        target = torch.as_tensor(teacher_logits, device=n.t.device).detach()

        def obj(idx, z, ce):
            return ce + params["lam_kd"] * kl(z, target[idx], params["temperature"]).mean()

    for ep in range(1, n.epochs + 1):
        n.epoch(ep, obj)
    if teacher_logits is not None:
        return n.scores(n.test)[0], n.trace
    capture = Features(n)
    try:
        a = {}
        for tag, x in (("train", n.train), ("test", n.test)):
            z, h = n.scores(x, capture.take)
            a[tag + "_h"] = h.cpu().numpy()
            a[tag + "_logits"] = z.cpu().numpy()
    finally:
        capture.close()
    return a, n.trace


def student_export(task, name, base=None):
    r = match(task, name)
    evidence = dict(config_sha256=r["config_sha256"], predictions_sha256=r["predictions_sha256"])
    if task.d == "BNCI2014001" and name != "ifnet":
        path = (
            ARTIFACTS
            / "bidir/mi001_csp_probe_43_101_v1/features"
            / f"s{task.plan['subject']}_seed{task.seed}"
            / (name + ".npz")
        )
        meta = json.loads(path.with_suffix(".json").read_text())
        ref = meta["identity"]["reference"]
        require(
            meta["epochs"] == 100
            and ref["predictions_sha256"] == r["predictions_sha256"]
            and ref["parameter_sha256"] == r["params_sha256"],
            "unmatched feature cache",
        )
        a = aligned(task, load_arrays(path, meta["feature_sha256"]))
        evidence.update(source="reused", feature_sha256=meta["feature_sha256"])
    else:
        if base is None:
            base = Native(task, name)
        a, trace = fit_student(base)
        evidence.update(source="replayed", trace=trace)
    pp = Path(r["source"]).parent / "predictions.npz"
    old = load_arrays(pp, r["predictions_sha256"])
    require(
        old["uids"].tolist() == task.trace["test_uids"]
        and np.array_equal(old["y"].reshape(-1), task.split["y_test"].reshape(-1)),
        "CE reference trial mismatch",
    )
    diff = int((old["small"].reshape(-1) != a["test_logits"].argmax(1)).sum())
    require(
        diff == 0,
        f"CE prediction mismatch {task.d} {task.plan['subject']} {task.seed} {name}: {diff}",
    )
    evidence.update(mismatches=diff, arrays={k: array_sha(v) for k, v in a.items()})
    return a, evidence


def gate(big, small, train_y, p):
    def side(a, temp):
        z = a["test_logits"] / temp
        exp = np.exp(z - z.max(1, keepdims=True))
        prob = exp / exp.sum(1, keepdims=True)
        acc = (a["train_logits"].argmax(1) == train_y).mean()
        weight = (
            np.maximum(prob.max(1), p["eps"]) ** p["alpha"] * max(float(acc), p["eps"]) ** p["beta"]
        )
        return prob, weight

    b, wb = side(big, p["big_temperature"])
    s, ws = side(small, p["small_temperature"])
    w = np.divide(wb, wb + ws, out=np.full_like(wb, 0.5), where=wb + ws > p["eps"])[:, None]
    return torch.from_numpy((w * b + (1 - w) * s).astype(np.float32)), dict(
        mean_teacher_weight=float(w.mean())
    )


def concat(big, small, y, classes, device, seed, p):
    def combine(tag):
        return np.concatenate([a[tag + "_h"] for a in (big, small)], axis=1).astype(np.float32)

    x = combine("train")
    mu, sigma = x.mean(0), x.std(0)
    sigma = np.where(sigma < p["eps"], 1.0, sigma)
    train = torch.from_numpy((x - mu) / sigma).to(device)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(train, y),
        batch_size=p["batch_size"],
        shuffle=True,
        generator=gen,
        num_workers=0,
    )
    with initialization_rng(seed, device):
        net = nn.Sequential(
            nn.Linear(x.shape[1], p["hidden"]),
            nn.ReLU(inplace=True),
            nn.Dropout(p["dropout"]),
            nn.Linear(p["hidden"], classes),
        ).to(device)
        initial = state_hash(net)
        opt = make_optimizer(net.parameters(), p, lr=p["lr"], weight_decay=p["weight_decay"])
        for epoch in range(1, p["epochs"] + 1):
            for xb, yb in loader:
                opt.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(net(xb), yb)
                loss.backward()
                opt.step()
            end_epoch(opt, p["lr_schedule"], epoch, p["epochs"])
        net.eval()
        with torch.no_grad():
            output = net(torch.from_numpy((combine("test") - mu) / sigma).to(device))
        return output, dict(
            initial_model_sha256=initial,
            final_sha256=state_hash(net),
            mean_sha256=array_sha(mu),
            std_sha256=array_sha(sigma),
            dim=x.shape[1],
        )


def check_runtime(p):
    import scipy

    actual = dict(
        numpy=np.__version__,
        scipy=scipy.__version__,
        torch=str(torch.__version__),
        cudnn=torch.backends.cudnn.version(),
    )
    require(actual == p["runtime"], f"MI offline controls require {p['runtime']}, got {actual}")
    return actual


def run(t):
    t.trace["runtime"] = check_runtime(t.p)
    teacher, student = t.names
    grouped = "fresh_group" in t.trace
    big, ref = group_export(t, teacher, "teacher_ft") if grouped else teacher_export(t, teacher)
    t.trace["teacher"] = ref
    if t.method == "kd_offline":
        # KD trains the student's own local recipe. It consumes no student CE export.
        out, details = fit_student(Native(t, student), big["train_logits"], t.p)
        t.trace["models"][student] = details
    else:
        small, ref = (
            group_export(t, student, "student_ce") if grouped else student_export(t, student)
        )
        t.trace["student"] = ref
        if t.method == "fusion_concat":
            out, details = concat(big, small, t.y, t.classes, t.device, t.seed, t.p)
        else:
            require(t.method == "fusion_gate", "unsupported offline control")
            out, details = gate(big, small, t.split["y_cal"].reshape(-1), t.p)
        t.trace["fusion"] = details
    return {t.method: out}
