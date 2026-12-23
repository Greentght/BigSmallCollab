"""Canonical experiment registry. No models, datasets or training imports."""

from __future__ import annotations

import copy
import difflib
import fcntl
import hashlib
import itertools
import json
import math
import os
import tempfile
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "configs/final"
MI = ("BNCI2014001", "BNCI2014001-4", "BNCI2014004", "BNCI2015001", "AlexMI")
ERP = ("BNCI2014008", "BNCI2014009", "Nakanishi2015")
TEACHERS = ("mirepnet", "cbramod", "neurogpt")
STUDENTS = ("ifnet", "eegnet", "adfcnn")
SINGLE = {"teacher_ft": TEACHERS, "student_ce": STUDENTS}
PAIR = tuple("_".join(p) for p in itertools.product(TEACHERS, STUDENTS))
NATIVE = "epochs batch_size optimizer_type lr weight_decay optimizer_eps optimizer_betas clip_grad_norm label_smoothing randomness"
WCC = "kd_weight warmup_epochs ramp_epochs temperature use_entropy_gate aux_ce_weight head_lr_mult head_seed_offset target_steps probe_lr probe_wd probe_clip probe_head_seed_offset low_shot_lr_ref_trials"
FIELDS = {
    "teacher_ft": NATIVE,
    "student_ce": NATIVE,
    "fusion_concat": "hidden dropout epochs lr weight_decay batch_size",
    "fusion_gate": "alpha beta",
    "kd_offline": "temperature lam_kd",
    "wcc_equal": WCC,
    "wcc_scaled_equal": WCC,
    "wcc_fixed": WCC + " folds alpha_grid",
    "wcc_dynamic": WCC + " folds",
    "wcc_linear_post": WCC + " original_alpha",
    "csp_transfer": "default_arm temperature csp_weight gate_epsilon alpha_max warmup_epochs ramp_epochs head_seed_offset",
}
# Keep the legacy method strings solely for the old CLI and numerical identity.
ALIASES = {
    "wcc_equal": "raw_equal",
    "wcc_scaled_equal": "scaled_equal",
    "wcc_fixed": "fixed",
    "wcc_dynamic": "dynamic",
}
MODES = {mode: alias for alias, mode in ALIASES.items()}
METHODS = tuple(m for m in FIELDS if m not in ALIASES) + ("wcc",)
CHOICES = METHODS + tuple(ALIASES)
FUSION_FIELDS = {
    "raw_equal": (),
    "scaled_equal": (),
    "fixed": ("folds", "alpha_grid"),
    "dynamic": ("folds",),
}


def select_method(method, fusion=None):
    if method in ALIASES:
        require(
            fusion is None or ALIASES[method] == fusion, "legacy method conflicts with --fusion"
        )
        return "wcc", ALIASES[method]
    require(
        fusion is None or (method == "wcc" and fusion in MODES), "--fusion is only valid for wcc"
    )
    return method, fusion


def expand_wcc(entry, mode):
    settings = entry["fusion"][mode]
    return dict(
        status=settings["status"],
        params={**entry["params"], **{q: settings[q] for q in FUSION_FIELDS[mode]}},
    )


def replace_wcc(entry, mode, params):
    # Break YAML alias sharing before editing a single dataset/pair.
    updated = copy.deepcopy(entry)
    shared = {k: params[k] for k in WCC.split()}
    if shared != entry["params"]:
        for branch in updated["fusion"].values():
            branch["status"] = "candidate"
    updated["params"] = shared
    updated["fusion"][mode] = dict(status="selected", **{k: params[k] for k in FUSION_FIELDS[mode]})
    return updated


STATES = ("selected", "configured", "candidate")


class UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    loader.flatten_mapping(node)
    out = {}
    for k, v in node.value:
        key = loader.construct_object(k, deep=deep)
        if key in out:
            raise ValueError(f"duplicate YAML key: {key}")
        out[key] = loader.construct_object(v, deep=deep)
    return out


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def read_yaml(path):
    return yaml.load(Path(path).read_text(), Loader=UniqueLoader)


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def fields(x, expected):
    require(
        isinstance(x, dict) and set(x) == set(expected),
        f"expected fields {sorted(expected)}, got {list(x) if isinstance(x, dict) else type(x)}",
    )


def numeric(x):
    return type(x) in (int, float) and math.isfinite(x)


def validate(method, ds, key, p):
    fields(p, FIELDS[method].split())
    for k, v in p.items():
        if k in (
            "default_arm",
            "optimizer_type",
            "optimizer_betas",
            "randomness",
            "alpha_grid",
            "use_entropy_gate",
        ):
            continue
        require(numeric(v) and v >= 0, f"invalid {k}")
        if k in (
            "epochs",
            "batch_size",
            "hidden",
            "folds",
            "warmup_epochs",
            "ramp_epochs",
            "target_steps",
            "head_seed_offset",
            "probe_head_seed_offset",
            "low_shot_lr_ref_trials",
        ):
            require(type(v) is int, f"expected integer {k}")
        if k in (
            "epochs",
            "batch_size",
            "hidden",
            "temperature",
            "optimizer_eps",
            "clip_grad_norm",
            "lr",
            "gate_epsilon",
            "probe_lr",
            "head_lr_mult",
            "probe_clip",
            "ramp_epochs",
        ):
            require(v > 0, k)
        if k in ("label_smoothing", "dropout"):
            require(v < 1, k)
    if method in SINGLE:
        require(p["optimizer_type"] in ("adam", "adamw"), "invalid optimizer")
        b = p["optimizer_betas"]
        require(
            isinstance(b, list) and len(b) == 2 and all(numeric(x) and 0 <= x < 1 for x in b),
            "invalid betas",
        )
        r = p["randomness"]
        impl = r.get("implementation") if isinstance(r, dict) else None
        shared = ["implementation", "model_seed_offset", "shuffle_seed_offset"]
        if impl == "legacy_pair_global_stream_v1":
            fields(r, shared + ["initialization_order", "dropout_stream"])
            names = [x.lower() for x in r["initialization_order"]]
            require(
                ds in MI
                and "_".join(names) in PAIR
                and key in names
                and r["dropout_stream"] == "shared_global_teacher_then_student"
                and r["model_seed_offset"] == 0,
                "invalid CE anchor",
            )
        else:
            fields(r, shared + ["model_dropout_seed_offset"])
            require(
                impl == "model_isolated_streams_v1" and r["model_dropout_seed_offset"] == 40001,
                "invalid isolated RNG",
            )
        require(r["shuffle_seed_offset"] == 100003, "invalid shuffle offset")
    if method.startswith("wcc_"):
        require(
            p["target_steps"] == 4 and type(p["use_entropy_gate"]) is bool, "invalid WCC options"
        )
        if method == "wcc_linear_post":
            require(
                0 <= p["original_alpha"] <= 1 and p["use_entropy_gate"], "invalid Linear settings"
            )
        if "folds" in p:
            require(p["folds"] >= 2, "need at least two calibration folds")
        if "alpha_grid" in p:
            a = p["alpha_grid"]
            require(
                isinstance(a, list)
                and len(a) > 1
                and all(numeric(x) and 0 <= x <= 1 for x in a)
                and sorted(set(a)) == a,
                "bad alpha grid",
            )
    if method == "csp_transfer":
        require(p["default_arm"] in tuple("ABCDEF"), "unknown CSP arm")


def validate_doc(method, doc):
    if method == "wcc":
        fields(doc, ["method", "entries", "fusion"])
        fields(doc["fusion"], ["mode"])
        require(doc["fusion"]["mode"] in MODES, "invalid default fusion.mode")
    else:
        fields(doc, ["method", "entries"])
    require(doc["method"] == method, "method mismatch")
    fields(doc["entries"], MI[:1] if method == "csp_transfer" else MI + ERP)
    for d, rows in doc["entries"].items():
        fields(rows, SINGLE.get(method, PAIR))
        for key, e in rows.items():
            if method == "wcc":
                fields(e, ["params", "fusion"])
                fields(e["params"], WCC.split())
                fields(e["fusion"], MODES)
                for mode, alias in MODES.items():
                    setting = e["fusion"][mode]
                    fields(setting, ("status", *FUSION_FIELDS[mode]))
                    require(setting["status"] in STATES, "invalid fusion status")
                    validate(alias, d, key, expand_wcc(e, mode)["params"])
                continue
            fields(e, ["status", "params"])
            require(e["status"] in STATES, "invalid status")
            try:
                validate(method, d, key, e["params"])
            except (TypeError, ValueError, AttributeError) as err:
                raise ValueError(f"{method}/{d}/{key}: {err}") from err


def protocol(d):
    require(d in MI + ERP, "unknown dataset")
    m = read_yaml(
        ROOT / "configs/protocols" / ("fewshot_fixed.yaml" if d in MI else "managed_erp.yaml")
    )
    facts = read_yaml(ROOT / f"configs/datasets/{d}.yaml")
    if d in ERP:
        spec = m["datasets"][d]
        require(
            spec["classes"] == facts["num_classes"]
            and spec["channels"] == facts["channels"]
            and spec["weighted_ce"] == (d != "Nakanishi2015"),
            "dataset protocol mismatch",
        )
        require(
            spec["fraction"] == dict(zip(ERP, [0.05, 0.1, 0.8]))[d]
            and spec["selected_session"] == (None if d == ERP[2] else "0train"),
            "unexpected ERP split",
        )
    else:
        require(
            m["calibration_fraction"] == 0.3
            and m["test_fraction"] == 0.7
            and m["cpu_threads"] == 1
            and m["dataloader_workers"] == 0,
            "unexpected MI protocol",
        )
    require(set(m["model_seed_offsets"]) == set(TEACHERS + STUDENTS), "check model seed mapping")
    require(
        m["seeds"] == [666, 667, 668]
        and m["shuffle_seed_offset"] == 100003
        and m["model_dropout_seed_offset"] == 40001,
        "unexpected seed protocol",
    )
    if d in MI:
        m["numerics"] = dict(cudnn_allow_tf32=True, matmul_allow_tf32=False)
    m.update(
        cpu_threads=1,
        dataloader_workers=0,
        scheduler="epoch_cosine",
        scheduler_update="epoch_end",
        warmup_epochs=0,
    )
    return dict(
        m,
        num_subjects=int(facts["num_subjects"]),
        classes=int(facts["num_classes"]),
        metric="accuracy" if d in MI else "balanced_accuracy",
    )


class Registry:
    def __init__(self, directory=FINAL):
        self.directory = Path(directory)
        self.docs = {}
        for method in METHODS:
            doc = read_yaml(self.directory / (method + ".yaml"))
            validate_doc(method, doc)
            self.docs[method] = doc
        self.protocols = {ds: protocol(ds) for ds in MI + ERP}
        for m in METHODS:
            for ds, entries in self.docs[m]["entries"].items():
                for key in entries:
                    self.resolve(m, ds, key)

    def entry(self, m, d, k, fusion=None):
        m, mode = select_method(m, fusion)
        try:
            row = self.docs[m]["entries"][d][k]
            if m == "wcc":
                return expand_wcc(row, mode or self.docs[m]["fusion"]["mode"])
            return row
        except KeyError as exc:
            raise ValueError(f"no configuration for {m}/{d}/{k}") from exc

    def resolve(self, m, d, k, arm=None, fusion=None):
        m, mode = select_method(m, fusion)
        if m == "wcc":
            mode = mode or self.docs[m]["fusion"]["mode"]
        item = self.entry(m, d, k, mode)
        params = copy.deepcopy(item["params"]) if m not in SINGLE else {}
        if arm is not None:
            require(m == "csp_transfer" and arm in tuple("ABCDEF"), "invalid arm")
            params["default_arm"] = arm
        protocol = self.protocols[d]
        native = {}
        statuses = {m: item["status"]}
        for name in k.split("_"):
            ref = "teacher_ft" if name in TEACHERS else "student_ce"
            base = self.entry(ref, d, name)
            native[name] = base["params"]
            statuses[ref] = base["status"]
            rng = native[name]["randomness"]
            if rng["implementation"] == "model_isolated_streams_v1":
                require(
                    rng["model_seed_offset"] == protocol["model_seed_offsets"][name],
                    "incorrect seed offset",
                )
        if m == "wcc_linear_post" and d in MI:
            protocol = dict(
                protocol, numerics=dict(cudnn_allow_tf32=False, matmul_allow_tf32=False)
            )
        if m in ("wcc", "csp_transfer"):
            require(
                len({c["epochs"] for c in native.values()}) == 1,
                "aligned training requires equal epoch counts",
            )
        resolved = dict(method=m, dataset=d, key=k, native=native, params=params, protocol=protocol)
        # Hash using the historical mode name, so all old identity checks still work.
        identity = dict(resolved, method=MODES[mode]) if mode else resolved
        if mode:
            resolved["fusion"] = {"mode": mode}
        return dict(
            resolved,
            statuses=statuses,
            candidate="candidate" in statuses.values(),
            config_sha256=digest(identity),
        )

    def plan(self, m, d, k, subject, seed, arm=None, fusion=None):
        row = self.resolve(m, d, k, arm, fusion)
        require(subject in range(1, row["protocol"]["num_subjects"] + 1), "subject is 1-based")
        require(seed in row["protocol"]["seeds"], "invalid seed")
        return dict(row, subject=subject, seed=seed)


def promote(directory, history, m, d, k, params, expected, apply=False, fusion=None):
    """Optimistic concurrency check plus serialized atomic, single-entry promotion."""
    directory = Path(directory)
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        reg = Registry(directory)
        m, mode = select_method(m, fusion)
        current = reg.resolve(m, d, k, fusion=mode)
        require(expected == current["config_sha256"], "stale plan, inspect current configuration")
        path = directory / (m + ".yaml")
        doc = reg.docs[m]
        old = doc["entries"][d][k]
        if m == "wcc":
            mode = current["fusion"]["mode"]
            validate(MODES[mode], d, k, params)
            new = replace_wcc(old, mode, params)
        else:
            new = dict(status="selected", params=params)
        doc["entries"][d][k] = new
        validate_doc(m, doc)
        for other in METHODS:
            for key in reg.docs[other]["entries"].get(d, {}):
                reg.resolve(other, d, key)

        def display(obj):
            return yaml.safe_dump(obj, sort_keys=True).splitlines(True)

        diff = "".join(
            difflib.unified_diff(display(old), display(new), fromfile="current", tofile="selected")
        )
        if apply and diff:
            history = Path(history)
            history.mkdir(parents=True, exist_ok=True)
            backup = history / f"{time.time_ns()}-{m}-{d}-{k}.yaml"
            with backup.open("xb") as f:
                f.write(path.read_bytes())
                f.flush()
                os.fsync(f.fileno())
            with tempfile.NamedTemporaryFile("w", dir=directory, delete=False) as f:
                tmp = Path(f.name)
                f.write("# Use promote to replace just one method / dataset / key.\n")
                yaml.safe_dump(doc, f, sort_keys=False, width=105)
                f.flush()
                os.fsync(f.fileno())
            try:
                require(read_yaml(tmp) == doc, "roundtrip failed")
                tmp.chmod(path.stat().st_mode & 0o777)
                os.replace(tmp, path)
                os.fsync(fd)
            finally:
                tmp.unlink(missing_ok=True)
        return diff
    finally:
        os.close(fd)
