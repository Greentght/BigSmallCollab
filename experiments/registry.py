"""Load only the recipes explicitly recorded in the verified run index."""

from __future__ import annotations

import copy
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "configs/final"
MI = ("BNCI2014001", "BNCI2014001-4", "BNCI2014004", "BNCI2015001", "AlexMI")
TEACHERS = ("mirepnet", "cbramod", "neurogpt")
STUDENTS = ("ifnet", "eegnet", "adfcnn")
SINGLE = {"teacher_ce_100": TEACHERS, "student_ce": STUDENTS}
PAIR = {t + "_" + s for t in TEACHERS for s in STUDENTS}
NATIVE = "epochs batch_size optimizer_type lr weight_decay optimizer_eps optimizer_betas clip_grad_norm label_smoothing randomness lr_schedule weighted_ce"
TEMPORAL = "kd_weight warmup_epochs ramp_epochs temperature use_entropy_gate aux_ce_weight aux_head_lr head_seed_offset target_steps probe_lr probe_wd probe_clip probe_head_seed_offset probe_optimizer probe_lr_schedule head_model_seed_offset"
OFFLINE = ("kd_offline",)
FIELDS = {
    "kd_offline": "runtime temperature lam_kd",
    "teacher_ce_100": NATIVE,
    "student_ce": NATIVE,
    "tkd": TEMPORAL,
    "cg_tkd": TEMPORAL + " csp_strength",
    # Historical IDs remain selectable for old plans and queued jobs.
    "wcc": TEMPORAL,
    "wcc_p": TEMPORAL + " csp_strength",
}
METHODS = ("kd_offline", "teacher_ce_100", "student_ce", "tkd", "cg_tkd")
LEGACY_METHODS = ("wcc", "wcc_p")
ALL_METHODS = METHODS + LEGACY_METHODS + ("cg-tkd",)
TEMPORAL_METHODS = ("tkd", "cg_tkd", "wcc", "wcc_p")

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
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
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


def validate_optimizer(p):
    require(p["optimizer_type"] in ("adam", "adamw"), "invalid optimizer")
    require(
        numeric(p["optimizer_eps"]) and p["optimizer_eps"] > 0,
        "invalid optimizer epsilon",
    )
    b = p["optimizer_betas"]
    require(
        isinstance(b, list) and len(b) == 2 and all(numeric(x) and 0 <= x < 1 for x in b),
        "invalid betas",
    )


def validate_schedule(schedule, kind):
    # Reject unsupported behavior, including a silent change to warmup or update timing.
    if kind == "epoch_cosine":
        fields(schedule, ["type", "update", "warmup_epochs", "min_lr"])
        require(
            schedule["update"] == "epoch_end"
            and type(schedule["warmup_epochs"]) is int
            and schedule["warmup_epochs"] == 0
            and numeric(schedule["min_lr"])
            and schedule["min_lr"] == 0,
            "unsupported cosine schedule",
        )
    elif kind == "constant":
        fields(schedule, ["type", "update"])
        require(schedule["update"] == "none", "constant schedule takes no updates")
    else:
        fields(schedule, ["type"])
    require(schedule["type"] == kind, f"expected LR schedule {kind}")


def validate(method, ds, key, p):
    is_native = method in SINGLE or method == "native"
    expected = NATIVE.split() if is_native else FIELDS[method].split()
    if is_native and key in ("neurogpt", "cbramod"):
        expected.append("head_dropout")
    fields(p, expected)
    for k, v in p.items():
        if k in (
            "runtime",
            "lr_schedule",
            "probe_lr_schedule",
            "probe_optimizer",
            "weighted_ce",
            "optimizer_type",
            "optimizer_betas",
            "randomness",
            "use_entropy_gate",
        ):
            continue
        require(numeric(v) and v >= 0, f"invalid {k}")
        if k in (
            "epochs",
            "batch_size",
            "warmup_epochs",
            "ramp_epochs",
            "target_steps",
            "head_seed_offset",
            "head_model_seed_offset",
            "probe_head_seed_offset",
        ):
            require(type(v) is int, f"expected integer {k}")
        if k in (
            "epochs",
            "batch_size",
            "temperature",
            "optimizer_eps",
            "clip_grad_norm",
            "lr",
            "probe_lr",
            "aux_head_lr",
            "probe_clip",
            "ramp_epochs",
        ):
            require(v > 0, k)
        if k == "label_smoothing":
            require(v < 1, k)
    if method == "kd_offline":
        require(ds in MI, "offline controls require an MI task")
        env = p["runtime"]
        fields(env, ["numpy", "scipy", "torch", "cudnn"])
        require(
            all(type(env[k]) is str and env[k] for k in ("numpy", "scipy", "torch"))
            and type(env["cudnn"]) is int
            and env["cudnn"] > 0,
            "invalid runtime versions",
        )
        require(p["lam_kd"] > 0, "invalid KD weight")
    if method == "teacher_ce_100":
        require(ds in MI and p["epochs"] == 100, "MI CE control requires 100 epochs")
    if is_native:
        validate_optimizer(p)
        validate_schedule(p["lr_schedule"], "epoch_cosine")
        require(p["weighted_ce"] is False, "CE weighting mismatch")
        if "head_dropout" in p:
            require(p["head_dropout"] < 1, "invalid head dropout")
        r = p["randomness"]
        impl = r.get("implementation") if isinstance(r, dict) else None
        shared = ["implementation", "model_seed_offset", "shuffle_seed_offset"]
        if impl == "legacy_pair_global_stream_v1":
            if key in STUDENTS:
                shared.append("anchor_head_dropout")
                drop = r.get("anchor_head_dropout")
                require(numeric(drop) and 0 <= drop < 1, "invalid RNG anchor head dropout")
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
                impl == "model_isolated_streams_v1"
                and r["model_dropout_seed_offset"] == 40001
                and type(r["model_seed_offset"]) is int
                and r["model_seed_offset"] >= 0,
                "invalid isolated RNG",
            )
        require(r["shuffle_seed_offset"] == 100003, "invalid shuffle offset")
    if method in TEMPORAL_METHODS:
        fields(p["probe_optimizer"], ["optimizer_type", "optimizer_eps", "optimizer_betas"])
        validate_optimizer(p["probe_optimizer"])
        validate_schedule(p["probe_lr_schedule"], "epoch_cosine")
        require(
            p["target_steps"] == 4 and type(p["use_entropy_gate"]) is bool,
            "invalid temporal-distillation options",
        )
    if method in ("cg_tkd", "wcc_p"):
        require(ds in MI and p["csp_strength"] == 2.0, "unverified CG-TKD strength or dataset")

class FinalLoader(UniqueLoader):
    """Reject shared YAML nodes in final, including anchors on nested lists."""

    def compose_node(self, parent, index):
        require(
            getattr(self.peek_event(), "anchor", None) is None,
            "YAML anchors and aliases are not allowed in final",
        )
        return super().compose_node(parent, index)


def decode_entry(method, ds, key, item):
    """Resolve one verified method entry and its native model pair."""
    require(key in SINGLE.get(method, PAIR), f"unknown model or pair {key}")
    flags = item.pop("numerics")
    fields(
        flags, ["cudnn_deterministic", "cudnn_benchmark", "cudnn_allow_tf32", "matmul_allow_tf32"]
    )
    require(all(type(v) is bool for v in flags.values()), "invalid backend flags")
    if method in SINGLE:
        validate(method, ds, key, item)
        return {key: item}, {}, flags, None

    fusion = None
    if method in TEMPORAL_METHODS:
        fusion = item.pop("fusion")
        fields(fusion, ["mode"])
        require(fusion["mode"] == "raw_equal", "unverified temporal readout")
    fields(item, ["teacher", "student", "params"])
    native = {}
    for role, name in zip(("teacher", "student"), key.split("_")):
        config = item[role]
        require(config.pop("model") == name, f"wrong {role} model for {key}")
        validate("native", ds, name, config)
        native[name] = config

    params = item["params"]
    validate(method, ds, key, params)
    if method == "kd_offline":
        params["lr_schedule"] = {"type": "inherit_student"}
    elif method in TEMPORAL_METHODS:
        params["head_lr_schedule"] = {"type": "inherit_student"}
    return native, params, flags, fusion

def read_method(directory, method, selection):
    require(method in ALL_METHODS, "unknown method")
    path = directory / (method + ".yaml")
    doc = yaml.load(path.read_text(), Loader=FinalLoader)
    fields(doc, ["method", "entries"])
    require(doc["method"] == method, "method mismatch")
    entries = doc["entries"]
    if selection is not None:
        _, ds, key = selection
        require(
            ds in entries and key in entries[ds], f"no final configuration for {method}/{ds}/{key}"
        )
        doc["entries"] = {ds: {key: entries[ds][key]}}
    require(doc["entries"], "empty recipe file")
    for ds, rows in doc["entries"].items():
        require(
            ds in MI and rows and isinstance(rows, dict), "unknown dataset or empty group"
        )
    return doc


def protocol(d):
    require(d in MI, "unknown dataset")
    m = read_yaml(ROOT / "configs/protocols/fewshot_fixed.yaml")
    facts = read_yaml(ROOT / f"configs/datasets/{d}.yaml")
    require(
        m["calibration_fraction"] == 0.3
        and m["test_fraction"] == 0.7
        and m["cpu_threads"] == 1
        and m["dataloader_workers"] == 0,
        "unexpected MI protocol",
    )
    require(m["seeds"] == [666, 667, 668], "unexpected seed protocol")
    require(
        not set(m).intersection(
            (
                "scheduler",
                "scheduler_update",
                "numerics",
                "cudnn_deterministic",
                "cudnn_benchmark",
                "lr_schedule",
                "warmup_epochs",
                "randomness",
                "model_seed_offsets",
                "model_dropout_seed_offset",
                "shuffle_seed_offset",
                "auxiliary_head_seed_offset",
            )
        ),
        "training fields belong in final",
    )
    m.update(cpu_threads=1, dataloader_workers=0)
    return dict(m, num_subjects=int(facts["num_subjects"]),
                classes=int(facts["num_classes"]), metric="accuracy")

def recipe_index(directory, selection):
    """Load the CSP recipe index for CG-TKD or a historical WCC-P plan."""
    method = None if selection is None else selection[0]
    filenames = {
        None: ("cg_tkd_recipes.csv",),
        "cg_tkd": ("cg_tkd_recipes.csv",),
        "wcc_p": ("wcc_p_recipes.csv",),
        "wcc": ("legacy_methods.csv",),
    }.get(method, ())
    for filename in filenames:
        with (directory.parent / filename).open(encoding="utf-8") as f:
            yield from csv.DictReader(f)


class Registry:
    def __init__(self, directory=FINAL, *, selection=None):
        directory = Path(directory)
        if selection is not None and selection[0] == "cg-tkd":
            selection = ("cg_tkd",) + tuple(selection[1:])
        # Plans and training are scoped to one verified entry. A full check
        # still validates the complete registry and every evidence binding.
        if selection is None:
            methods = METHODS
            fields({p.name: None for p in directory.iterdir()}, [m + ".yaml" for m in METHODS + LEGACY_METHODS])
        else:
            methods = (selection[0],)
        self.docs = {m: read_method(directory, m, selection) for m in methods}
        datasets = {ds for doc in self.docs.values() for ds in doc["entries"]}
        self.protocols = {ds: protocol(ds) for ds in datasets}
        self.sources = {}
        with (directory.parent / "verified.csv").open(encoding="utf-8") as f:
            for row in itertools.chain(csv.DictReader(f), recipe_index(directory, selection)):
                key = (row["method"], row["dataset"], row["key"])
                if selection is not None and key != selection:
                    continue
                require(
                    key not in self.sources and row["source"].strip(),
                    f"duplicate or missing evidence {key}",
                )
                link = row.get("source_config_sha256", "")
                require(
                    len(link) == 64 and set(link) <= set("0123456789abcdef"),
                    "missing original configuration digest",
                )
                self.sources[key] = row
        keys = {
            (m, d, k)
            for m, doc in self.docs.items()
            for d, entries in doc["entries"].items()
            for k in entries
        }
        require(
            keys == set(self.sources),
            f"unmatched evidence {keys.symmetric_difference(self.sources)}",
        )
        for m, d, k in keys:
            self.resolve(m, d, k)

    def entry(self, m, d, k):
        if m == "cg-tkd":
            m = "cg_tkd"
        try:
            return copy.deepcopy(self.docs[m]["entries"][d][k])
        except KeyError as exc:
            raise ValueError(f"no final configuration for {m}/{d}/{k}") from exc

    def resolve(self, m, d, k, fusion=None):
        if m == "cg-tkd":
            m = "cg_tkd"
        item = self.entry(m, d, k)
        try:
            native, params, flags, readout = decode_entry(m, d, k, item)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError(
                f"invalid or missing final configuration for {m}/{d}/{k}: {exc}"
            ) from exc
        mode = readout["mode"] if readout else None
        require(fusion is None or fusion == mode, "no verified configuration for this fusion mode")
        protocol = copy.deepcopy(self.protocols[d])
        require(
            len({v["weighted_ce"] for v in native.values()}) == 1,
            "inconsistent CE weighting",
        )
        if m in OFFLINE:
            require(
                [v["epochs"] for v in native.values()] == [10, 100],
                "offline CE budget mismatch",
            )
        protocol["cudnn_deterministic"] = flags.pop("cudnn_deterministic")
        protocol["cudnn_benchmark"] = flags.pop("cudnn_benchmark")
        protocol["numerics"] = flags
        if m in ("wcc", "wcc_p"):
            require(
                len({c["epochs"] for c in native.values()}) == 1,
                "aligned training requires equal epoch counts",
            )
        resolved = dict(
            method=m,
            dataset=d,
            key=k,
            native=native,
            params=params,
            protocol=protocol,
        )
        if mode:
            resolved["fusion"] = {"mode": mode}
        evidence = self.sources[m, d, k]
        require(
            digest(resolved) == evidence["config_sha256"],
            f"unverified recipe change {m}/{d}/{k}, computed sha256={digest(resolved)}",
        )
        return dict(
            resolved,
            source=evidence["source"],
            source_config_sha256=evidence["source_config_sha256"],
            config_sha256=digest(resolved),
        )

    def plan(self, m, d, k, subject, seed, fusion=None):
        row = self.resolve(m, d, k, fusion)
        require(
            subject in range(1, row["protocol"]["num_subjects"] + 1),
            "subject is 1-based",
        )
        require(seed in row["protocol"]["seeds"], "invalid seed")
        return dict(row, subject=subject, seed=seed)
