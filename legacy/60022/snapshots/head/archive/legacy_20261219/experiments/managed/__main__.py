"""The project entry point. Planning, checks and reporting do not import torch."""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import yaml

from .config import (
    CHOICES,
    FINAL,
    MODES,
    Registry,
    promote,
    read_yaml,
    require,
    select_method,
)


def parser():
    p = argparse.ArgumentParser(prog="python -m experiments", allow_abbrev=False)
    sub = p.add_subparsers(dest="action", required=True)
    for action in ("list", "check", "plan", "train", "promote", "inventory", "report", "verify"):
        q = sub.add_parser(action, allow_abbrev=False)
        if action in ("list", "plan", "train", "promote"):
            q.add_argument(
                "--fusion",
                choices=tuple(MODES),
                help="WCC readout, defaults to fusion.mode in wcc.yaml",
            )
        if action == "list":
            q.add_argument("--dataset")
            q.add_argument("--method", choices=CHOICES)
        if action == "plan":
            q.add_argument("--params-only", action="store_true")
        if action in ("plan", "train", "promote"):
            q.add_argument("--method", choices=CHOICES, required=True)
            q.add_argument("--dataset", required=True)
            q.add_argument("--key", required=True)
        if action in ("plan", "train"):
            q.add_argument("--subject", required=True, type=int, help="1-based subject number")
            q.add_argument("--seed", required=True, type=int)
            q.add_argument("--arm", choices=tuple("ABCDEF"))
        if action == "train":
            q.add_argument("--run-id", required=True)
            q.add_argument("--gpu", type=int)
            q.add_argument("--allow-candidate", action="store_true")
            q.add_argument("--confirm-train", action="store_true")
        if action == "promote":
            q.add_argument("--params", type=Path, required=True)
            q.add_argument("--expected", required=True, help="config_sha256 from plan")
            q.add_argument("--apply", action="store_true")
        if action == "verify":
            q.add_argument("first")
            q.add_argument("second")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    op = args.action
    if op == "train":
        for k in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMBA_NUM_THREADS",
            "BIGSMALLCOLLAB_CPU_THREADS",
        ):
            os.environ[k] = "1"
    from . import records

    if op == "report":
        return records.report()
    if op == "verify":
        return records.verify(args.first, args.second)
    if op == "promote":
        return promote(
            FINAL,
            records.ARTIFACTS / "config_history",
            args.method,
            args.dataset,
            args.key,
            read_yaml(args.params),
            args.expected,
            args.apply,
            args.fusion,
        )
    reg = Registry()
    if op == "inventory":
        from .inventory import export

        return export(reg)
    if op == "list":
        method, mode = select_method(args.method or ("wcc" if args.fusion else None), args.fusion)
        rows = {}
        for m, doc in reg.docs.items():
            if method and method != m:
                continue
            for d, entries in doc["entries"].items():
                if args.dataset and args.dataset != d:
                    continue
                rows.setdefault(args.method or m, {})[d] = {
                    k: (
                        "candidate"
                        if reg.resolve(m, d, k, fusion=mode)["candidate"]
                        else reg.entry(m, d, k, mode)["status"]
                    )
                    for k, e in entries.items()
                }
        require(rows, "no matching entries")
        return rows
    if op == "check":
        summary = {}
        for m, doc in reg.docs.items():
            tally = Counter()
            units = 0
            for d, entries in doc["entries"].items():
                for key in entries:
                    resolved = reg.resolve(m, d, key)
                    state = "candidate" if resolved["candidate"] else resolved["statuses"][m]
                    tally[state] += 1
                    units += resolved["protocol"]["num_subjects"] * len(
                        resolved["protocol"]["seeds"]
                    )
            summary[m] = dict(tally, entries=sum(tally.values()), subject_seeds=units)
        return summary
    plan = reg.plan(
        args.method, args.dataset, args.key, args.subject, args.seed, args.arm, args.fusion
    )
    if op == "plan":
        if args.params_only:
            print("config_sha256 " + plan["config_sha256"], file=sys.stderr)
            return yaml.safe_dump(plan["params"] or plan["native"][args.key], sort_keys=False)
        return plan
    require(args.gpu is None or args.gpu >= 0, "invalid GPU index")
    from .runtime import execute

    return execute(plan, args.run_id, args.gpu, args.confirm_train, args.allow_candidate)


def entrypoint():
    try:
        value = main()
        print(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2))
    except (ValueError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    entrypoint()
