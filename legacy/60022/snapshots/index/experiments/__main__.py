"""The project entry point. Planning, checks and reporting do not import torch."""

import argparse
import json
import os
import sys

import yaml

from .registry import METHODS, Registry, require


def parser():
    p = argparse.ArgumentParser(prog="python -m experiments", allow_abbrev=False)
    sub = p.add_subparsers(dest="action", required=True)
    for action in ("list", "check", "env", "plan", "train", "report", "verify"):
        q = sub.add_parser(action, allow_abbrev=False)
        if action in ("list", "plan", "train"):
            q.add_argument(
                "--fusion",
                choices=("raw_equal",),
                help="WCC readout, defaults to fusion.mode of the selected pair",
            )
        if action == "list":
            q.add_argument("--dataset")
            q.add_argument("--method", choices=METHODS)
        if action == "plan":
            q.add_argument(
                "--params-only",
                action="store_true",
                help="complete selected final entry, including both native optimizers for pairs",
            )
        if action in ("plan", "train"):
            q.add_argument("--method", choices=METHODS, required=True)
            q.add_argument("--dataset", required=True)
            q.add_argument("--key", required=True)
        if action in ("plan", "train"):
            q.add_argument("--subject", required=True, type=int, help="1-based subject number")
            q.add_argument("--seed", required=True, type=int)
            q.add_argument("--arm", choices=tuple("ABCDEF"))
        if action == "train":
            ids = q.add_mutually_exclusive_group(required=True)
            ids.add_argument("--run-id")
            ids.add_argument(
                "--fresh-group", help="MI only. Use new CE exports from this group exclusively."
            )
            q.add_argument("--gpu", type=int)
            q.add_argument(
                "--shared-worker-limit",
                type=int,
                choices=range(1, 16),
                help="Only for fresh groups on low-load GPUs with >=12 GiB free",
            )
            q.add_argument("--confirm-train", action="store_true")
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

    if op == "env":
        from .runtime import environment

        return environment()
    if op == "report":
        return records.report()
    if op == "verify":
        return records.verify(args.first, args.second)
    selection = (args.method, args.dataset, args.key) if op in ("plan", "train") else None
    reg = Registry(selection=selection)
    if op == "list":
        rows = {}
        for m, doc in reg.docs.items():
            if args.method and m != args.method:
                continue
            for d, entries in doc["entries"].items():
                if not args.dataset or d == args.dataset:
                    keys = [
                        key
                        for key, entry in entries.items()
                        if not args.fusion or entry.get("fusion", {}).get("mode") == args.fusion
                    ]
                    if keys:
                        rows.setdefault(m, {})[d] = sorted(keys)
        require(rows, "no matching final entries")
        return rows
    if op == "check":
        return {m: sum(map(len, doc["entries"].values())) for m, doc in reg.docs.items()}
    plan = reg.plan(
        args.method, args.dataset, args.key, args.subject, args.seed, args.arm, args.fusion
    )
    if op == "plan":
        if args.params_only:
            print("config_sha256 " + plan["config_sha256"], file=sys.stderr)
            entry = reg.entry(*selection)
            if args.arm is not None:
                entry["params"]["default_arm"] = plan["params"]["default_arm"]
            return yaml.safe_dump(entry, sort_keys=False)
        return plan
    require(args.gpu is None or args.gpu >= 0, "invalid GPU index")
    from .runtime import execute

    return execute(
        plan,
        args.run_id,
        args.gpu,
        args.confirm_train,
        fresh_group=args.fresh_group,
        shared_worker_limit=args.shared_worker_limit,
    )


def entrypoint():
    try:
        value = main()
        print(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2))
    except (ValueError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    entrypoint()
