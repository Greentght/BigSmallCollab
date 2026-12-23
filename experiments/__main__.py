"""The project entry point. Planning, checks and reporting do not import torch."""

import argparse
import json
import os
import sys

import yaml

from .registry import ALL_METHODS, Registry, require


def parser():
    program = argparse.ArgumentParser(prog="python -m experiments", allow_abbrev=False)
    sub = program.add_subparsers(dest="action", required=True)
    for action in ("list", "check", "env", "plan", "train", "report", "verify"):
        command = sub.add_parser(action, allow_abbrev=False)
        if action in ("list", "plan", "train"):
            command.add_argument(
                "--fusion",
                choices=("raw_equal",),
                help="TKD readout, defaults to fusion.mode of the selected pair",
            )
        if action == "list":
            command.add_argument("--dataset")
            command.add_argument("--method", choices=ALL_METHODS, type=str.lower)
        if action == "plan":
            command.add_argument(
                "--params-only",
                action="store_true",
                help="complete selected final entry, including both native optimizers for pairs",
            )
        if action in ("plan", "train"):
            command.add_argument("--method", choices=ALL_METHODS, type=str.lower, required=True)
            command.add_argument("--dataset", required=True)
            command.add_argument("--key", required=True)
            command.add_argument("--subject", required=True, type=int, help="1-based subject number")
            command.add_argument("--seed", required=True, type=int)
        if action == "train":
            command.add_argument("--run-id", required=True)
            command.add_argument("--gpu", type=int)
            command.add_argument("--confirm-train", action="store_true")
        if action == "verify":
            command.add_argument("first")
            command.add_argument("second")
    return program

def main(argv=None):
    args = parser().parse_args(argv)
    # Hyphenated paper name is accepted at the CLI; recipe and record IDs use Python-safe cg_tkd.
    if getattr(args, "method", None) == "cg-tkd":
        args.method = "cg_tkd"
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
        aliases = {"wcc": "tkd", "wcc_p": "cg_tkd", "cg-tkd": "cg_tkd"}
        selected = aliases.get(args.method, args.method) if args.method else None
        for m, doc in reg.docs.items():
            if selected and m != selected:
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
        args.method, args.dataset, args.key, args.subject, args.seed, args.fusion
    )
    if op == "plan":
        if args.params_only:
            print("config_sha256 " + plan["config_sha256"], file=sys.stderr)
            entry = reg.entry(*selection)
            return yaml.safe_dump(entry, sort_keys=False)
        return plan
    require(args.gpu is None or args.gpu >= 0, "invalid GPU index")
    from .runtime import execute

    return execute(
        plan,
        args.run_id,
        args.gpu,
        args.confirm_train,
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
