"""Run-id based CG-TKD calibration-only tuning, isolated from the paper result table."""
from .plan import validate_resolved_plan


def main(argv=None) -> int:
    from .cli import main as cli_main

    return cli_main(argv)


__all__ = ["main", "validate_resolved_plan"]
