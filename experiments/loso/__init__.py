"""Independent LOSO backend for the project paper CLI."""

import os


def main(argv=None):
    # Set numerical backend limits before importing the training handlers.
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ.setdefault(name, "1")
    from .cli import main as cli_main

    return cli_main(argv)
