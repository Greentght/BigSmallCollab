# Paper LOSO backend

This package is the standalone LOSO backend for the paper runner. Its default
suite, `cgtkd-loso-main-v1`, encodes the approved 7,661-row expected index:
47 CSP+LDA folds, native 100-epoch teachers, Student Only, Temporal-CE, four
teacher KD controls, and CG-TKD. A separate `tkd-loso-control-v1` suite keeps
the retained TKD comparison available without changing the approved main-table
index.

Use the interpreter selected by the project wrapper. Every method is
preflighted for MNE, so an interpreter without MNE fails before a run directory
is reserved. When the method uses MIRepNet, the wrapper supplies
`MIREPNET_PYTHON` for the retained preprocessing helper and the preflight
checks its recorded numerical package versions.

The compatible command surface is:

- `python -m experiments.loso plan [--suite cgtkd-loso-main-v1|tkd-loso-control-v1] [--output PATH]`
- `python -m experiments.loso run --plan PATH (--run-id ID | --queue PATH) --confirm-train [--device cpu|cuda] [--gpu N]`
- `python -m experiments.loso verify --plan PATH [--run-id ID | --queue PATH]`

The project wrapper can call `experiments.loso.main(argv=None)`. Plans use
`bsc.paper-plan.v1`; execution requires an explicit run or nonempty queue,
an explicit training confirmation, and a named tmux session. Run artifacts
belong under `$BSC_ARTIFACT_ROOT/results/runs/<run-id>/`; compact report
JSON belongs under this checkout's real `results/runs/` directory.
