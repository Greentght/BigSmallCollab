# Unified paper CLI

Use the repository root launcher `./paper` from the main checkout. It selects the single `labram` Python environment, detects MIRepNet Python and Git when available, resolves the host data root, and returns to the checkout before importing project modules. Set `BSC_PYTHON`, `MIREPNET_PYTHON`, or `BSC_GIT_EXECUTABLE` to override a detected executable.

Set the external data paths for the host before creating plans or running tasks:

| Host | `BSC_DATA_ROOT` |
| --- | --- |
| 60022 | `/data1/llx` |
| 7002 | `/data/llx` |
| 20022 | `/mnt/data2/lixinli` |

```bash
export BSC_DATA_ROOT=/data1/llx  # use the value from the table for this host
export BSC_ARTIFACT_ROOT="$BSC_DATA_ROOT/BigSmallcollab"
export BSC_PRETRAINED_WEIGHTS="$BSC_DATA_ROOT/pre_weight"
mkdir -p "$BSC_ARTIFACT_ROOT/paper-plans" "$BSC_ARTIFACT_ROOT/logs"

campaign=paper-20261227a
within_plan="$BSC_ARTIFACT_ROOT/paper-plans/$campaign-within.json"
within_queue="$BSC_ARTIFACT_ROOT/paper-plans/$campaign-within.queue"
./paper plan --protocol within --output "$within_plan" --queue-out "$within_queue"
```

The within plan contains 11,622 keys across BNCI2014001, BNCI2014001-4, BNCI2014004, and BNCI2015001. The generated queue lists every plan run ID, one per line. Plan and queue files use create-only writes; choose a new campaign name when either path already exists.

The initial plan check validates its envelope, source identity, every entry digest, and the resolved recipes. It does not inspect run artifacts:

```bash
./paper verify --protocol within --plan "$within_plan"
```

To run the full queue in a named tmux session, use `/home/lixinli/anaconda3/bin/tmux` on 60022 and 7002, or `/usr/bin/tmux` on 20022. `--resume` skips a run only after its record, completed result, and report all verify successfully. Existing failed, running, or invalid records stop the queue before dispatch and are never overwritten.

```bash
tmux_bin=/home/lixinli/anaconda3/bin/tmux  # use /usr/bin/tmux on 20022
session="$campaign-within"
log="$BSC_ARTIFACT_ROOT/logs/$session.log"
"$tmux_bin" new-session -d -s "$session" -c "$PWD" \
  "export BSC_DATA_ROOT='$BSC_DATA_ROOT' BSC_ARTIFACT_ROOT='$BSC_ARTIFACT_ROOT' BSC_PRETRAINED_WEIGHTS='$BSC_PRETRAINED_WEIGHTS'; nice -n 10 ./paper run --protocol within --plan '$within_plan' --queue '$within_queue' --confirm-train --resume > '$log' 2>&1"
```

A single task can be selected with `--run-id ID`. A queue run requires both `--plan PATH` and `--confirm-train`; there is no implicit training action. Use the plan queue when all tasks are intended.

Verify all canonical within runs after execution:

```bash
./paper verify --protocol within --plan "$within_plan" --all-runs
```

This command exits with status 2 if any canonical run is missing, failed, running, or invalid. To inspect a selected queue, use `--queue "$within_queue"`. Verification of a retry is explicit: use the same failure-only queue and the same attempt suffix used for the retry.

A retry uses a new run ID of the form `<canonical-run-id>-attempt-<tag>`. The original failed record stays intact. The same suffix makes retry resumption and verification select only that retry namespace:

```bash
failed_queue="$BSC_ARTIFACT_ROOT/paper-plans/$campaign-failed.queue"
./paper run --protocol within --plan "$within_plan" --queue "$failed_queue" \
  --attempt-suffix retry01 --confirm-train --resume
./paper verify --protocol within --plan "$within_plan" --queue "$failed_queue" \
  --attempt-suffix retry01
```

Populate `failed_queue` with canonical IDs whose verified state is `failed`. Do not include completed, missing, running, or invalid rows in the retry queue. A completed retry is skipped only when the run command uses `--resume`; a failure under the suffix is left untouched and needs a different suffix after review.

The independent LOSO plan defaults to the 7,661-key CG-TKD main suite. Its plan and queue use the same external paths:

```bash
loso_plan="$BSC_ARTIFACT_ROOT/paper-plans/$campaign-loso.json"
loso_queue="$BSC_ARTIFACT_ROOT/paper-plans/$campaign-loso.queue"
./paper plan --protocol loso --output "$loso_plan" --queue-out "$loso_queue"
./paper verify --protocol loso --plan "$loso_plan"
```

Run it with `--protocol loso --plan "$loso_plan" --queue "$loso_queue" --confirm-train --resume`. LOSO also accepts `--device cuda|cpu` and `--gpu N`. Use `--suite tkd-loso-control-v1` only when planning the separate TKD control suite. Verify full completion with `./paper verify --protocol loso --plan "$loso_plan" --require-complete`.

Calibration-only tuning uses `./paper tune plan|run|verify`; see [paper_tune.md](paper_tune.md) for its inner-fold and locked outer-run contract. The within WCC cache is isolated at `$BSC_ARTIFACT_ROOT/cache/paper-within-20261225`; LOSO reads its versioned input cache at `$BSC_ARTIFACT_ROOT/cache/wcc_p_loso_v1`. Run records and predictions remain under external `$BSC_ARTIFACT_ROOT/results/runs/`; compact reports stay in the checkout's real ignored `results/` directory.

## Input identity checks

The cross-host probe is read-only and prints the source, calibration and test array hashes plus ordered trial-UID hashes:

```bash
./paper probe-split --dataset BNCI2015001 --subject 12
```

For subject 12, the verified source shape is `[200, 13, 1000]` with `float32`; the split is 60 calibration / 140 test. Raw, calibration, and test X hashes are `515f3116a68787cc03af36aa146913cd3271a627887a8102098ffcb0e278f231`, `b2555a368263af688df18ec66d435950999be6c7b9c32ee3a6a9df5e59472c4b`, and `b25462c09f3e302dcace2d6fc98b5a3b829fd5ea48c8798419228d7e1a5930dd`. Ordered UID hashes are `762c19dfdea7d0995d889def46c0842ee13faed1131151ca341a11f62227fcd6` (calibration) and `cdee677be24632f06a7a5543ac42f9ce677d1125c0f4c963ad522b4f1d9015f8` (test). The 39-fold UID manifest across all four BNCI tasks has SHA-256 `833ad7d981223714bce5d5d0b764d1d22801a2169fd0c5085e2fd4a6ed392710`.
