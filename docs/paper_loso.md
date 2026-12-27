# Paper LOSO runs

Set these variables in the shell that will run `./paper`; its detected environment is a child process and does not export variables back to the caller. Choose the data root for the current host:

```bash
# 60022
export BSC_DATA_ROOT=/data1/llx
# 7002: export BSC_DATA_ROOT=/data/llx
# 20022: export BSC_DATA_ROOT=/mnt/data2/lixinli
export BSC_ARTIFACT_ROOT="$BSC_DATA_ROOT/BigSmallcollab"
export BSC_PRETRAINED_WEIGHTS="$BSC_DATA_ROOT/pre_weight"
mkdir -p "$BSC_ARTIFACT_ROOT/results/plans" "$BSC_ARTIFACT_ROOT/logs"
campaign=paper-20261227a
```

The LOSO main-table plan is pinned to the verified 40c4e44 recipe snapshot. Its plan command resolves all 7,661 canonical tasks without starting training. Plan and queue files are created under `BSC_ARTIFACT_ROOT`; output paths use exclusive creation, so choose fresh names for each plan or retry queue.

```bash
./paper plan --protocol loso \
  --output "$BSC_ARTIFACT_ROOT/results/plans/$campaign-loso-main.json" \
  --queue-out "$BSC_ARTIFACT_ROOT/results/plans/$campaign-loso-all.txt"
```

Use the generated queue for the full plan. The same `--queue` form is used for within-subject and LOSO runs; LOSO also accepts `--all` as an explicit all-entry selection. Launch it only in a named tmux session and explicitly confirm training:

```bash
tmux_bin=/home/lixinli/anaconda3/bin/tmux  # use /usr/bin/tmux on 20022
session="$campaign-loso"
log="$BSC_ARTIFACT_ROOT/logs/$session.log"
plan="$BSC_ARTIFACT_ROOT/results/plans/$campaign-loso-main.json"
queue="$BSC_ARTIFACT_ROOT/results/plans/$campaign-loso-all.txt"
"$tmux_bin" new-session -d -s "$session" -c "$PWD" \
  "export BSC_DATA_ROOT='$BSC_DATA_ROOT' BSC_ARTIFACT_ROOT='$BSC_ARTIFACT_ROOT' BSC_PRETRAINED_WEIGHTS='$BSC_PRETRAINED_WEIGHTS'; nice -n 10 ./paper run --protocol loso --plan '$plan' --queue '$queue' --confirm-train --resume > '$log' 2>&1"
```

The runner validates every selected recipe, the runtime and required paths, and all run destinations before it starts the first task. MIRepNet's retained Python environment is checked once per selected queue. GPU dispatch uses physical GPUs 1–6 when one has at least 8 GiB free, and waits interruptibly when none is eligible. GPU 0 is considered only when every GPU from 1–6 is below that threshold.

Verify all plan entries and create a queue containing only canonical IDs whose runs are missing or invalid:

```bash
./paper verify --protocol loso \
  --plan "$BSC_ARTIFACT_ROOT/results/plans/$campaign-loso-main.json" \
  --all-runs \
  --queue-out "$BSC_ARTIFACT_ROOT/results/plans/$campaign-loso-retry1.txt"
```

Retry that subset in a new immutable attempt namespace:

```bash
./paper run --protocol loso \
  --plan "$BSC_ARTIFACT_ROOT/results/plans/$campaign-loso-main.json" \
  --queue "$BSC_ARTIFACT_ROOT/results/plans/$campaign-loso-retry1.txt" \
  --attempt-suffix retry1 --confirm-train
```

After checking the retry attempt, export another canonical failure queue and use a fresh suffix for another retry:

```bash
./paper verify --protocol loso \
  --plan "$BSC_ARTIFACT_ROOT/results/plans/$campaign-loso-main.json" \
  --queue "$BSC_ARTIFACT_ROOT/results/plans/$campaign-loso-retry1.txt" \
  --attempt-suffix retry1 --require-complete \
  --queue-out "$BSC_ARTIFACT_ROOT/results/plans/$campaign-loso-retry2.txt"

./paper run --protocol loso \
  --plan "$BSC_ARTIFACT_ROOT/results/plans/$campaign-loso-main.json" \
  --queue "$BSC_ARTIFACT_ROOT/results/plans/$campaign-loso-retry2.txt" \
  --attempt-suffix retry2 --confirm-train
```

`--resume` skips only entries that verify as succeeded in the selected run-ID namespace. It does not reuse failed or damaged directories. If one selected entry is failed or damaged, the batch is blocked before dispatch; verify the queue and retry those canonical IDs with a new `--attempt-suffix`. Queue files from `verify --queue-out` always contain canonical IDs, including when verification targets a suffixed attempt.
