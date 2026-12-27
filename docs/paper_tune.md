# CG-TKD calibration-only tuning

The separate `paper tune` workflow searches only the official calibration trials. Its inner split takes the final `ceil(n/3)` trials of each class for validation and trains on the preceding calibration trials. The outer test set is not passed to inner training or selection. The locked outer stage uses the selected configuration for calibration fitting and reports the outer test once.

The inner grid has seven ordered CG-TKD settings and evaluates score fusion at beta 0.50, 0.25, and 0.75 from each fit. Selection averages subjects within seed, then averages the three seeds per dataset/teacher/student pair. Differences within 1e-9 percentage points retain the earlier candidate and beta. The auxiliary-head study screens five learning rates at seed 666; review compares the selected rate with baseline at seeds 667 and 668. Review accepts a change only when both seed-level 12-condition means are positive and at least three of four task means are positive.

Every campaign has a new campaign run-id, immutable `campaign.json`, and deterministic child fit run-ids. Each fit uses the shared append-only run record. Resume skips only an exact successful plan; incomplete, failed, conflicting, or orphaned outputs stop with an error. Campaign plans/selections are stored under `$BSC_ARTIFACT_ROOT/results/paper_tune/campaigns/`; per-fit artifacts stay under `results/runs/`, and reports use the isolated checkout path `results/paper_tune/runs/`.

Example sequence (replace IDs for every new campaign):

```sh
./paper tune plan --stage inner_grid --campaign-run-id cgtk-inner-20261227-a
./paper tune run --plan /data1/llx/BigSmallcollab/results/paper_tune/campaigns/cgtk-inner-20261227-a/campaign.json --confirm-train --gpu 0
./paper tune verify --plan /data1/llx/BigSmallcollab/results/paper_tune/campaigns/cgtk-inner-20261227-a/campaign.json
./paper tune plan --stage outer_locked --campaign-run-id cgtk-outer-20261227-a --selection /data1/llx/BigSmallcollab/results/paper_tune/campaigns/cgtk-inner-20261227-a/selection.json
```

`aux_lr_screen` and `aux_lr_review` use the same plan/run/verify flow. Review planning and verification both require the completed screen selection. No plan, run, or selection is added to the main paper table automatically.
