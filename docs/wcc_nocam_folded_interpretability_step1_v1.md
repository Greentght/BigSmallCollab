# WCC no_cam Folded: retained-artifact interpretability audit

Step 1 describes the completed fixed experiments without retraining, model
loading, GPU access, new probes or perturbations. It reads every cell marked
complete in the runtime snapshot of
`results/all45_nocam_vs_kd_100_v1/summary.json`. The three historical anchors
also include WCC-KD v1 and CE+CAM from `results/wcc_no_cam_100_v1/summary.json`;
v1 hashes are cross-checked against `results/wcc_cam_kd_100_v1/summary.json`.
No queue, source artifact, frozen recipe or environment is modified.

Run from the checkout:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  nice -n 10 /home/lixinli/anaconda3/envs/mirepnet/bin/python -B \
  -m diagnostics.wcc_nocam_folded_step1_audit
```

The module sets numerical thread limits before NumPy/SciPy imports, hides CUDA,
imports no torch/training/model code and refuses standalone execution below
nice 10 or with torch already imported. Thus torch thread caps are unnecessary
in this standalone process. Historical paths use `experiments.storage`;
every report destination passes `require_report_output`. Only the six compact
reports in the checkout's real
`results/wcc_nocam_folded_interpretability_step1_v1/` are published, and remain
unstaged. Temporary report files are atomically replaced in that same directory.
No datasets, model inputs, targets, weights or checkpoints are created.

Each referenced evaluation JSON and prediction NPZ must match its retained
SHA256. Before any cross-arm trial calculation, require identical ordered,
unique trial UIDs and integer labels. Never sort or intersect mismatched trials.
Verify complete unique subject/seed grids, retained main/aux/folded accuracies,
folding evidence and frozen teacher prediction parity. Recheck source hashes
after reading. Summary snapshots have hashes and read times; a running queue
may publish a later summary without invalidating this frozen audit. Re-running
the command includes newly complete cells; partial cells never enter averages.

Accuracy (%) uses equal subject means within seed, then equal seed means for
666/667/668. Each contrast first averages paired seed differences within subject,
then uses a two-sided 95% subject t interval with df = subjects − 1. Do not pool
trials or count seeds as independent subjects. Optional undefined rates stay
null with valid-run counts; optional means average defined subjects within each
seed only if every seed has a defined value. Missing paired metrics receive no CI.
Rescue-minus-corruption and asymmetry use jointly defined quadrants; their valid
run sets can differ from those for either individual conditional rate.

The four analyses are:

1. Main/aux correctness quadrants, prediction agreement/disagreement, Cohen's
   kappa and oracle accuracy. With M/A/F denoting main/aux/folded correctness,
   rescue_rate = P(F | not M, A), corruption_rate = P(not F | M, not A).
   The exact net folding gain (pp) is rescue_gain_pp − corruption_loss_pp
   + both_wrong_rescue_pp − both_correct_loss_pp. Each contribution is 100
   times its unconditional trial fraction. Asymmetry uses rescue_rate divided
   by max(corruption_rate, 1e-12); zero corruption is flagged. Empty quadrants
   and degenerate kappa stay null. This arithmetic describes outcomes; it does
   not identify why the folded logit decision changed.
2. For WCC no_cam Folded, Aux-FC Folded and Direct fc KD, Arm − Student CE
   equals gain(Teacher CE correct) + gain(Teacher CE wrong)
   − loss(Teacher CE wrong) − loss(Teacher CE correct), all unconditional pp.
   Retain both teacher-aligned and beyond-teacher net contributions, conditional
   accuracies and exact teacher agreement. Teacher CE correctness is an
   observational partition: it does not prove transfer or regularization.
   The label-trained WCC teacher probe can disagree with Teacher CE.
3. Saved calibration-training-batch diagnostics at epochs 1/10/20/50/100:
   KD and shuffled KD loss, shuffled-minus-real gap, gate, probe accuracy,
   gradient cosine, auxiliary/main norm ratio and the four window KL values.
   CSV represents `window_kl_per_bin` as `window_kl_bin_1` through `_4`.
   Include no_cam/v1 paired contrasts at all five epochs on the anchors.
   Diagnostics concern the recorded effective KD gradient on one named weight
   tensor, not the whole auxiliary objective. Warmup zero-KD cosine is null.
   Missing probe/shuffle/window fields remain null; trial entropy never fills
   a missing window entropy. The shuffle is a cyclic target-and-gate shift,
   not a randomized significance test.
4. Seed-averaged subject profiles, gain/failure coverage and Spearman rho,
   sample size n and unadjusted two-sided asymptotic p-values. Correlations
   are explicitly descriptive/exploratory. Pooled subject-cell rows can repeat
   people; baseline/change correlations also have mathematical coupling.
   Highlight CBraMod/IFNet versus CBraMod/EEGNet on BNCI2014001 without
   treating different native training recipes as an isolated architecture test.

`summary.json` retains source schemas/hashes, raw-score availability, per-run
records, all aggregates, intervals and limitations. `cell_disagreement.csv`,
`teacher_transfer_breakdown.csv`, `training_diagnostics.csv` (run and cell_mean
rows), `subject_profiles.csv` and `report.md` provide the corresponding views.
Optional retained logits/probabilities support ECE/NLL/entropy and logit margins
only where available. Hard predictions never stand in for confidence. Absent
scores are explicitly deferred to Step 2, without fabricated values.

Four nominal feature-bin coordinates are **not validated temporal localization**.
Receptive fields and global attention may span bins. A pointwise linear readout
followed by averaging is an average-feature linear classifier. Neither bin plots
nor correlations establish a collaboration mechanism.

Step 2 owns raw-logit, weight, feature/gradient and perturbation checks, after
inventorying retained checkpoints. Predeclare calibration/internal-validation
controls for confidence/scale and probe/receiver alignment, with gain and failure
coverage; retain competing explanations such as clipping and loss scale.
Outer-test subject rankings here are post-hoc descriptive coverage, never
hyperparameter, checkpoint or module-selection evidence. Step 1 authorizes no
checkpoint recreation, new fitting or training launch.

Unit tests: `tests/test_wcc_nocam_folded_step1_audit.py` verifies both algebraic
identities at 1e-9, alignment failures, subject aggregation/t intervals, dynamic
cell coverage, provenance, optional-score absence and guarded report publication.
