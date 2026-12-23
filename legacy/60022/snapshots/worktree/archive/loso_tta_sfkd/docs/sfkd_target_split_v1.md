# Source-free target-session split, v1

Fixed design before outer-test inspection. Source: broadband BNCI2014001
(0train, left/right, 22ch, 144 trials each) and BNCI2014004 (3test, 3ch,
120–160 trials each). Seeds 666/667/668; nine LOSO subjects. Within each subject,
verify numeric run/event chronology in canonical physical trial-UID order;
first N//2 is unlabeled adapt, remainder is final eval. Never reorder by class.

1. **Problem.** Frozen-FM Stage 0 associates tokens with subject identity.
   A source-trained teacher can transfer nuisance and prior shift when the
   edge has only the first half of a new session. Association is not proof of
   harmful identity; no outer-test score chooses these settings.
2. **Hypotheses.** Adapt-only teacher-logit centering improves source-free KD;
   source-only content/style factorization improves CBraMod teacher and student;
   correcting first/second-half drift improves student prediction. The last
   hypothesis uses an explicitly transductive reference, never an inductive claim.
3. **Operations.** Teacher centering is z−mean(z_adapt)+mean(z_source_train).
   MIRepNet uses source-subject EA and an adapt-only EA matrix for both target
   halves. CBraMod tokens are [N,C,4,200]. Two residual LayerNorm/200→32→200 GELU
   projections give content and style; one sigmoid 200→200 gate subtracts
   mean-time style from content. A C×200 linear head sees time-averaged content
   only. Decoder(200→200) reconstructs content+style. Loss = CE + .1 temporal
   variance + .1 subject SupCon + 1 reconstruction MSE. Temporal loss is mean
   style variance plus mean relu(.1+style variance−content variance), variance
   over time then averaged over channels/width. SupCon temperature .1 excludes
   self and anchors without positives. These fixed defaults are not tuned.
   The [DEFT paper](https://arxiv.org/abs/2610.14497) motivates branch roles;
   this is a simplified one-step soft-gating adapter, not its Gaussian recursion
   or FiLM reconstruction and not a reproduction of its joint backbone training.
   Students minimize exactly T² KL(p_student || p_teacher), T=2, teacher detached.
4. **Predictions and diagnostics.** Retain each DEFT loss by epoch, source-only
   branch variances/reconstruction and contrastive evidence through those losses,
   teacher mean offsets, student KL histories, model size and wall time. Report
   teacher/student separately. Useful interaction requires improvement in the
   distilled student; teacher-only gains establish no transfer benefit.
5. **Controls and alternatives.** Raw/centered teacher targets share exact student
   initial weights, shuffle and CPU/current-CUDA dropout positions. Student raw
   and drift-centered evaluations use the same terminal model. For affine native
   heads drift centering is z_eval−mean(z_eval)+mean(z_adapt); ADFCNN's terminal
   LogSoftmax requires capturing the pre-LogSoftmax affine conv output first.
   Adapt feature centering to its own training mean is identity and is omitted.
   CE reference is verified Stage 1 ce_matched on identical eval UIDs/labels;
   its absent train logits imply z_eval−mean(z_adapt), explicitly recorded.
   Frozen adapter versus fully fine-tuned vanilla also changes backbone policy,
   head, LR/WD and capacity: this is a performance comparison, not causal proof
   of disentanglement. A frozen linear-head control and loss ablations would be
   needed for that claim. Class-prior drift, temporal correlation, calibration,
   optimization, session effects and unknown official pretraining overlap remain
   alternatives. Source-free describes downstream edge data access; no DP or
   formal privacy guarantee, membership protection or pretraining disjointness
   is established.
6. **Decision rules.** Retain as promising only if seed-averaged paired subject
   deltas are positive with Student-t 95% CI above zero and stability is visible;
   otherwise report negative/inconclusive. Intervals are unadjusted across nine
   subjects. Do not tune on eval or automatically combine modules. DEFT claims
   remain conditional on missing matched controls even for positive scores.

## Frozen execution identities and privacy boundary

Read YAML, retain its checksum and resolved values, then apply explicit task
teacher overrides: MIRepNet Adam .001/1e-6, batch8, 10 epochs; CBraMod AdamW
.0001/.05, batch64, 50 epochs, .3–75Hz/60Hz notch/200Hz, no EA. Retain native
CBraMod CAR for 001 and none for 004, dropout and label smoothing from YAML;
use epoch-end cosine without warmup for this fixed 50-epoch recipe. MIRepNet
retains native epoch-end cosine/min-LR. Infer official MIRepNet width (256),
verify complete embedding/transformer loading. DEFT frozen-token adapter uses
50 epochs, AdamW .001/.01, batch64, epoch-end cosine. Native students: 100 epochs,
AdamW .001, WD .01 IFNet/.0001 EEGNet and ADFCNN, batch16/32, epoch-end cosine,
clip1. IFNet native order5 4–16/16–40 filterbank; others order4 8–32; no EA.

Validate source file manifests, complete raw array hash, exact y/subjects/UIDs/
sample UIDs against both Stage 0 CBraMod manifests and frozen-state equality.
No alignment fallback. Official weights only /data1/llx/pre_weight. Token and
model-input caches only /data1/llx/BigSmallcollab/cache/sfkd_target_split_v1/
(the mandatory repository cache-tree rule takes precedence over the generic
request to place every cache in results). Tokens extracted once per dataset;
pooled readouts must match Stage 0 within recorded numeric tolerance.

Cloud teacher jobs and edge student jobs are separate processes. A student job
loads only one target's preprocessed adapt file and teacher adapt logits; its
training API accepts no labels, eval data or source EEG. Trial UIDs contain
class names, so adapt identifiers are opaque SHA256 strings at that boundary.
Eval inputs/labels are opened only after the final epoch; y_adapt only appears
in coordinator-owned class-count provenance and sealed reference verification.
Teacher target eval predictions are for final reporting, never student targets.
Raw source data remain preserved on shared storage; sealing is logical process
separation, not deletion or an operating-system access-control guarantee.

Small predictions, source/target mean logits, histories, hashes and records go
under /data1/llx/BigSmallcollab/results/loso/sfkd_target_split_v1/. No heavy
checkpoints are written. Missing/incompatible completed evidence fails, never
silently retrains. Smoke is a separate two-epoch subtree, all three teachers
and three students on one fold. No smoke result enters final reports.

CLI phases: prepare, smoke, run, report. Use nice -n10, mirepnet Python -B,
--gpus 0 1 2 3 --workers 4. Dispatch only idle GPUs (no compute processes,
0% utilization, ≥8192MiB free), one live job per GPU, max four globally owned
jobs; wait for each process to exit before reuse. All numerical threads one,
loader workers zero. Locks prevent duplicate coordinators. Preserve other jobs.
Only the four requested new source files are written; no staging/commit/push.

Reports via require_report_output: results/sfkd_target_split_v1/teacher_summary.csv,
student_summary.csv,per_subject.csv,summary.json. Complete groups only: equal
subjects within seed then equal seeds. Paired deltas first average each subject
across the three seeds, then Student-t df8 CI across subjects with pos/zero/neg;
accuracy and balanced accuracy in percent, differences in percentage points.
Incomplete groups retain counts with blank aggregates. Prediction evidence
permits recalculation, including CE comparisons. Final metrics are calculated
once from terminal predictions; no intermediate eval or model selection.

The final reporting audit found floating-point subtraction residues at exact
zero subject deltas. Sign counts use an arithmetic tolerance of 1e-10 percentage
points, verified against exact rational confusion-count metrics; means and CIs
are unchanged. The frozen training plan and prediction identities remain intact.
The external training_source_snapshot preserves the exact runner/document bytes
before this reporting-only correction. Summary JSON distinguishes the frozen
training-plan SHA256 from the current reporting implementation hashes. Completed
results are read with --phase report; changed frozen identities fail rather than
silently retraining.
