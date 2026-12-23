# WCC Stage 1: shared readout with per-window residuals

## Question and hypothesis

Shared-W constrains every temporal window to the same class readout, while PerWin-Pack gives every window an independent flattened readout. The proposed intermediate model starts with the Shared-W function and learns a separate residual for each window. The falsifiable hypothesis is that window-specific residuals improve calibration-only validation over the matched shared readout when the teacher provides useful window-aligned targets, while the residual penalty can suppress unnecessary deviations.

For each window `t`, the student produces

```text
z_t = W_shared mean_l(H_t) + b_shared
      + DeltaW_t flatten(H_t) + Deltab_t
```

`DeltaW_t` and `Deltab_t` start at exactly zero. The training objective adds
`lambda_r * sum_t ||DeltaW_t||_F^2`. The student head is attached to IFNet's
`stem`, EEGNet's `pooling3`, or ADFCNN's pre-classifier features. ADFCNN keeps
its two temporal branches aligned window by window and weights them equally.
The validation-time combination is folded into the native linear classifier;
ADFCNN keeps its native `LogSoftmax`.

The shared teacher probes detach the final backbone tokens. For each packed
window `t`, they use the flattened feature vector `x_t = flatten(H_t)` and
compute

```text
z_t = W_shared x_t + b_shared + DeltaW_t x_t + Deltab_t
```

`W_shared` and each `DeltaW_t` have shape `[K, L_w * D]`; the residual weights
and biases start at zero. The penalty is
`lambda_r * sum_t ||DeltaW_t||_F^2`. At step 0, this teacher probe is bit-identical
to `UnifiedPack4TeacherProbe` within `atol=1e-6` for CBraMod, LaBraM, MIRepNet,
and NeuroGPT. With unconstrained residuals, its per-window readouts span exactly
the same functions as `PerWindowPack4TeacherProbe`.

The shared teacher probes fit these readouts from one native teacher forward per
batch. The control teacher probes are the existing shared packed and independent
PerWin-Pack probes. The student-only and teacher-only factorized arms separate
where a residual helps from whether residual teacher targets help. The student
head remains the shared window-mean readout plus a flattened per-window residual;
its existing exact folding into the native student classifier is unchanged.

## Controls and measurements

Each dataset, subject, and seed uses the existing broadband source calibration
assignment, split deterministically into 75% inner training and 25% inner
validation. All optimization, probe fitting, preprocessing statistics, and
selection use the inner training and validation data. The outer-test arrays are
not materialized by this experiment. MIRepNet EA is fitted only on inner
training rows. P300 inverse-frequency weights are calculated from inner
training labels and applied to native CE, every teacher probe CE, and every KD
arm.

Within a group, student architecture, initial model seed, dropout stream,
preprocessing, training/validation trials, native optimizer, batch size,
updates, and 100-epoch schedule are fixed. Only the named readout, teacher
probe, head learning-rate multiplier, and residual penalty vary. Arms include
the original adaptive-pooling Shared-W, disjoint Shared-W, PerWin-Pack,
Shared+Residual at three penalties and four learning-rate multipliers, and the
two factorized controls.

The report records Accuracy, Balanced Accuracy, P300 AUROC, teacher-probe
validation scores, per-window residual norms, paired subject differences,
uncertainty across seeds, and folding parity. Every folded result must have
less than `1e-4` maximum logit and output differences, identical predictions,
zero additional parameters, zero additional inference FLOPs by unchanged native
module and parameter shapes, and zero hooks. P300 class weighting is verified
in the shared-W, PerWin-Pack, and Shared+Residual student paths.

The pooling-boundary control uses the original adaptive average pooling and a
disjoint contiguous partition. For EEGNet with 31 native temporal positions,
adaptive pooling can overlap bins while the disjoint control covers each
position once. Effects in that contrast therefore identify a boundary change,
not a residual mechanism.

## Alternatives and decisions

An apparent residual gain can instead reflect extra trainable parameters,
head learning-rate choice, regularization scale, teacher-probe capacity, or the
EEGNet pooling boundary. The original Shared-W and disjoint Shared-W arms,
PerWin-Pack endpoints, per-window residual norms, teacher-only and
student-only controls, and matched schedules help distinguish these causes.
The experiment does not treat a positive validation score as proof that the
larger teacher supplied useful information; that claim requires the
teacher-only/student-only comparison and probe evidence.

Retain the residual mechanism only if it improves paired inner-validation
results over the matched disjoint Shared-W and has stable gains across subjects
and seeds, while folding gates pass and compute remains comparable. Remove it
if the matched gain is absent or unstable. Mark it inconclusive if results vary
strongly across seeds/subjects or if probe/optimizer controls explain the
difference. The outer test, when separately authorized, can provide final
evaluation only; it must not select a penalty, arm, or report claim.

## Artifact and report locations

Frozen configuration, manifests, validation predictions, compact metrics,
logs, and temporary teacher-target caches are written under
`/data1/llx/BigSmallcollab/results/bidir/wcc_stage1_shared_residual_v1/`.
Temporary teacher targets are deleted after all arms in their group complete.
The user-facing JSON, CSV, and workbook are exported to the checkout's real
`results/wcc_stage1_shared_residual_v1/` directory.
