# Two-threshold student subject-center audit v1

1. **Problem.** Frozen FM subject association does not establish harmful student
   identity shift. First test whether the native supervised student's decision
   boundary benefits from correcting its target-subject center.
2. **Hypotheses.** Threshold 1 requires a positive paired oracle centering effect
   with its subject-level 95% interval above zero. Threshold 2 requires unseen
   subject offset prediction and FM correction exceeding both raw CE and student
   self-centering, especially at K4 and single-class K8. Neither is presumed true.
3. **Operation.** Freeze epoch-100 IFNet/EEGNet/ADFCNN; subtract a Ridge-predicted
   student offset derived from cached CBraMod features. Train trial-to-source-
   subject-offset Ridge on eight subjects only. Source-subject internal LOSO
   selects alpha from 0.1,1,10,100,1000,10000,100000 by held-subject centroid MSE.
   Each internal fit recomputes both FM and student reference means and FM scales.
   StandardScaler is source-only; no PCA is needed (an exact dual eigensolver
   handles spatial features). Full-vector and direct discriminative-logit Ridge
   select alpha separately. No intercept is fitted to these centered mappings.
4. **Predictions.** Harmful offset should be visible along W1-W0 and correctable
   with a fixed head. Useful FM interaction requires accurate unseen-subject
   offsets, positive FM-minus-self contrasts, and a positive correct-minus-wrong-
   subject contrast. Full-vector cosine alone cannot establish useful transfer.
5. **Controls/alternatives.** Raw CE, oracle plus source mean, oracle zero mean,
   source-subject-centered L2 logistic readout (C=1, no scaling/tuning), self-center,
   two frozen FM representations, direct scalar readout, all/K16/K4/K1, single-
   class K8, and eight wrong-source means. Five draw seeds are 666..670, without
   replacement; the same indices serve every estimator. K8 labels construct a
   diagnostic stress test only. K1 self-centering is N/A: all features collapse
   to the source mean. Class composition, sampling error, source-size weighting,
   finite-sample offsets, classifier bias, readout retraining and acquisition
   confounds remain alternatives. All/K16/K4/K8 reuse unlabeled evaluation trials
   and are transductive; K1 uses the current trial alone.
6. **Decisions.** Report negative/inconclusive results; do not tune on outer
   tests. A positive oracle result establishes head-bias sensitivity, not an FM
   mechanism. Retain the collaboration hypothesis only when both thresholds
   and paired correct-minus-wrong controls pass; require both raw and self
   intervals above zero in every claimed calibration regime. Failure/inconclusive
   intervals block a strong claim. No new training framework is authorized.

Training reproduces `experiments.loso.run_identity_collab_stage1` CE with exact
native configuration, per-fold seeds 666/667/668, CPU shuffle generator,
epoch-zero state/RNG restoration, AdamW/cosine/clip 1, deterministic CUDA and
TF32 disabled. Initialization, every shuffle/dropout RNG position and retained
CE predictions are checked. Both source datasets, manifest hashes, EEG arrays,
labels, subjects and both UID arrays must exactly match Stage 0 and Stage 1
input manifests before dispatch. CBraMod is never imported or forwarded.

IFNet and EEGNet's affine head is checked against native logits (<1e-4).
ADFCNN natively returns LogSoftmax, which is nonlinear: its terminal convolution
is exactly affine over flattened penultimate features. The affine equality
invariant therefore uses its **pre-LogSoftmax scores**, and a second invariant
checks log_softmax(affine scores) against native outputs (<1e-4). Argmax is
unchanged. Reporting does not call normalized log-probabilities affine logits.
Native max-norm layers can mutate during eval, so extraction restores the trained
state and records both invariants. No head, backbone or projector weights persist.

Geometry reports source-only and all-trial variance R2 in raw student coordinates
and, separately, coordinate-standardized descriptive coordinates. All-trial
geometry and true target offsets are evaluation diagnostics, never fit inputs.
Vector R2 is 1-SSE/sum((true_offset-mean(true_offset))^2) across coordinates;
logit R2/correlation uses nine seed-averaged subjects. K1 cosine averages trials
against the true full-target offset; K1 logit MAE uses that same reference.

Only idle physical GPUs 1/2/4, >=8 GiB free, nice >=10, three workers maximum;
all numerical and PyTorch intra/inter-op thread counts are one, loader workers
zero. Existing inputs are read directly from the validated Stage 1 cache; no new
physical model-input caches are written. External fold predictions/diagnostics,
checksums, run plan and logs use
`/data1/llx/BigSmallcollab/results/loso/student_center_shift_audit_v1/`.
Reports use `require_report_output` in real checkout
`results/student_center_shift_audit_v1/`. Complete groups require 27 unique folds;
means weight subjects within seed then seeds equally. Paired intervals use
Student-t over nine subjects after seed averaging, in percentage points, with
positive/zero/negative counts; intervals are descriptive and unadjusted.
Missing/incompatible completion evidence fails rather than silently retraining.

```
/home/lixinli/anaconda3/envs/mirepnet/bin/python -B -m unittest -v tests/test_student_center_shift_audit.py
nice -n 10 /home/lixinli/anaconda3/envs/mirepnet/bin/python -B -m diagnostics.student_center_shift_audit --phase smoke --gpus 1 --workers 1
nice -n 10 /home/lixinli/anaconda3/envs/mirepnet/bin/python -B -m diagnostics.student_center_shift_audit --phase run --gpus 1 2 4 --workers 3
```

The smoke is one complete 100-epoch fold and is reused by the full sweep after
identity checks. It gates full dispatch on CE parity and all diagnostics. Only
this document, the diagnostic module and its tests are new source files. No
staging, commit or push is permitted during this concurrent session.
