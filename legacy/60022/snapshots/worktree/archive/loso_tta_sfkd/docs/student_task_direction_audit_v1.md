# Student versus frozen teacher task-direction geometry, v1

This fixed post-hoc diagnostic asks whether a frozen teacher's cross-subject
class direction generalizes to an unseen subject more consistently than a
native small student's direction. It does not select a loss, module, teacher,
hyperparameter, or architecture. Stronger alignment alone is not evidence that
knowledge can be transferred usefully. Noise, scale, coordinate choice,
representation dimension, pretraining overlap, and classifier training remain
alternative explanations.

The only new source files are this document,
`diagnostics/student_task_direction_audit.py`, and its unit test. Existing source,
configurations and concurrent jobs remain untouched. No Git staging, commit or
push is authorized for this session.

## Fixed protocol and identities

BNCI2014001: 1296 trials, 22 channels; BNCI2014004: 1400 trials, 3 channels;
both nine subjects, left hand=0/right hand=1, canonical first 1000 samples at
250 Hz. Sources must be the verified `/data1/llx/<dataset>/wide_fre_band/`.
The canonical loader validates source-file hashes. Before dispatch, compare
complete source manifests and EEG hashes, class mapping/counts, labels,
zero-based subjects, physical trial UIDs and sample UIDs against all four frozen
feature caches. Verify feature-file checksums, manifest hashes, actual dimensions
and retained frozen-state equality. Fail on mismatches; never join/reorder rows.

IFNet/EEGNet/ADFCNN, seeds 666/667/668, eight-source-subject training and one
held-out subject, 100 fixed epochs. Read and validate Stage 1's resolved native
LOSO configuration: AdamW LR .001; batch 16/WD .01 for IFNet, batch 32/WD .0001
for EEGNet/ADFCNN; cosine at epoch end; clipping norm 1. Native IFNet uses the
order-5 4–16/16–40 Hz filtfilt filterbank; others native order-4 zero-phase
8–32 Hz filtering. Per-fold seed reset, dedicated CPU shuffle generator and
native dropout streams exactly follow `run_identity_collab_stage1.py` CE.
Where available, verify retained Stage 1 CE initial state, epoch-zero forward,
every epoch's shuffle/dropout RNG, and final native logits/predictions.

`student_native` reuses read-only Stage 1 input caches after manifest, config,
preprocessing-code and exact row-identity validation. `student_ea` applies the
exact `frozen_fm_ea_audit.per_subject_ea` to canonical broadband EEG before native
preprocessing. EA uses each subject's complete unlabeled trials, including the
target: **preprocessing_transductive=True**. Verify the complete EA evidence
against retained Stage 0-EA evidence. All additional input caches are external.
MIRepNet's existing EA cache uses its original native EA/filter order; the
student and CBraMod supplement use the specified broadband-before-preprocessing
EA. This difference remains part of each teacher's retained identity.

Each fold measures epoch 0 and epoch 100 in eval/no-grad. Inspections restore
all model tensors (including eval-mutated max-norm weights), module train/eval
flags, Python/NumPy/CPU/current-device CUDA RNG. Native CE trajectory parity is
checked against retained anchors where present. No foundation model is built
or forwarded: all four teacher representations are loaded read-only.

## Exact metrics and coordinate systems

For each subject v, d_v = mean(H|v,y=1)-mean(H|v,y=0). Compare d_target with
the mean of the eight source **unit** directions. Cosine is clipped to [-1,1];
angle is arccos(cosine) in degrees. Pairwise source angle is the mean of 28
individual angles, not the angle of the mean cosine. Zero directions fail as
undefined. Report both raw and source-standardized coordinates; StandardScaler
fits only source trials (population SD, constant-feature scale 1).

Student penultimate features and equivalent affine head are exact native
classifier inputs. IFNet/EEGNet outputs are affine; ADFCNN's convolution spanning
the terminal feature map is an equivalent flattened linear head followed by
LogSoftmax. Check affine versus native pre-LogSoftmax scores, then normalized
scores versus native outputs, each max absolute error <1e-4. In standardized
coordinates use the equivalent covector w_std = sd_source*(W1-W0), not an
unchanged raw-coordinate weight. Native and oracle-centered classification
accuracy are unchanged by this coordinate representation.

Twenty fixed seed-666 stratified split-half repetitions use disjoint complete
partitions within each target class, identically for every representation and
student seed on the same target trials. Report mean cosine (a reliability
indicator, not a strict mathematical ceiling for cross-subject cosine).
Within-class spread is sqrt(mean_i ||H_i-mu_target,y_i||²); SNR is ||d||/spread.
Norm max/min is over all nine subject task norms in the current fold's common
coordinate system. Identity basis is the numerical-rank SVD span of the eight
source centroids minus their equal-subject mean, at most rank seven. Target
identity overlap is ||V.T*(d_target/||d_target||)||, a norm fraction, not its
square. Target trials enter neither scaler nor identity basis.

Native CE accuracy uses the trained student's existing head. Oracle centering
uses that same head on H_test-mu_target+mu_train; it is an explicitly
transductive diagnostic, using no target labels for the mean. Target labels are
used only for final diagnostic geometry/accuracy and never training/selection.

Teachers: mirepnet_no_ea, mirepnet_ea, cbramod_spatial_preserve from Stage 0;
cbramod_ea_spatial_preserve from Stage 0-EA. Compute every geometry metric using
this same implementation and the identical nine subjects. The fixed Stage 0
source-only StandardScaler + RidgeClassifier(alpha=1, solver=lsqr, tol=1e-5,
max_iter=2000) yields raw and oracle-centered LOSO accuracies. Probe iteration
cap is an error. These probe accuracies are repeated alongside both geometry
coordinate systems; "raw" accuracy means uncentered evaluation. Teacher probes
and native CE heads have different training objectives; matching geometry does
not make their training protocols identical. Teachers have one deterministic
probe, not three independent training seeds.

## Resource discipline and retained evidence

Inspect nvidia-smi before dispatch. Only idle GPUs 0/2/5, no existing compute
process and 0% utilization, >=8192 MiB free; max three persistent workers,
nice >=10, exactly one visible GPU per worker. Wait if an unrelated process
appears before another fold. Never touch GPUs 1/4. CPU numerical backends and
PyTorch intra/inter-op threads are 1 before numerical imports; loader workers
are 0. Deterministic algorithms, deterministic CuDNN, disabled TF32. A
coordinator lock prevents duplicate launches. On failure terminate only this
coordinator's own children; never unrelated jobs.

Caches: `/data1/llx/BigSmallcollab/cache/student_task_direction_audit_v1/`.
Per-fold records, predictions, exact direction/basis/scaler/split-half evidence,
history, initial-state/terminal-RNG hashes, input/code identities and logs:
`/data1/llx/BigSmallcollab/results/loso/student_task_direction_audit_v1/`.
No student weights, optimizer states or resume checkpoints are saved.
Completed fold readers require retained identity and checksummed evidence;
missing/corrupt records fail rather than silently retraining. The one-fold
two-epoch smoke lives in a separate subtree and is excluded from reports.

```bash
/home/lixinli/anaconda3/envs/mirepnet/bin/python -B -m unittest -v tests/test_student_task_direction_audit.py
nice -n 10 /home/lixinli/anaconda3/envs/mirepnet/bin/python -B -m diagnostics.student_task_direction_audit --phase smoke --gpus 0 --workers 1
nice -n 10 /home/lixinli/anaconda3/envs/mirepnet/bin/python -B -m diagnostics.student_task_direction_audit --phase run --gpus 0 2 5 --workers 3
/home/lixinli/anaconda3/envs/mirepnet/bin/python -B -m diagnostics.student_task_direction_audit --phase report
```

## Reports and interpretation

`require_report_output` writes the real checkout's
`results/student_task_direction_audit_v1/{summary.csv,teacher_vs_student_comparison.csv,per_subject.csv,summary.json}`.
No generated reports are staged. Complete students require all 9×3 seed-folds
per dataset/model/condition; 324 full training folds total, each with two
snapshots and two geometry spaces. Incomplete aggregate metrics stay blank.
Average subjects equally within each seed, then seeds equally. Subject-level
95% Student-t intervals use nine subject means after seed averaging. Paired
teacher-minus-student differences match dataset, coordinate space and EA
condition, with positive/negative subject counts; intervals are descriptive,
unadjusted for multiple comparisons. Report both source-subject pairwise and
unseen-target alignment, reliability, SNR, overlap, native/oracle accuracy,
epoch-zero changes and compute cost. Console highlights 001/s1,s4 explicitly
use **zero-based** subject IDs (physical subjects 2 and 5).

A teacher is descriptively cleaner on a matched condition if its paired
unseen-target angle difference has an interval below zero, accompanied by
credible reliability/SNR and consistent subject signs. Disagreement between raw
and standardized spaces, weak target reliability, or intervals spanning zero
makes the prerequisite inconclusive. Lower angle alone neither warrants a new
module nor establishes transfer benefit. Report negative evidence and subject
exceptions. No final combination or causal claim follows from this audit.
