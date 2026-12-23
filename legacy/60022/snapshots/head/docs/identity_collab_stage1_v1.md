# Identity-aware frozen-FM collaboration: Stage 1

This is a new matched cross-subject LOSO family, not a relabeling of historical
CE. The user explicitly requests seeds 666/667/668 also for 001; its current
historical baseline uses 0/1/2. The fixed source is broadband BNCI2014001
(0train, two classes, 22 electrodes, 1296 trials) and BNCI2014004 (3test,
two classes, 3 electrodes, 1400 trials). Every held-out subject is evaluated
only after the fixed final epoch. No test-based tuning, model selection, or
combination of modules is authorized by this experiment.

## Six-point mechanism rationale, fixed before Stage 1 test inspection

1. **Observed problem.** Stage 0 associates frozen official CBraMod features
   strongly with subject identity. Distillation could transmit acquisition or
   subject nuisance to the small model. Association does not prove harmful
   interference; the pretrained encoder can also contain useful task signal.
2. **Falsifiable hypotheses.** Path 2 asks whether reducing within-class
   association with continuous frozen features improves held-out task accuracy
   more than discrete-subject and random-vector penalties. Path 1 asks whether
   a continuous unlabeled fingerprint permits useful adaptation to an unseen
   subject, with performance depending on the correct subject fingerprint.
3. **Exact operations.** Path 2 minimizes CE + lambda times macro within-class
   centered linear CKA on the native pre-classifier representation. Frozen
   global-mean features are training-fold standardized; singleton classes are
   omitted and constant classes contribute zero. Lambda is zero at epochs 1–5,
   0.04/0.08/0.12/0.16/0.20 at 6–10, then 0.20. The sample-Gram implementation
   is algebraically equivalent to the requested feature-matrix formula.
   No FM gradient, classifier, additional inference parameter, or FM test
   forward exists. Path 1 fits StandardScaler and full-SVD PCA (up to 64
   components) exclusively on the eight source subjects, then L2-normalizes
   each projected trial. For each source trial, sample 16 distinct other
   same-subject trials afresh each epoch, normalize their mean, apply element
   dropout 0.1 (inverted scaling), Gaussian jitter SD 0.05, and renormalize.
   A 32-hidden-unit ReLU MLP produces per-channel gamma/beta, with its last
   layer exactly zero. Forward hooks act after IFNet stem.power (64 channels),
   EEGNet pooling3 (16), and ADFCNN backbone (8), preserving native dropout
   locations. ADFCNN's native convolutional classifier spans the terminal map;
   its returned flattened representation is the equivalent classifier input.
4. **Predicted observations.** Path 2 should reduce both within-class FM CKA
   and source-subject-onehot CKA without destructive CE/auxiliary gradient
   conflict. Path 1 should outperform the matched CE and should lose accuracy
   under wrong-subject and zero fingerprints. K16 accuracy should be stable
   across the five prespecified unlabeled draws. Useful FM collaboration
   requires a benefit specific to FM signals; an auxiliary regularization gain
   shared by random vectors or discrete IDs does not establish FM transfer.
5. **Controls and alternatives.** Five trained conditions: ce_matched,
   path2_cka_fm, path2_ctrl_onehot (raw eight-dimensional onehot),
   path2_ctrl_random (per-trial Gaussian, seed 666, source-fold standardized),
   and path1_film_fm. The same FiLM model has four evaluations:
   path1_film_transductive (all unlabeled target trials), path1_film_k16
   (mean of five accuracies, draw seeds 666–670), path1_ctrl_wrong_subj
   (mean of eight accuracies, one full-source-subject fingerprint each), and
   path1_ctrl_zero_fp (zero input, learned adapter biases retained).
   This is **eight evaluated conditions**, despite the request's arithmetic
   description of seven. All explicitly named controls are retained. PCA
   standardization, generic regularization, loss scale, session confounding,
   finite-sample CKA bias, extra adapter capacity, and pretraining overlap are
   alternative explanations. Zero fingerprint does not remove the learned
   adapter. The first FiLM layer initially has zero gradient because the final
   layer is zero; the final layer must receive finite nonzero gradients.
6. **Decision rules.** Report negative and inconclusive results. Path 2 is
   supported as a useful identity filter only if its paired accuracy change
   versus CE is positive with a subject-level 95% interval above zero, source
   FM and onehot CKA decrease, and gains exceed both controls. Path 1 support
   requires a positive paired change versus CE and positive paired causal
   contrasts against wrong-subject and zero inputs; report the K16 contrast
   separately. Descriptive unadjusted intervals across nine subjects do not
   justify universal claims or automatic module retention. No combined method
   is retained without subsequent incremental controls. Any conclusion based
   on these outer tests is final evaluation/post-hoc description, not tuning.

## Matched protocol and diagnostics

Native YAML LOSO entries are read and explicitly checked: 100 epochs, AdamW,
epoch-end cosine, LR 0.001, gradient norm clipping 1.0. IFNet uses batch 16,
WD 0.01, native order-5 filtfilt filterbank 4–16/16–40 Hz. EEGNet/ADFCNN use
batch 32, WD 0.0001, native order-4 zero-phase Butterworth 8–32 Hz. Inputs
are the same first 1000 native 250-Hz samples as Stage 0, with no EA.
All eight source subjects' trials are used; no internal split changes the
training budget. Epochs 1/10/50/100 diagnostics use a deterministic subset of
up to eight source-training trials per subject/class, never target EEG or
labels. Names cka_fm_val and cka_subject_onehot_val denote this explicitly
recorded **descriptive training subset**, not independent validation. No
diagnostic makes a selection. First-batch CE/CKA parameter-gradient cosine
and unweighted/effectively weighted auxiliary/main norms are recorded for
the three CKA conditions. CE and FiLM also record both source CKA diagnostics.
Diagnostic and epoch-zero forwards restore buffers, constrained weights and
CPU/CUDA RNG so they do not perturb training.

Every fold/seed reconstructs the native student with the same seed. FiLM
initialization forks and restores CPU RNG and does not touch CUDA RNG.
Fingerprint sampling, dropout, jitter and K16 draws use independent NumPy
generators. A dedicated CPU torch.Generator(seed) draws one randperm per
epoch, with the same batch/update counts across conditions. Initial native
weights, training-mode epoch-zero logits and consumed RNG must match CE
bit-for-bit; every epoch's batch-order hash and native CPU/CUDA RNG positions
must also match. These hashes and actual resolved values are retained in each
result. Deterministic PyTorch/CuDNN and disabled TF32 are fixed for the family.

## Storage, execution, and reporting

Only the new module, runner, tests, and this document are source changes.
Existing source/config/model files are read only. Per the user's explicit
isolation instruction, do not stage, commit or push this change during the
parallel session.

Before any training, source file checksums are validated by the canonical LOSO
loader. Both frozen feature NPZ checksums and manifests, complete EEG array
hash, exact trial count, subject/label arrays, physical/sample UIDs, class
mapping, per-subject class counts, and Stage 0 frozen-state equality must
match. No reorder or alignment fallback is allowed. The exact frozen
manifest SHA256 and feature bytes are retained in run provenance. CBraMod is
never imported, instantiated or forwarded by the Stage 1 runner.

Prepared native inputs and training-only PCA transforms are under
`/data1/llx/BigSmallcollab/cache/identity_collab_stage1_v1/`. Frozen features
remain at their original Stage 0 paths. Predictions, histories, diagnostics,
checksummed manifests, logs, executed plans and small terminal RNG completion
records are under
`/data1/llx/BigSmallcollab/results/loso/identity_collab_stage1_v1/`.
Completed folds require retained prediction/completion evidence; missing or
incompatible evidence fails instead of triggering retraining. Student weights
and optimizer states are not retained after completion. The separate two-epoch
smoke subtree cannot be read as full-sweep evidence.

```bash
/home/lixinli/anaconda3/envs/mirepnet/bin/python -B -m unittest -v tests/test_identity_collab.py
nice -n 10 /home/lixinli/anaconda3/envs/mirepnet/bin/python -B -m experiments.loso.run_identity_collab_stage1 --phase smoke --gpus 0 --workers 1
nice -n 10 /home/lixinli/anaconda3/envs/mirepnet/bin/python -B -m experiments.loso.run_identity_collab_stage1 --phase run --gpus 0 4 8 --workers 3
/home/lixinli/anaconda3/envs/mirepnet/bin/python -B -m experiments.loso.run_identity_collab_stage1 --phase report
```

The coordinator inspects GPU utilization and the 8-GiB memory guard before
dispatch, exposes exactly one of physical GPUs 0/4/8 to each persistent worker,
and runs at most three workers at nice >=10. It does not change unrelated jobs.
All numerical backend and PyTorch intra/inter-op thread limits are one before
numerical imports; there are no data-loader workers. A nonblocking coordinator
lock prevents duplicate dispatch. A failed worker stops this coordinator's own
children, leaving all other jobs alone.

Reports use require_report_output and the real checkout
`results/identity_collab_stage1_v1/{summary.csv,summary.json,per_subject.csv}`.
Only complete three-seed/nine-subject groups receive aggregate numbers. First
average subjects equally within each seed, then seeds equally. Paired
comparisons average seeds within subject before differences; uncertainty is a
two-sided Student-t 95% interval across nine subjects, without a multiple-test
correction. Report accuracy and balanced accuracy separately on a 0–100 scale,
differences in percentage points, positive/zero/negative subject counts, both
metrics' intervals, and all three FiLM causal contrasts. K16/wrong-subject
metrics average individual evaluation accuracies, not logits or pooled votes.
Retained logits, predictions, K16 trial IDs and wrong-source IDs support exact
recalculation. Runtime and parameter counts document the extra adapter cost;
the cached FM extraction cost belongs to Stage 0. The final report command
prints the full comparison table even when the sweep is incomplete.
