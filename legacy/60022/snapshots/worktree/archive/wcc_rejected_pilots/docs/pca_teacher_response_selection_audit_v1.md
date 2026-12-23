# PCA teacher response selection audit v1

Hypothesis: calibration trial directions of a frozen foundation teacher identify
student PCs with held-out MI signal beyond variance ordering and shuffled-teacher
alignment. This diagnostic evaluates that mechanism before adding a training loss.
Frozen sources: MIRepNet B1/B6 and CBraMod B1; teacher ranks 4/8/16. Students:
IFNet/EEGNet, epochs 10/100, BNCI2014001 subjects 0–8, seeds 666/667/668.

Replay native 100-epoch CE through `ce_rng_replay.build`, verifying frozen source,
ordered splits and final predictions. Preserve native batches, optimizer, cosine
schedule and RNG streams. Epoch 10 is a requested pre-distillation snapshot, not
an added CE optimizer warmup. Save/restore all model tensors (including eval-time
maxnorm), modes and RNG around inspection. Official frozen teacher tensors must
match canonical weights; use calibration-only MIRepNet EA and no CBraMod per-set EA.

Fit shared float64 centered/scalar-RMS SVD on 43 calibration trials only (rank 42).
Response is squared projection of a student left singular vector into teacher
left singular subspace. Five nonidentity row permutations use a deterministic
calibration-only seed; mean five Spearman values for the null, first permutation
for classification. All selection and weighting decisions precede test projection.

Prespecified controls: raw k=8/16 variance, high-response, low-response and shuffled
selection; full and soft response Ridge; k=16 whitened equivalents; epoch-100
native-head filtering. `NativeFilter_Full` additionally separates removing the
calibration-orthogonal test residual from selecting PCs. All weights are fixed,
Ridge alpha=1, whitening epsilon=1e-6, softmax temperature=.1; no tuning.
Squared label correlations and test-relevance top/bottom-eight groups are explicitly
post-hoc evaluations and never influence classification. With full sample-space
student rank, mean response is necessarily rT/42 for both real and shuffled teachers;
this mean alone cannot validate the hypothesis.

Before results: the descriptive mechanistic gate requires positive paired lower
95% CI for real-minus-shuffled Spearman AND high16 whitened accuracy over each of
low16, shuffled16 and variance16. Preservation versus native requires paired lower
CI >=0 (zero noninferiority margin); crossing zero is inconclusive. Report every
context, negative findings and all arms. These exploratory pointwise CIs have no
multiplicity correction and authorize no method selection from test results.
Weighting/whitening changes Ridge regularization; post-hoc success does not by
itself imply a useful training interaction or causal knowledge transfer.

Aggregate seeds within each subject, then average nine subjects; paired t intervals
use df=8 and t=2.306004. Keep small provenance, spectra, per-PC diagnostics, selected
indices/weights, fitted-array hashes and predictions externally. Features, PCA
bases and model weights remain ephemeral. Reports are unstaged under checkout
`results/pca_teacher_response_selection_audit_v1/`.

Run unit tests first with `/home/lixinli/anaconda3/envs/mirepnet/bin/python -B -m
pytest -q tests/test_pca_teacher_response_selection_audit.py`, then run
`nice -n 10 /home/lixinli/anaconda3/envs/mirepnet/bin/python -B -m
diagnostics.pca_teacher_response_selection_audit`. The script sets every required
CPU backend limit before numerical imports, sets PyTorch intra/inter-op=1 and uses
the shared utilization-first `select_device()` with the 8 GiB memory guard. A
pre-existing plan is an error, preventing silent overwrite or retraining.
