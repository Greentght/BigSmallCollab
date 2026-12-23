# Stage 0-EA: matched frozen CBraMod and NeuroGPT supplement

This fixed audit asks whether per-subject Euclidean Alignment (EA) suppresses
subject-associated frozen features and improves cross-subject task decoding.
It adds four readouts on each of the four Stage 0 broadband datasets: 16 cells.
The existing Stage 0 MIRepNet EA/no-EA pairs supply four additional comparison
rows, without re-extraction or retraining. No backbone, classifier head, montage
adapter or pretrained tensor is fine-tuned. Linear diagnostic probes are the
identical Stage 0 probes. This is a frozen representation intervention, with
no large/small model collaboration claim or authorization for Stage 1 training.

## Fixed design and interpretation

The observed failure motivating this supplement is Stage 0's strong subject-ID
decodability alongside weaker LOSO task decoding. The falsifiable hypothesis
is that subject-specific second-order EEG statistics contribute to this gap:
whitening those statistics should lower identity association and improve LOSO
task accuracy. The only changed operation within each model/readout pair is EA
on its raw canonical input. The no-EA control is the retained Stage 0 cell,
with identical sources, labels, ordering, windows, weights, native adapters,
readouts, probe seed and fitting rules. The native adapters are never modified.

Before examining new test results, the descriptive joint prediction is lower
subject-ID accuracy and subject R², with positive LOSO accuracy difference.
A paired subject bootstrap interval wholly above zero strengthens the task
improvement evidence for these subjects. Identity reduction without LOSO gain
does not support the proposed unlocking effect. Report adverse and mixed cells,
within-subject accuracy, fingerprints and all other required metrics. There is
no module/hyperparameter selection based on these outer-test diagnostics.
One seed (666), small subject sets, montage adapters, nonlinear normalization,
changed amplitude scale and possible useful task-covariance removal remain
alternative explanations. The joint trend cannot establish that suppression
of identity *caused* a task improvement. MIRepNet's EA placement differs, so
between-FM differences also do not isolate the choice of EA placement.

## Historical CBraMod EA inspection

`diagnostics/run_cbramod_apply_ea_teachers.py` was inspected read-only. It uses
`CBraModAdapter.ea_pad_per_subject`, with `apply_EA=True`, independently on each
subject's full unlabeled trials, after 250→200 Hz resampling, 0.3–75 Hz filtering
and the 60 Hz notch. Its prepared inputs then bypass a second preprocessing
pass. That historical experiment **fine-tunes** matched CBraMod LOSO teachers
on BNCI2014004/BNCI2015001, seed 666, 50 epochs, AdamW lr=1e-4, batch=64.
The retained `results/diagnostics/eeg_distill_batch_b_20261105/report.md` reports
subject-mean balanced accuracy 74.4676→78.4491% (+3.98148 pp; paired bootstrap
95% interval −1.66725 to +10.9034) on 004 and 59.1667→68.9167% (+9.75 pp;
+6.70833 to +13.2917) on 5001. These are historical fine-tuned teacher BA
results, not frozen-feature task accuracy, and are not joined into this audit.

## Source and EA contract

Import `load_source` directly from `diagnostics/frozen_fm_identity_audit.py`.
The source provenance and row-aligned y/subject/trial/sample UIDs must exactly
match each retained non-EA manifest/cache. All sources are the verified
`/data1/llx/<dataset>/wide_fre_band/` versions, with no new download or export.

| Dataset | Session | Subjects / trials | Canonical input |
|---|---|---|---|
| BNCI2014001 | 0train | 9 / 1296 | left/right hand; first 1000 points at 250 Hz |
| BNCI2014004 | 3test | 9 / 1400 | left/right hand; first 1000 points at 250 Hz |
| BNCI2015001 | 0A | 12 / 2400 | feet/right hand; SciPy FFT 512→250 Hz then first 1000 |
| AlexMI | 0, run 0 | 8 / 320 | feet/right hand, rest excluded; MNE 512→250 Hz, first 750 + repeat first 250 |

EA is placed on this **canonical 1000-sample, 250 Hz broadband signal before
either model-specific preprocessing pipeline**. AlexMI retains three seconds
plus a repeated first second; it is not four independent recorded seconds.
Using a common placement avoids the rank deficiency introduced by CBraMod's
001 CAR, while retaining that CAR exactly afterward. It also keeps the model
adapters unchanged. This is an explicitly allowed broadband-before-resampling
placement, distinct from the historical CBraMod post-filter EA experiment.

For each subject u, separately, with N_u trials X_i of shape C×T:

```
R_u = sum_i (X_i X_i^T / T) / N_u
R_u = Q diag(lambda) Q^T                 # symmetric float64 eigh
epsilon_u = 1e-10 * trace(R_u) / C
W_u = Q diag(max(lambda, epsilon_u)^(-1/2)) Q^T
X_i_EA = W_u X_i
```

There is no extra temporal centering or trace normalization. The small relative
eigenvalue floor is numerical protection, not a tuned shrinkage parameter.
Validate finite float32 output and max-absolute error of average spatial
covariance versus I ≤1e-4 for **every subject**, or fail. Singular sources that
cannot achieve this check fail instead of silently changing the claim.
Record each covariance, symmetric inverse square root, eigenvalue range,
epsilon, clipping count, fit-row/input hashes and post-EA covariance/error in
the external feature manifests. Whitening is asserted at this placement;
later filters, CAR and trial normalization need not preserve covariance I.

The retained MIRepNet Stage 0 `_EA` helper uses `np.cov` per trial (temporal
centering and T−1 normalization), whereas this supplement explicitly checks
the requested uncentered XXᵀ/T convention above. Its existing results are kept
with their actual implementation. Both placement and covariance convention
therefore limit comparisons of EA effect sizes *between* foundation models;
each individual EA/no-EA pair still matches its own source and frozen encoder.

EA receives no task labels and pools no covariance across subjects. It uses
each subject's *full unlabeled trials, including evaluation trials*, so every
new cell is marked `preprocessing_transductive=True`. A target trial may affect
its own subject's transform, but cannot affect another subject's transform.
Fingerprint results are conditional on full-subject EA and do not demonstrate
K-only deployment.

## Frozen extraction and metrics

Use Stage 0's `build_frozen`, `pool_cbramod`, `pool_neurogpt` and the actual
`evaluate_features` function object. Import the metric implementation; do not
copy it. Keep `.eval()`, all parameter gradients disabled and `torch.no_grad()`.
Verify full model state hashes before/after and against Stage 0 before forward.
Official pretrained weights resolve strictly under `/data1/llx/pre_weight/`.

| EA variant | Matched no-EA Stage 0 variant | Readout |
|---|---|---|
| cbramod_ea_spatial_preserve | cbramod_spatial_preserve | C×200, mean of four time patches |
| cbramod_ea_global_mean | cbramod_global_mean | 200, mean electrodes and patches |
| neurogpt_ea_global_mean | neurogpt_global_mean | 40, mean two chunks ×27 tokens |
| neurogpt_ea_flatten | neurogpt_flatten | 2160, concatenate chunks/tokens/features |

CBraMod retains Stage 0 native LOSO preprocessing: resample to 200 Hz,
configured filtering/notch, normalization and scale (including 001 CAR),
and no second native EA. NeuroGPT retains per-trial/channel temporal z-score,
the official 22×22 channel matrix on 001, or the identical **untrained frozen
seed-666 C→22 montage convolution** on the other datasets, and two 500-sample
chunks. No random downstream classifier supplies features.

All variance, enrichment, subject-ID, within/pooled/LOSO task, subject-centering,
inductive subspace-erasure and K=8/16 fingerprint metrics use the exact Stage 0
implementation and seed 666. Accuracies/BA are 0–100%; R²/ratios/cosines are
unitless. Fold-trained StandardScaler + RidgeClassifier(alpha=1, lsqr,
tol=1e-5, max_iter=2000) are unchanged. LOSO/within-subject accuracy weights
subjects equally. Subject-ID averages five stratified random-trial folds.
Fingerprint draw hashes must match retained Stage 0. Descriptive global
variance scaling is not used by the probes. Erasure fits training subjects
only; EA and subject-mean centering retain their transductive scope.

## Execution, verification and output

Only physical GPU **1** is authorized. The CLI rejects any other visibility
before initializing CUDA, uses Stage 0's nvidia-smi utilization/free-memory and
nice checks, and records its GPU snapshot. It never changes unrelated jobs.
Numerical backend and PyTorch intra/inter-op threads are one, loader workers
zero, and the process runs with nice 10. One process extracts/probes sequentially.

```bash
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  nice -n 10 /home/lixinli/anaconda3/envs/mirepnet/bin/python -B \
  -m unittest -v tests/test_frozen_fm_ea_audit.py
nvidia-smi --id=1 --query-gpu=index,utilization.gpu,memory.free --format=csv
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  nice -n 10 /home/lixinli/anaconda3/envs/mirepnet/bin/python -B \
  -m diagnostics.frozen_fm_ea_audit
```

Tests cover per-subject covariance I and symmetric inverse sqrt, zero influence
between subjects including target/source isolation, explicit own-trial
transduction, trial order, invalid/rank-deficient input, exact full metric and
prediction parity, source/cache integrity, GPU restriction and exact deltas.
`--phase extract`/`evaluate` and explicit `--datasets` are supported. A process
lock protects the new cache. Completed caches require exact identity/checksum
matches; partial or incompatible caches fail without overwriting. The CLI
checks the complete Stage 0 CSV/JSON, frozen implementation hashes, feature
manifests, row IDs, retained evaluations and prediction checksums before use.

All new feature/prediction NPZ and feature/evaluation/resource manifests are
under `/data1/llx/BigSmallcollab/cache/frozen_fm_ea_audit_v1/`. No datasets or
model weights are copied or stored in the checkout. Reports use
`experiments.storage.require_report_output` in the real checkout directory
`results/frozen_fm_ea_audit_v1/`:

- `summary.csv`: the 16 new EA cells and full Stage 0 metric columns.
- `summary.json`: completion count, configuration, provenance, all metrics,
  comparisons, paired subject LOSO differences/2000-bootstrap 95% intervals,
  notes and limitations.
- `comparison_ea_vs_no_ea.csv`: 20 paired rows including four retained MIRepNet
  pairs, no-EA/with-EA values and unrounded differences for subject-ID accuracy,
  subject R², subject/task variance ratio, LOSO accuracy, within accuracy and
  K=16 fingerprint 1NN accuracy. Accuracy differences are percentage points.

Only 16/16 new cells and 20/20 comparison rows represent completion. Source
design stays in this document; executed outcomes and source identities stay
in the reports/manifests. Results remain unstaged. This task explicitly forbids
git add/commit/push and editing any existing repository file.
