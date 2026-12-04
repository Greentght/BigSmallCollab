# Frozen FM identity/task diagnostic, Stage 0

This audit tests whether official frozen encoders expose subject identity more
readily than motor imagery information, and whether unlabeled trial means are
repeatable subject fingerprints. It creates reusable embeddings for future FiLM
conditioning and CKA diagnostics. It does not train or select either Stage 1
method. All choices below are fixed before inspecting audit task results.

## Sources and frozen representations

Use `diagnostics/frozen_fm_identity_audit.py` and the mirepnet Python environment.
The raw input contract follows `data.loso_source.load_dataset_subjects` for BNCI
and the verified broadband branch of `fixed_fewshot.data_for` for AlexMI.

| Dataset | Selected session | Subjects / trials | Task labels | Raw window |
|---|---|---|---|---|
| BNCI2014001 | `0train` / historical `session_T` | 9 / 1296 | left hand=0, right hand=1 | first 1000 samples at native 250 Hz |
| BNCI2014004 | `3test` / `session_3` | 9 / 1400 | left hand=0, right hand=1 | first 1000 samples at native 250 Hz |
| BNCI2015001 | `0A` / `session_A` | 12 / 2400 | feet=0, right hand=1 | SciPy FFT resample 512→250 Hz, first 1000 |
| AlexMI | `0`, run `0`; rest excluded | 8 / 320 | feet=0, right hand=1 | MNE resample 512→250 Hz, first 750 + repeat first 250 |

Every source comes from `/data1/llx/<dataset>/wide_fre_band/`, including the
already verified AlexMI broadband export. Source manifests verify file hashes;
trial UIDs preserve physical identity and ordering. BNCI sources retain 0.1–75,
0–120, and 0.1–75 Hz respectively; AlexMI retains 0.1–75 Hz. These are exported
passbands. AlexMI's 1000-point input is **3 seconds plus a repeated second**, not
four independent seconds of recorded EEG. This matches the current broadband
few-shot loader and must remain visible in reports and future reuse.

| Variant | Extraction | Dimension |
|---|---|---|
| `cbramod_spatial_preserve` | pretrained backbone before `proj_out`, average four temporal patches, concatenate native electrodes | C×200 |
| `cbramod_global_mean` | same backbone, average electrodes and temporal patches | 200 |
| `mirepnet_no_ea` | 8–30 Hz order-4 zero-phase Butterworth, inverse-distance pad45, `mlm_mask` pooled encoder output | **256 in the actual official checkpoint** |
| `mirepnet_ea` | same operation, with per-subject EA before pad45 | **256** |
| `neurogpt_global_mean` | per-trial/channel temporal z-score, channel map, two 500-point chunks, mean over 2×27 encoder tokens | 40 |
| `neurogpt_flatten` | same encoder, concatenate chunk/token/feature axes | 2160 |

There are 24 cells, counting both requested NeuroGPT readouts. MIRepNet's
checkpoint projection is `[256,128,1,1]` and its transformer width is 256.
The requested 128-dimensional pooled output does not match this official
checkpoint. The script infers and verifies its true width; it never introduces
random width-changing encoder layers or silently truncates features.

CBraMod uses its resolved **LOSO** native adapter preprocessing with
`skip_preprocess=False` because the audit supplies raw broadband epochs, rather
than already prepared inputs. This is MNE 250→200 Hz resampling and the configured
filters, notch, CAR, and scale. In particular 001 has CAR; 004/5001 have no CAR.
AlexMI uses its resolved defaults. The full resolved configuration is recorded.
Neither model's randomly initialized downstream classifier contributes features.

NeuroGPT on 001 verifies the physical source electrode order and uses the
official fixed 22×22 matrix. For other montages its native `C→22` convolution,
including bias and max-norm rule, is **random, untrained, frozen, seed 666**.
Its state hash is retained. Those cells audit an official encoder behind an
untrained montage adapter and must not be treated as a validated native-montage
pretrained model. The native loader strictly verifies every encoder tensor.
MIRepNet similarly checks complete official embedding/transformer coverage.
Models stay in `.eval()` with all gradients disabled and `torch.no_grad()`.
The full model/buffer state is hashed before and after extraction for equality.

## Fixed probes and formulas

All probes use training-fold `StandardScaler` and L2 `RidgeClassifier(alpha=1,
solver='lsqr', tol=1e-5, max_iter=2000, fit_intercept=True, class_weight=None)`.
There is no PCA, tuning, parallel CV, or label-dependent feature selection. A
probe reaching its iteration cap fails. Seed 666 and shuffled stratified five
folds are fixed for subject-ID, pooled task, and within-subject task CV.
Subject-ID and pooled task average five fold accuracies. Within-subject task
uses each subject's out-of-fold predictions and weights subjects equally.
LOSO trains on all other subjects and weights held-out subjects equally.
Accuracy and balanced accuracy are reported on a 0–100 scale. The subject-ID
chance is 100/S and task chance is 50%. There is one seed, not three-seed evidence.

Variance decomposition uses a separate **descriptive global** coordinate
z-score, never supplied to probes. Let T=Σᵢ‖zᵢ−μ‖² and B(g)=Σg n_g‖μ_g−μ‖².
Then subject R²=B(subject)/T and task R²=B(class)/T. Within-subject task R² is
Σs,c n_sc‖μ_sc−μ_s‖² / Σs,i∈s‖z_i−μ_s‖². The subject/task ratio uses the two
global R² values. Null subject R² averages 50 independent permutations of
subject labels across trials, preserving counts, with seed 666; enrichment is
observed/null. Undefined ratios are JSON null, not fabricated zeroes.

Subject-mean centering subtracts every subject's mean over all its unlabeled
trials. Compare pooled task five-fold CV before/after this operation. Centered
LOSO is explicitly **`transductive_subject_centering`**, using the held-out
subject's unlabeled evaluation trials. Within-subject centering should leave a
linear classifier with intercept essentially unchanged; it is a numerical
sanity check and does not establish independent task/identity subspaces.

Inductive erasure fits scaling and weighted between-subject centroid PCA only
on LOSO training subjects. For standardized training centroids μ_s, SVD rows
are √n_s(μ_s−μ_train). Remove r=min(S_train−1,8) top right singular vectors,
capped by numerical rank. Transform both training and test with the unchanged
training scaler and projection z→z−(zV)Vᵀ; fit the Ridge probe on projected
training data without a second scaler. No held-out subject statistics enter this
erasure. The EA input variant nevertheless retains its explicitly transductive
raw-data preprocessing; “inductive” describes the erasure/probe fit, not EA.

Fingerprints sample two disjoint K-trial subsets per subject without labels or
class balancing, for K=8 and 16, repeated 50 times with a fresh seed-666 RNG per K.
L2-normalize each **raw embedding mean**. Average diagonal query/gallery cosine,
all off-diagonal cosine, and query→gallery nearest-cosine subject accuracy.
Every subject needs at least 2K trials. Draw hashes and repeat-level scores are
retained; all variants use identical draws on aligned trial order. Correlated
draws are not independent subjects. Full-subject EA uses evaluation covariances
and makes its fingerprint results conditional on a full-subject unlabeled
preprocessing fit; they cannot establish a deployable K-only EA fingerprint.

## Evidence, interpretation, and reuse

Per-cell external `probe_predictions.npz` retains row-aligned predictions,
fold IDs, task/subject labels, and trial UIDs. `evaluation.json` retains fold and
subject scores, 2000-resample subject bootstrap LOSO accuracy intervals,
repeat-level fingerprint scores, runtime, and feature-manifest identity.
Subject bootstrap uncertainty is descriptive for these subjects and this seed.
The manifest includes the source manifest/files, source array and trial hashes,
official weight and montage hashes, actual encoder width, preprocessing,
implementation/config hashes, frozen-state evidence, software, and GPU snapshot.

Interpret strong identity CV, subject variance enrichment, and successful
fingerprint retrieval as convergent **association** evidence. Compare task LOSO
to 50% and to within-subject task performance; report contradictory cells rather
than assuming every FM is task-weak. Probe regularization and representation
dimension affect comparisons. Session/acquisition nuisance, montage, class
imbalance, shared pretrained data, or random projections remain alternative
explanations. This audit cannot verify pretrained dataset overlap or demonstrate
cross-session subject identity. Subspace erasure may remove shared task signal;
a task improvement alone is not a causal proof of identity interference.

Stage 1 is a separate decision: FiLM would test useful subject-conditioned
adaptation, while CKA debiasing would test whether reducing identity association
improves held-out task performance. Fit any diagnostic/probe used for tuning on
calibration/internal validation only. Do not choose modules, losses, ranks, or
hyperparameters from these outer-test audit scores. Positive/negative/inconclusive
evidence and incremental controls must precede any combined method claims.

## Execution and storage

Inspect `nvidia-smi`, choose one low-utilization GPU with at least 8 GiB free,
and launch (replace the visible physical index if necessary):

```bash
CUDA_VISIBLE_DEVICES=8 nice -n 10 /home/lixinli/anaconda3/envs/mirepnet/bin/python -B \
  -m diagnostics.frozen_fm_identity_audit
/home/lixinli/anaconda3/envs/mirepnet/bin/python -B -m unittest -v \
  tests/test_frozen_fm_identity_audit.py
```

Numerical backend and PyTorch intra/inter-op threads are 1; no loader workers.
The CLI validates GPU visibility, utilization, free memory, and nice level.
It never modifies other jobs. `--phase extract` and `--phase evaluate` allow
separate extraction/probing; `--datasets` supports explicit subsets. A process
lock prevents concurrent cache mutation. Existing caches/results require exact
manifest/config/implementation and checksum matches; mismatches fail instead of
overwriting. Partial-family caches require inspection after interruption.

Reusable arrays are exclusively under
`/data1/llx/BigSmallcollab/cache/frozen_fm_audit_v1/<dataset>/<variant>/features.npz`.
Each contains float32 `[N,D]` features, labels, zero-based subjects, physical trial
UIDs as pickle-free Unicode arrays, and sample UIDs. Object arrays are rejected
by the hashing helper because their pointer bytes are not a stable identity.
Reusers must validate `manifest.json` and its SHA256 before
using arrays, and preserve the recorded preprocessing/transduction limits.
Canonical pretrained weights stay under `/data1/llx/pre_weight/`.

`experiments.storage.require_report_output` exports `summary.json` and
`summary.csv` to the real checkout `results/frozen_fm_identity_audit_v1/`.
Reports are updated after each completed dataset and state completed/expected
cell counts; only 24/24 is the full audit. Generated results remain unstaged.
Only this design document, the new diagnostic module, and its unit tests are
included in the audit's commit.
