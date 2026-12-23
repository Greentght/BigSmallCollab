# Reproducibility and data preparation

## Evaluation protocol

For each dataset and subject, the fixed protocol uses a stratified random split with 30% of trials for calibration training and 70% held out for outer-test evaluation. Seeds are 666, 667, and 668. The reported primary metric is trial accuracy. Aggregate the subjects and seeds only after retaining subject-level and seed-level results. Do not use outer-test results for parameter selection.

The five task definitions are:

| Task | Source directory | Classes | Selected session | Source sampling |
|---|---|---:|---|---:|
| BNCI2014001 | `BNCI2014001/wide_fre_band` | 2 | `0train` | 250 Hz |
| BNCI2014001-4 | `BNCI2014001/wide_fre_band` | 4 | `0train` | 250 Hz |
| BNCI2014004 | `BNCI2014004/wide_fre_band` | 2 | `session_3` → `3test` | 250 Hz |
| BNCI2015001 | `BNCI2015001/wide_fre_band` | 2 | `session_A` → `0A` | 512 Hz |
| AlexMI | `AlexMI/wide_fre_band` | 2 | `0` | 512 Hz |

Each selected trial is converted to 1,000 samples at 250 Hz. BNCI2015001 is resampled. AlexMI is resampled, cropped to the first 750 samples, and padded by repeating its first 250 samples to retain the four-second input shape. These loader rules are encoded in the code and must not be changed without updating the protocol and source identity checks.

## Source layout

Set `BSC_DATA_ROOT` to the parent directory containing the four task directories above. Each broadband source directory is expected to contain:

- `manifest.json`, with source provenance, class mapping, and file records. BNCI file records require byte counts and SHA-256 values. AlexMI file records require SHA-256 values.
- `X.npy`, a trial-major array shaped `[trials, channels, samples]`.
- `labels.npy`, with one class name per row in `X.npy`.
- `trials.csv`, with at least `trial_uid`, `source_row`, `subject`, `session`, and `class_name`. The row order and labels must match `X.npy` and `labels.npy`. Some source manifests also use `subject_zero_based` or `label_id`.
- `legacy_row_mapping.csv` may be present for sources that preserve a verified historical row order.

The loader validates manifest hashes, class mapping, selected session, trial IDs, and row order before use. It does not synthesize a missing manifest or silently substitute another data version. A dataset acquisition and preprocessing record should state the source, download date or version, license, and any local preprocessing used to produce the broadband files.

## Pretrained weights

Set `BSC_PRETRAINED_WEIGHTS` to a directory containing the model checkpoint layout expected by the configuration, or set the individual variables `MIREPNET_WEIGHT`, `CBRAMOD_WEIGHT`, and `NEUROGPT_WEIGHT`. For 22-channel BNCI2014001 tasks, `NEUROGPT_CHANNEL_MATRIX` selects the author-supplied `tMatrix_value.npy`. It must be a finite 22×22 NumPy array with SHA-256 `a29357ce87f4dcaf757628b67f12728ac442d28a82da1807f171454de78e40a2`. The candidate does not distribute it, and the [upstream public README](https://github.com/wenhui0206/NeuroGPT) does not provide a direct download link. Obtain an authorized copy from the model provider or an existing authorized model bundle. Do not synthesize a replacement. Weights are not included in the repository.

MIRepNet input preparation runs in a CPU subprocess. `MIREPNET_PYTHON` selects that interpreter and defaults to the main interpreter. The helper environment requires NumPy 1.24.4, SciPy 1.11.4, and MNE 1.6.1, with the remaining project dependencies in [`requirements-mirepnet-preprocess.txt`](../requirements-mirepnet-preprocess.txt) and a compatible PyTorch install. The parent training process must run at nice level 10 or higher, for example with `nice -n 10`. Its input cache is written below `BSC_ARTIFACT_ROOT/cache`.

Do not assume weight availability grants redistribution rights. Check each upstream model release and checkpoint card.

## WCC-P and comparison boundaries

WCC-P and WCC use 100 epochs for teacher and student training. WCC-P computes CSP features from calibration trials only. Each calibration fold fits fourth-order zero-phase 8–13 Hz and 13–30 Hz filters, CSP spatial filters using the full four-second trial covariance, and log-variance features in four consecutive one-second windows. Binary classification uses class-versus-rest CSP for one class. Multiclass classification fits one-versus-rest CSP for each class. Each fold fits standardization and shrinkage LDA on the other two calibration folds, with equal class priors, then emits an out-of-fold probability for the true class in each of four windows. No scaler, CSP, or LDA parameter is fit on the held-out outer-test trials or labels.

For a student batch, the base window weight is teacher confidence `g=1-H(p)/log(C)`, with `p` the untempered teacher class probabilities. First, weights proportional to `g(1+a)` are normalized to preserve the original per-trial sum of `g`, where `a=1` for a teacher-correct window. Second, the correctly classified window mass is reallocated in proportion to `g(1+2r)`, where `r=clip((p_csp-1/C)/(1-1/C), 0, 1)`. Incorrect-window mass stays unchanged. This preserves correct, incorrect, and total mass. Zero-mass cases remain zero. The weighted KL denominator is the batch sum of the original `g` values.

The teacher backbone is fine-tuned for 100 epochs with its native label cross-entropy objective. A separate temporal probe is trained for 100 epochs on detached teacher features with labels. Probe gradients do not update the teacher backbone. The student is initialized from its native pretrained checkpoint and trained for 100 epochs with native label loss plus a window KL term. The KL temperature is 4 and the term is multiplied by the squared temperature. Its coefficient is zero for epochs 1–5, then ramps linearly to 0.5 in epochs 6–10. The low-shot probe and auxiliary-head learning rates use the recorded `max(1, 40 / calibration-trial-count)` multiplier. Teacher window targets and CSP weights are detached from the student gradient. The student backbone and temporal auxiliary head are updated. Inference combines the native and auxiliary raw class scores with equal 0.5 weights and folds the compatible readout into the native classifier. Exact hyperparameters are in the selected method entry and resolved plan.

The conventional `kd_offline` control uses a fine-tuned teacher trained for 10 epochs and a 100-epoch student. Its student parameters are matched to the corresponding `student_ce` entry. This teacher schedule differs from the 100-epoch teacher trajectory in WCC and WCC-P, so KD is a method reference rather than a teacher-budget-matched direct control. `wcc` is the direct no-CSP control. `teacher_ce_100` provides the independent 100-epoch teacher reference.

Calibration-set internal validation supports selection and diagnostics. Outer-test accuracy is reserved for final evaluation. Report the two protocols separately. The CSP mass-preservation and folded-score equality checks are implementation checks, not performance evidence.

## Run provenance

For every run, retain the resolved plan, actual imported environment, dataset/source manifest identity, train/test trial IDs, model and weight hashes, prediction file, metrics, and code identity. A reproducibility claim requires the same dataset version, source code, parameter entry, seed, model weights, and compatible runtime. Missing provenance must be reported as unknown rather than inferred.
