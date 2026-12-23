# Universal Brain EEG AP-FT pilot

## Conservative calibration-only tuning (`cv_tune_v1`)

The follow-up keeps the exact encoder, AttentivePool(768, 8), linear classifier,
preprocessing and TwoPhaseCosine optimizer schedule. The diagnosed issue is too
few probe updates before unfreezing and an unnecessarily long/high-LR full-FT
phase. The falsifiable prediction is better final-epoch generalization within
calibration when the probe is longer and encoder LR/budget are smaller. No
architecture, LoRA, EA, module, loss, clipping or class-weight change is tested.

Selection uses seed 666's canonical 30% calibration split on binary 001 and 004
only, all nine subjects each. Each subject uses
`StratifiedKFold(3, shuffle=True, random_state=666)`. The loader uses canonical
source metadata and the actual shared 30/70 index splitter, then indexes only
calibration EEG rows. Full-file integrity hashes and labels needed to construct
the outer partition are verified; outer-test EEG is never materialized by the
CV loader. Every inner fold freshly fits EegPreprocessor's RobustScaler on its
inner-train trials only. Those tensors/statistics are shared across candidates
within that fold. All candidates reset initialization, shuffle and dropout RNG
to the same seed streams (666, 100669 and 40667). Inner validation is evaluated
only after the fixed final epoch; it never selects epochs or stops training.

| Candidate | Probe epochs | Probe LR | Encoder LR | Total epochs |
|---|---:|---:|---:|---:|
| C0_default | 3 | 0.0005 | 0.0001 | 40 |
| C1_p10_lr3e5_e30 | 10 | 0.0005 | 0.00003 | 30 |
| C2_p10_lr1e5_e30 | 10 | 0.0005 | 0.00001 | 30 |
| C3_p15_lr3e5_e40 | 15 | 0.0005 | 0.00003 | 40 |
| C4_p10_plr1e3_lr3e5_e30 | 10 | 0.001 | 0.00003 | 30 |

All candidates keep batch 16, weight decay .05, probe weight decay 0, gradient
clip 1 and label smoothing .1. Rank the equal-weight mean of fold means within
subjects, subject means within each dataset, then the two dataset means, using
Balanced Accuracy (%). Break exact ties by higher 001 CV score, fewer total
epochs, then candidate order (simpler probe first). The external preregistration
is frozen before workers start. Keep C0 if it wins; negative/inconclusive tuning
is reported without adding candidates after looking at test data.

The uniform **batch 16** decision is frozen before evaluation. 001 has 43
calibration trials (3 updates/epoch); 001-4 has 86 (6); 004 has 36–48 (3);
5001 has 60 (4); AlexMI has 12 (1). `drop_last=False` handles both a partial
last batch and a calibration set smaller than the batch. Batch 8 would give
AlexMI 2 updates/epoch and change its optimizer schedule, so this round keeps
one shared batch setting. The actual 004 session follows the existing runner's
canonical source configuration (`session_3` -> `3test`), rather than relabeling it
as `2train`.

CLI overrides `--lr`, `--probe-epochs`, `--probe-lr`, `--weight-decay` and
`--label-smoothing` enter the resolved training dictionary and identity digest.
Omitting them retains the original dictionary and frozen schema-1 pilot code
fingerprint. `configs/models/universal_brain_identity_v1.json` lists the exact
reviewed additive runner/YAML byte hashes eligible for this compatibility rule;
other source changes use their real hashes and fail historical identity reuse.
New completion records retain actual `execution_code_sha256` separately. Any
new override flag uses the actual execution source identity, even if explicitly
given its default value. No existing completion or report is rewritten.

Run the dedicated Python with `-B -m experiments.finetune.dispatch_universal_brain
--stage cv`, then `-m experiments.finetune.tune_universal_brain --action summarize`.
Freeze the decision before `dispatch_universal_brain --stage formal`. Each stage
admits at most three workers on distinct nonzero GPUs at 0% utilization with
at least 20 GiB free, with a 10-second launch stagger and shared resource lock.
Each worker keeps all numerical backend/PyTorch threads at one and DataLoader
workers at zero, and launches with `nice -n 10`. Existing unrelated work is
untouched. All subprocess exit codes and admission snapshots are retained.

CV completions/diagnostics and NPZs use the external `results`/`cache` trees
under `universal_brain_pilot_v1/cv_tune_v1`; reports use the real checkout
`results/universal_brain_pilot_v1/cv_tune_v1/cv_summary.{csv,json,md}`. A tuned
winner gets separate `tuned_v1` formal artifacts and all five datasets across
666/667/668. Otherwise only missing 5001/AlexMI cells extend `pilot_v1`.
The comparison is a selected-recipe performance comparison, not a causal
architecture/module ablation. Pretraining-overlap caveats below still apply.

This integration uses `facebookresearch/universal-brain`, release
`facebook/universal-brain-base`, EEG modality. It provides a new standalone
foundation-model reference; it makes no claim about large/small-model knowledge
transfer. No existing baseline is changed. This pilot is not a causal ablation
of AP, pretraining, or model size.

## Implementation and environment

Use `/home/lixinli/anaconda3/envs/universal_brain/bin/python -B`. The environment
was cloned from `neuralbench`: Python 3.12.11, PyTorch 2.6.0+cu124,
universal-brain 0.1.1, neuralbench/neuraltrain/neuralset 0.5.0. Pytest 8.3.5 was
added to this dedicated environment to execute the requested checks.

The upstream reference is read-only at
`/data1/llx/BigSmallcollab/cache/upstream/universal-brain`. The only official
weight copy is `/data1/llx/pre_weight/universal_brain/base/`; override its
**directory** with `UNIVERSAL_BRAIN_WEIGHT`. The real release's safetensors size
is 521,567,528 bytes. Validation works during the download; smoke/train print
`waiting_for_weights` without training or failing. Custom encoders and small
synthetic release directories are supported by the classifier for testing.
The runner intentionally requires the complete official base-sized release.

There is a real dependency mismatch: neuraltrain 0.5.0 declares torch >=2.10
and torchtitan >=0.2.2,<0.3. The provided torch 2.6 lacks
`torch.nn.attention.varlen`, and TorchTitan is not installed. `compat.py`
therefore temporarily overrides only `TitanTransformer.build` during the
**official** `universal_brain.load_encoder(directory, device='eeg', progress=False)`
call. The override is restored even on exceptions. It implements only the
released noncausal, no-position-embedding Titan configuration, with Llama3
RMSNorm (eps 1e-5), bias-free Q/K/V/output projections, SwiGLU (hidden size
2048 for width 768), residual blocks, and PyTorch SDPA. All-valid batches execute
the blocks and final RMSNorm together on `(B,S,D)`; partially masked batches
retain the per-sequence valid-token fallback. Outputs preserve the input dtype.
It preserves
parameter names and shapes. The official loader still verifies all required
encoder/tokenizer tensors; no permissive partial load is introduced.

An independent test executes the official TorchTitan 0.2.2 block classes and
neuraltrain `_titan.py` CPU forward, removing unavailable import plumbing only.
It compares state dictionaries, masked/empty-row outputs and input gradients.
The reference wheel is retained outside the checkout at
`/data1/llx/BigSmallcollab/cache/upstream/torchtitan-0.2.2/`.
Real-weight tests additionally verify every encoder tensor against safetensors,
600/800-sample token grids, and frozen/full-encoder backward passes.
CPU float32 and CUDA bf16-mixed tests compare the batched fast path with the
masked per-sequence path, including input and parameter gradients. The CUDA
smokes exercise three frozen-probe epochs and one full-encoder update on the
official weights. This verifies the compatibility SDPA backend; it does not
establish equivalence to torch 2.10's varlen CUDA implementation.

The classifier is the official `PretrainedEncoder` (EEG encoder parameters:
85,371,520), followed by the installed `neuralbench.modules.AttentivePool(D, 8)`
and `Linear(D, C)`. There is one learnable query, no preceding token averaging,
and no additional MLP/LayerNorm. It returns `(features[B,768], logits[B,C])`.
Freezing changes `requires_grad`, preserving the upstream training-mode behavior;
unfreezing never releases parameters already permanently frozen upstream.

## Verified source windows and channel order

The runner checks manifest file sizes/hashes, source shape, labels, trial UIDs,
source-row ordering, sample rates and broadband filter provenance. It also
validates metadata/legacy mappings when their file records exist. Stored
inclusive endpoints are excluded when constructing half-open model windows.

| Source | Stored post-cue interval, inclusive | Source shape | Source filtering | Sessions | Paper crop | 200 Hz samples |
|---|---|---|---|---|---|---|
| BNCI2014001, shared by 001-4 | [0,4] s | 5184 x 22 x 1001 at 250 Hz | continuous Raw 0.1–75 Hz, before epoching | 0train, 1test | [0.5,3.5), source `125:875` | 600, six 0.5-s patches |
| BNCI2014004 | [0,4.5] s | 6520 x 3 x 1126 at 250 Hz | export 0–120 Hz | 0train, 1train, 2train, 3test, 4test | [0.5,4.5), source `125:1125` | 800, eight 0.5-s patches |

Both crops fit exactly. There is no 4.5-s boundary deficit, padding, temporal
shift, or truncation of the requested paper duration. The 001 manifest records
`dataset_event_interval_s=[2,6]` (trial clock), `moabb_tmin_s=0`, null tmax,
and 1001 points; the cue-relative span is four seconds. The 004 manifest has
`paradigm_tmin_s=0`, null tmax; trials.csv agrees on tmin and leaves tmax blank.
Its 1126 points establish the inclusive endpoint at 4.5 seconds. These are not
claims that null tmax fields explicitly contain a boundary.

001 explicitly lists its ordered channels:
`Fz FC3 FC1 FCz FC2 FC4 C5 C3 C1 Cz C2 C4 C6 CP3 CP1 CPz CP2 CP4 P1 Pz P2 POz`.
004 records a channel count rather than names; the registered native MOABB
BNCI order is `C3 Cz C4`. Its units are described as MOABB output, **expected
microvolts**, rather than an independent voltage calibration. 001 explicitly
records microvolts and a Raw-volts multiplier of 1e6. These provenance limits
are preserved in validation reports.

Other native orders:

- BNCI2015001 (13): `FC3 FCz FC4 C5 C3 C1 Cz C2 C4 C6 CP3 CPz CP4`.
- AlexMI (16): `Fpz F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8`.

`montage.py` resolves all names case-insensitively against MNE's
`standard_1005` (also verifies `standard_1020`). It creates an `Info`, applies
the montage to convert its native frame to **head coordinates**, then applies
`neuralset.extractors.channels.fsaverage_head_to_mni()`. Outputs are MNI305
metres. Applying that head transform directly to native montage MRI coordinates
would be incorrect. Every channel is finite and nonzero; unknown/duplicate
channels raise. Exact per-channel coordinates are written to validation.json.
The tests cover 22/3/13/16 channels, including FZ→Fz, FCZ→FCz, CZ→Cz,
CPZ→CPz, PZ→Pz, POZ→POz and FPZ→Fpz. Positions are template coordinates,
not measured individual electrode positions.

## Preprocessing and its fidelity boundary

The installed `EegExtractor` applies references, notch, bandpass, resampling,
then `sklearn.preprocessing.RobustScaler().fit_transform(raw._data.T).T` to a
whole recording; it caches scaled float32 data as float16 and clamps extracted
windows to ±20. RobustScaler defaults are per-channel median centering and
25th–75th percentile IQR scaling, with sklearn's zero-scale handling.

The epoched implementation retains the operations and defaults while making
statistics strictly calibration-only:

1. Drop an optional inclusive endpoint, convert exported microvolts to volts.
2. Apply MNE zero-phase FIR mains notches. Match neuralset's harmonic expansion:
   at 250 Hz this means 50, 60, 100 and 120 Hz, not just the two fundamentals.
3. Reuse verified 0.1–75 Hz source filtering for 001/001-4/5001/AlexMI. Apply
   MNE's 0.1–75 Hz FIR to 004's 0–120 Hz export.
4. Filter each epoch separately with 40 s reflection at each end. No neighbouring
   epoch supplies padding. This avoids the 0.1-Hz FIR being longer than a 3–4-s
   epoch and avoids MNE FIR-length exceptions. Scratch memory is bounded by
   processing at most 16 epochs together.
5. Resample each trial with MNE's default FFT resampling to 200 Hz; require exact
   whole 100-sample patches (600 or 800 samples).
6. Fit sklearn RobustScaler to calibration epochs' pooled time samples, with
   native channels as features. Freeze those median/IQR values. Transform
   validation/test with them, independently of evaluation batch composition.
7. Emulate the official float32→float16-cache→float32 rounding in memory and
   clamp to [-20,20]. No physical model-input cache is created.

Calibration-only scaling and epoched reflection are deliberate adaptations.
They are **not numerically identical to fitting an extractor on continuous
held-out recordings**. Existing 001 source bandpass precedes the new notch;
004 is already exported with its own 0–120 Hz filtering. Continuous source
filter history cannot be undone. Therefore `neuralbench_ext` matches task
windows, subject partition, readout and scheduler, with recorded preprocessing
and requested training differences; it must not be presented as an exact
bitwise paper reproduction. Per-cell provenance retains scaler centers/scales
and explicitly sets `continuous_preprocessing_equivalent=false`.

## Two-phase training and selection

`configs/models/universal_brain.yaml` owns this model's parameters independently
of all CE/KD recipes. All five tasks have explicit fewshot entries; only 001-4
and 004 enable neuralbench_ext (other entries explicitly say unsupported).

- AdamW, 40 total epochs by default, numerical/DataLoader threads 1/0.
- `neuralbench_ext` keeps the official batch size 64: approximately 2,880–3,600
  training trials give 45–56 updates/epoch (57 if a partial last batch is needed).
  Every `fewshot` dataset entry explicitly uses batch size 16, matching this
  framework's LaBraM fewshot configuration. Subject-wise 30% calibration sets
  contain only 36–48 trials for binary 001/004: batch 64 would collapse to one
  full-batch update/epoch, while batch 16 gives approximately three updates.
  Four-class 001-4 has 86 calibration trials and six updates/epoch at batch 16.
- Epochs 1–3: freeze encoder, AP + linear head train, peak lr 5e-4, requested
  weight decay 0.
- Epoch 4 onward: release encoder, peak lr 1e-4, weight decay .05. Keep the same
  optimizer, including frozen encoder parameters from the beginning.
- Use installed `TwoPhaseCosine(probe_lr=5e-4,pct_start=.1)`, stepped after every
  optimizer update. Warmup is `max(1,round(.1*n_phase_steps))`; cosine uses the
  official phase boundaries. Gradient norm clipping is 1. CUDA uses bf16-mixed
  autocast, CPU float32.
- Short runs of at most three epochs are explicitly **probe-only**. The single
  phase uses the same `_shape` formula and never divides by zero. Smoke defaults
  to four epochs, exercising both phases with one batch of two training trials.
- Label smoothing .1; balanced class weights are computed from calibration
  labels only, with upstream's missing-class handling (weight 1 for absent classes).
  NeuralBench uses one-hot CE targets; preserve that weighted soft-target loss
  normalization for neuralbench_ext. Fewshot uses ordinary integer-label CE.

Two requested settings differ from installed NeuralBench 0.5.0:

| Setting | Installed LP-FT motor-imagery preset | Requested pilot |
|---|---|---|
| Probe weight decay | .05 inherited from default AdamW | 0 |
| Early stopping | val/bal_acc, max, patience 10 | val_loss, min, min_delta .0001, patience 10 |
| Selected checkpoint | val/bal_acc maximum | val/bal_acc maximum |
| Precision | generic default 32-true | bf16-mixed on CUDA |

There is no optimizer-state reset at the phase boundary. Synthetic tests match
every scheduler step against the installed scheduler, including tiny sets.
Validation stopping and checkpoint selection are tested separately. Resume
restores model, optimizer, scheduler, DataLoader shuffle generator and CPU /
current-device CUDA / NumPy / Python RNG. Interrupted training matches an
uninterrupted dropout run exactly in the mock test.

## Protocols

**neuralbench_ext** loads all sessions for all nine subjects, all four classes
of Tangermann2012Review or both classes of Leeb2007Brain. It calls installed
`SklearnSplit(split_by='subject', valid_split_ratio=.2, test_split_ratio=.2,
valid_random_state=33, test_random_state=33)` on string-sorted subjects. The
fixed one-based partition is train 1,2,4,5,6; validation 3,8; test 7,9. Default
model seeds are 0,1,2. Max epochs is 40. Subject subsets are rejected to prevent
silently changing the paper partition. Test data never enters selection.

**fewshot** reads `configs/protocols/fewshot_fixed.yaml`, calls
`data.loso_source.load_dataset_subjects(dataset,[subject])`, then the actual
`experiments.distill.run_fewshot_structure_kd._split_subject(...,.3,.7)`.
It preserves canonical labels, `(subject,local trial)` sample UIDs and trial
UIDs, and verifies both split disjointness and uniqueness. Default seeds are
666,667,668. Current sessions remain 001/001-4 0train, 004 2train, 5001 0A.
All inputs are canonical 1000 samples at 250 Hz, giving 800 samples at 200 Hz.
The independent shuffle generator uses seed+100003; after model construction,
the single-model dropout stream uses seed+40001 from the fixed protocol.
Evaluation uses the fixed final epoch, never a held-out validation/test score.
`--epochs` can set an explicitly recorded alternative fewshot training budget;
this AP-FT recipe is not a matched-budget causal comparison against legacy CE.

AlexMI has three real seconds at 512 Hz. The existing verified
`/data1/llx/AlexMI/wide_fre_band` manifest records continuous .1–75 Hz order-4
Butterworth IIR, microvolts, 480 x 16 x 1537 samples. The runner checks its
legacy-row pairing, uses that broadband EEG, and preserves the canonical
right-hand/feet labels and UIDs. It follows the canonical 512→250 Hz
resampling, first 750 samples + repeat first 250 samples, **before** Universal
Brain preprocessing. The resulting four seconds include one repeated second.
It does not substitute the LaBraM pilot's three-second-only AlexMI window or
its physical-source UID strings. Canonical split UIDs are tested against the
shared splitter on all five tasks and all three default seeds. LaBraM and
all45 are not assumed to have identical AlexMI signal/UID policies.

## Storage, integrity and commands

Per-cell completion/provenance/JSON predictions and temporary training/best
states live under `/data1/llx/BigSmallcollab/results/universal_brain_pilot_v1/`.
Hub-compatible NPZ predictions/features live under the project's external
`cache/universal_brain_pilot_v1/` tree. Each cell's artifact root uses the Hub
`dataset/universal_brain/{subject}_{seed}_{cal|val|test}.npz` convention and
contains logits, feats, y, uid, sample_uid, trial_uid and split_policy. Paths
are exposed in completed.json; `collab.artifacts.load(..., root=cell_cache_root)`
can consume them. Full encoder/optimizer checkpoints and validation-best
weights are removed only after metrics, identities and exported predictions
are verified and completion is saved. Completed readers never require those
removed weights and refuse silent retraining when identity/predictions are
missing or changed. No existing experiments are pruned.

All outputs use the storage validators. Summaries/validation reports use the
checkout's real `results/universal_brain_pilot_v1/<tag>/<protocol>/` directory.
Summary CSV/JSON/Markdown includes per-subject scores, requested seed/subject
coverage, source/config identities, Accuracy (%), Balanced Accuracy (%), and
unscaled kappa. Aggregation equally averages subjects within each seed, then
seeds; incomplete grids remain blank. neuralbench_ext's pooled-window scores
are also retained externally. Different recipes within a dataset cannot be
silently aggregated. Smoke cells have a separate `smoke_` tag and never enter
normal summaries.

```bash
PY=/home/lixinli/anaconda3/envs/universal_brain/bin/python
$PY -B -m experiments.finetune.run_universal_brain --action validate --protocol neuralbench_ext
$PY -B -m experiments.finetune.run_universal_brain --action validate --protocol fewshot
$PY -B -m experiments.finetune.run_universal_brain --action smoke --protocol fewshot --datasets BNCI2014004 --subjects 0 --seeds 666
$PY -B -m experiments.finetune.run_universal_brain --action smoke --protocol neuralbench_ext --datasets BNCI2014004 --seeds 0
$PY -B -m experiments.finetune.run_universal_brain --action summarize --protocol fewshot --tag pilot
# Authorized pilot example; never use GPU 0 for these runs:
$PY -B -m experiments.finetune.run_universal_brain --action train --protocol fewshot --datasets BNCI2014001-4 --subjects 0 --seeds 666 --gpu 3 --tag pilot_v1
# Resume with exactly the same training identity:
$PY -B -m experiments.finetune.run_universal_brain --action train --protocol fewshot --datasets BNCI2014001-4 --subjects 0 --seeds 666 --gpu 3 --tag pilot_v1 --resume
```

Use one process per GPU worker. CUDA admission shares the existing resource
lock, inspects utilization first, enforces the 8 GiB free-memory guard and
shared 10-worker limit, permits saturated GPUs only below three compute
processes, and waits for pending workers to register CUDA. A resource-only
process-argv reservation makes this pilot visible to existing controllers;
resource decisions are recorded separately from numerical training identity.
No GPU jobs were launched for the implementation checks.

## Pretraining-overlap disclosure

The public pretraining recipe includes Tangermann2012Review and Leeb2007Brain.
The released base model says it uses only a subset of pretraining studies;
config.json does not identify actual training subjects. Upstream intends to
exclude NeuralBench test subjects, but this release's exclusion is not
independently established here. Within-subject random fewshot test trials are
not protected by upstream's subject holdout. Reports explicitly record
potential overlap and do not claim unseen-pretraining test data. No inference
is made that BNCI2015001 or AlexMI is necessarily absent merely because their
mapping is not identified in this audit.

References inspected: [official repository](https://github.com/facebookresearch/universal-brain),
installed NeuralBench 0.5.0 downstream_wrappers/defaults/motor_imagery YAMLs,
modules.py, pl_module.py, callbacks.py and utils.py; neuraltrain encoder.py,
optimizers/base.py and models/_titan.py; neuralset EEG/channels/splitting code;
and the local paper's pretraining-overlap section. Per-run source hashes and
package versions are retained in provenance.

## Verification results

The focused test command is:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 nice -n 10 /home/lixinli/anaconda3/envs/universal_brain/bin/python -B -m pytest -o cache_dir=/tmp/pytest_cache tests/test_universal_brain.py
```

It covers montage coordinates/case, exact attentive readout, real and synthetic
checkpoints, official scheduler parity, tiny calibration, frozen/unfrozen
backward/update behavior, calibration-only scaling and test-batch invariance,
all-session source/crop validation, all five canonical split UID policies over
three seeds, resume RNG equality, validation selection, storage restrictions,
artifact/metric integrity and incomplete-summary behavior.

Existing config/runner/final-DML/LaBraM/storage tests were also run: 48 passed,
two existing config-loader tests failed. Both failures were reproduced with
this integration's config/registry edits removed **in memory**, without editing
the checkout: the config-directory inventory expects only eight old files,
and distill_mi currently expands four datasets while its assertion expects five.
These unrelated files/tests were preserved. See the generated verification
report in results/universal_brain_pilot_v1 for final test counts, commands,
validation findings and bounded CPU smoke completions.
