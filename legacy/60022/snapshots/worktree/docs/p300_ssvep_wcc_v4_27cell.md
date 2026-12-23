# Frozen MI-to-P300/SSVEP WCC Unified-Pack4 v4 transfer

This is a predeclared performance transfer experiment: three datasets ×
CBraMod/NeuroGPT/LaBraM × IFNet/EEGNet/ADFCNN, seeds 666/667/668. No
hyperparameter is selected using these datasets' outer tests. The original MI
data, parameter YAML, protocols and retained results are unchanged.

## Question, mechanism and controls

The motivating failure is that a pretrained MI-oriented teacher's flat trial
decision may transfer poorly to imbalanced ERP or periodic SSVEP tasks. The
falsifiable hypothesis is that a detached final-backbone class probe, shared
over physical temporal windows, supplies useful class information beyond
the native teacher classifier. The operation is directional teacher-to-student
class-axis KL at temperature 4 with detached confidence gates. The student
receiver is a time-shared pointwise linear classifier. Its time average is
mathematically an average-feature linear classifier, not evidence of temporal
localization. P300 one-token teachers cannot establish a temporal-transfer
mechanism; their target is trial-level final-feature information broadcast to
student windows.

Teacher CE, Student CE, native Direct fc KD and unconstrained Aux-FC Folded
provide the controls for teacher quality, ordinary supervision, native-logit
transfer and an additional train-time head. All methods share source,
chronological class-stratified few-shot masks, initialization, independent
native dropout streams, native batch/update counts, epoch budget and optimizer
values. Only declared KD/head terms differ. The teacher is not presumed better
than the student. No new stacked-module arm is introduced.

Calibration-only diagnostics record CE/KD losses, entropy/confidence gates,
aligned versus shuffled target KL (WCC), per-window KL and CE/KD gradient
norms/cosines. These are descriptive diagnostics, not fitted on the outer
test. Alternative explanations include an extra training head, head learning
rate, gradient clipping, class weighting, teacher confidence and optimization
regularization. This experiment does not isolate all of these alternatives.
Report negative and uncertain transfer explicitly. A cell supports retention
only when paired WCC-minus-CE and WCC-minus-both-KD-controls 95% intervals
exclude zero in the positive direction and gains have the same sign in all
three seed-level subject means. Otherwise the claim is negative or
inconclusive. These are reporting criteria, never a rule for retuning or
selecting a new recipe. No result authorizes stacking DML/DS/AT/CAM.

## Sources, splits and metrics

The only source entry point is `data.p300_ssvep_source.load_source`, verifying
SHA-256 of exported arrays, metadata, source MAT files and layout records.
Use `/data1/llx/<dataset>/wide_fre_band/` without modification. Few-shot masks
come directly from `split_dataset_fewshot`: first `max(1,floor(n*fraction))`
trials per subject/class, without shuffling or an additional random split.

| Dataset | Subjects | Channels | Native points/Hz | Session | Calibration |
|---|---:|---:|---|---|---|
| BNCI2014008 | 8 | 8 | 257/256 | 0train → native 0 | 5%, 210 trials/subject |
| BNCI2014009 | 10 | 16 | 206/256 | 0train → native 0 | 10%, 57 trials/subject |
| Nakanishi2015 | 10 | 8 | 1064/256 | all | 80%, 144 trials/subject |

P300 has Target=0, NonTarget=1. Every CE term, including detached teacher
probe CE, uses `n_cal/(K*bincount(y_cal))`, computed exclusively from
calibration labels. SSVEP uses unweighted CE. Class weights do not alter the
locked entropy-gated KL. No statistics cross trial boundaries in preprocessing.

Primary metric: Balanced Accuracy (%). Also report Accuracy (%) everywhere
and binary P300 AUROC (%) from the retained Target-versus-NonTarget score
difference. Average subjects equally within each seed, then the three seeds
equally. For paired two-sided unadjusted t 95% intervals, average seeds within
each subject first and pair subject differences. Report cell win/tie/loss with
strict comparisons. Overall rollups weight the 27 cells equally; AUROC applies
to the 18 P300 cells. Incomplete seed/subject sets remain blank.

## Physical time and preprocessing

Resample each trial with `scipy.signal.resample_poly` from native 256 Hz;
crop only the requested first physical interval. Filters use Butterworth SOS
and zero-phase `sosfiltfilt` along the same trial's time axis. EEGNet/ADFCNN
and P300 teachers use order 4; IFNet uses its native order-5 two-band bank.
No MI 8–32 Hz filter is applied.

| Models | P300 008 / 009 | SSVEP |
|---|---|---|
| IFNet | 250/200 points @250 Hz, bands .5–8 / 8–24 Hz, patch_size=25 | 1000 @250 Hz, 4–16 / 16–40 Hz, patch_size=125 |
| EEGNet, ADFCNN | 250/200 @250 Hz, .5–24 Hz | 1000 @250 Hz, 4–40 Hz |
| NeuroGPT | 250/200 @250 Hz, .5–40 Hz, trial/channel z-score | 1000 @250 Hz, source broadband 1–70 Hz, trial/channel z-score |
| CBraMod | 200/160 @200 Hz, .5–40 Hz, per-trial CAR, divide µV by 100 | 800 @200 Hz, source broadband 1–70 Hz, CAR, divide by 100 |
| LaBraM | 200/160 @200 Hz, .5–40 Hz, divide µV by 100 | 800 @200 Hz, source broadband 1–70 Hz, divide by 100 |

For CBraMod/LaBraM only, right-pad 009's 160 physical samples to 200 with
40 zeros **after** filtering/scaling. No ERP time stretching occurs. They
receive `[B,C,1,200]` on P300 and `[B,C,4,200]` on SSVEP. CBraMod uses its
native flattened final-backbone head with dropout .5. LaBraM uses the existing
flattened CLS-plus-patch readout and dropout .5. Channel names are uppercased
for the canonical LaBraM montage; sample/channel order is preserved.

NeuroGPT keeps the published 22-channel pretrained EEG-Conformer trunk and
six Transformer layers. Its explicit short-ERP option uses one 250/200-point
chunk producing `[B,11,40]` / `[B,7,40]`. The task-specific flattened MLP
input adapts to those real token counts. SSVEP and existing MI defaults keep
two 500-point chunks, `[2B,27,40]`, and the original 2160-dimensional MLP
input. The default encoder still rejects short chunks unless explicitly enabled.

## Exact teacher probe and receiver

`UnifiedPack4TeacherProbe` detaches final representations immediately:

- CBraMod: final `[B,C,P,200]` → `[B,P,C*200]`.
- LaBraM: final `fc_norm` output `[B,1+C*P,200]`; discard CLS for the probe
  only, retain channel order, reshape to `[B,P,C*200]`. The native CE head
  still consumes CLS and patch tokens.
- NeuroGPT: concatenate its real per-trial encoder tokens in chunk order.

For `T_tok >= 4`, right-pad to `4*ceil(T_tok/4)` and pack contiguous tokens
into four windows before the shared Linear readout. SSVEP CBraMod/LaBraM have
exactly four physical tokens. For `T_tok == 1`, return `[B,K,1]` directly;
never invent three empty bias-only windows. `WindowClassCAMKDLoss`'s existing
adaptive pooling broadcasts that valid singleton to the student's four pooled
windows. Native MI behavior is unchanged.

The student WCC head remains exactly one pointwise Conv1d, then time averaging.
Aux-FC uses a free flattened Linear at the native classifier input. Both use
alpha=.5 at inference and are literally folded into the existing classifier.
Preserve ADFCNN's native LogSoftmax and verify both raw linear scores and final
native outputs. IFNet materializes its classifier's max-norm constraint before
folding. Every completed folded run must have maximum absolute difference
strictly below 1e-4, zero differing predictions, zero additional parameters,
zero additional inference FLOPs, unchanged module types/state shapes and no
retained inference hooks. Failed gates cannot become completed results.

All arms use full FP32 arithmetic: disable both CUDA matmul and cuDNN TF32
before training and inference. A calibration-only preflight on RTX 3090
showed that approximate TF32 convolutions could exceed the absolute 1e-4
folding threshold despite identical predictions. Its original frozen manifest
and smoke logs are retained in `preflight_revisions/`; no formal result or
test-based parameter selection preceded this precision correction.

Preflight also checks a real optimizer/backward step for every model. The
YAML epsilon is written as `1.0e-8` so PyYAML resolves it as a float; an
earlier JSON-style `1e-8` spelling was rejected by AdamW before any training
epoch. That failed launch and its frozen identity are retained separately.

## Locked recipes and execution

`configs/methods/p300_ssvep_wcc_v4_27cell.yaml` contains parameters only.
Each method owns an explicit model/optimizer entry; no method inherits another
method's active recipe. All training uses 100 epochs, epoch-end cosine decay,
epsilon 1e-8, betas .9/.999, clip norm 1, label smoothing 0.

| Model | Optimizer | LR | WD | Batch |
|---|---|---:|---:|---:|
| CBraMod | AdamW | .0003 | .1 | 16 |
| NeuroGPT | AdamW | .0005 | .01 | 16 |
| LaBraM | AdamW | .0003 | .1 | 16 |
| IFNet | AdamW | .001 | .01 | 16 |
| EEGNet | Adam | .001 | .0001 | 32 |
| ADFCNN | Adam | .001 | .0001 | 32 |

The LaBraM optimizer above is the user's explicit matched transfer recipe;
its existing model YAML's .001/.01 and 20-epoch defaults are not used or
modified. CBraMod uses the MI WCC native .0003/.1 recipe. Scaling choices
are frozen here before any outer-test result is used.

Direct/Aux/WCC: KD weight .50, T=4, entropy gate on, warmup/ramp 5/5.
Aux-FC head LR is native 1×. WCC preserves MI v4 exactly: auxiliary label CE
0, alpha .50, head LR multipliers IFNet=.4 / EEGNet=20 / ADFCNN=20,
probe AdamW LR .0003 / WD .10 / clip 1, head/probe LR scale
`max(1,40/n_cal)`. Current calibration sizes all exceed 40. Head seed offset
910007, probe offset 920003. The fixed protocol's independent model offsets
and dropout offset 40001 are preserved; LaBraM uses teacher offset 0. Shuffle
offset 100003 uses a dedicated CPU generator. Head/probe initialization
preserves CPU and current-device CUDA RNG. No global reseeding touches
another GPU.

Architecture audit correction: the requested 009 shape `[B,8,40]` is not
produced by the native pretrained operations at 200 input samples. The exact
token count is `floor((200 - 25 + 1 - 75)/15) + 1 = 7`. Preserve 200 physical
samples and these seven real tokens; do not alter pooling, stretch the ERP,
or invent an eighth feature token. Pack7 pads one token to eight total before
forming four nonempty windows. This is an explicitly documented correction
to the estimated shape, not a tuned parameter change.

There are 84 `(dataset,subject,seed)` groups. Each trains three teachers,
three Student CE baselines and 27 KD conditions: **2,772 formal trainings**.
Teacher CE+detached probe trains once; pre-update same-epoch trial logits and
window maps are reused by all three students. Each arm retains the canonical
teacher prediction SHA-256, independently audited against its CE reference.
Nine extra 100-epoch zero-KD WCC runs (first subject, seed 666, each
dataset/student) must reproduce Student CE logits exactly and have zero
differing predictions. Full inference folding is checked on every test trial
of every folded run (1,512 total). No intermediate test metrics are evaluated
for early stopping or tuning.

Use only `/home/lixinli/anaconda3/envs/labram/bin/python`, PyTorch
2.1.0+cu118 / timm .4.12. Every entry point sets all numerical backend thread
limits to 1 before numerical imports. Workers assert PyTorch intra/inter-op
threads 1, num_workers=0, niceness >=10. The environment also needs pytest and
openpyxl for verification/report export; these add no training dependencies.

```sh
nice -n 10 /home/lixinli/anaconda3/envs/labram/bin/python -B -m pytest \
  tests/test_p300_ssvep_wcc_v4.py -o cache_dir=/tmp/pytest_cache_p300_ssvep_wcc
nice -n 10 /home/lixinli/anaconda3/envs/labram/bin/python -B -m pytest \
  tests/test_p300_ssvep_datasets.py -o cache_dir=/tmp/pytest_cache_p300_ssvep_wcc
nice -n 10 /home/lixinli/anaconda3/envs/labram/bin/python -u -B -m \
  experiments.bidir.queue_p300_ssvep_wcc_v4 --workers 4 --poll-seconds 10
nice -n 10 /home/lixinli/anaconda3/envs/labram/bin/python -B -m \
  experiments.bidir.report_p300_ssvep_wcc_v4 --require-complete
```

Run the existing `tests/test_wcc_unified_pack4_all45.py` in a separate pytest
process as well. Its legacy protocol imports set the inter-op thread count
unconditionally, as does the dataset test module; combining those collections
aborts PyTorch 2.1. Redirect that protocol's `PARAMETERS` to a temporary YAML
before `pytest.main` so its config-writing test leaves the original MI YAML
untouched. No test assertions or training logic are changed by this redirection.

The dispatcher uses the existing shared `tuning_resource_dispatch.lock`,
reservation discovery and `gpu_dispatch` utilization-first selection. It
counts existing Universal Brain workers toward the shared ten-worker limit,
requires 8 GiB free VRAM, waits for pending CUDA registrations, and applies
the fewer-than-three-process rule at 100% utilization. Local concurrency is
2–4; polling is at least 10 s. Nontransient failure stops new submissions and
allows active workers to finish; unrelated processes are never terminated.
GPU policy/snapshots are recorded separately from numerical identities.

## Storage, completion and reports

All frozen manifests, run logs, progress, metrics, retained scores/predictions
and diagnostics live under
`/data1/llx/BigSmallcollab/results/bidir/p300_ssvep_wcc_v4_27cell_v1/`,
through `require_external_output`. Models remain in RAM; no full model weights
or optimizer checkpoints are written. Small temporary teacher-target caches
use the mandated external cache tree
`/data1/llx/BigSmallcollab/cache/p300_ssvep_wcc_v4_27cell_v1/teacher_targets/`.
They are SHA-256/identity checked on reuse and removed only after every
consumer in their group is validated complete. Missing targets for an
unfinished group whose teacher is already complete fail closed; they do not
silently retrain the teacher. Completed-result readers require retained
metrics, scores, completion records and provenance, never model files.

`frozen.json` hashes all training/model/preprocessing code, parameter YAML,
dataset manifests, calibration/test UID order and canonical pretrained
weights. Resume refuses changed identities or corrupt completed results.
`manifest.json` records the full bounded matrix. No old source/result is
relabeled. Checkpoints elsewhere in the project are untouched.

Compact reports go through `require_report_output` to the checkout's real
`results/p300_ssvep_wcc_v4_27cell_v1/`: `report.md`, `summary.csv`,
`summary.json`, `p300_ssvep_wcc_v4_27cell_3seed_colored.xlsx`. Reports remain
unstaged. Each teacher/metric workbook sheet begins `student,method,datasets`,
puts teacher first and each student `none` CE before KD methods. It uses
navy/white headers, orange teacher, blue CE, hidden gridlines, two-decimal
0–100 metrics, wrapped notes and the strict matched-reference legend:
yellow FFF2CC = greater than student only; green C6EFCE = greater than teacher
only; red FFC7CE = greater than both. Equality never counts. Incomplete results
are visibly marked and blank; final export requires all formal runs and all
nine parity checks.
