# BNCI2014001 AP-FT parameter study

This study keeps `UniversalBrainClassifier` unchanged: the released
`universal-brain-base` EEG encoder, `AttentivePool(768, 8)` and its linear
classifier. It tests whether weak two-class fewshot performance comes from
under-updating the encoder or from common-mode/low-frequency contamination.
The motivating signal correlations are diagnostic associations, not causal
evidence. Neither CAR nor filtering is a model architecture change.

`experiments.finetune.tune_universal_brain_001` defines the thirteen requested
parameter entries and freezes them in an external preregistration before
training. A0 is rerun under this tag. Group A changes optimization with the
original source-aware 0.1–75 Hz pipeline; group B separately tests CAR and MI
bandpass controls. B2 also changes optimization, so its result cannot isolate
the effect of CAR. B5 tests CAR, single-stage training, LR 2.5e-5, 50 epochs,
batch 16, WD 0.05 and zero label smoothing; its joint changes compare recipes.
A0 versus B1 isolates CAR; B1 versus B3/B4 isolates the
additional passband. Optimization candidates changing multiple settings
estimate recipe performance rather than individual hyperparameter effects.

Selection uses only the seed-666 calibration split, with three stratified
folds per subject and a new RobustScaler fitted to each inner-train subset.
The loader indexes only calibration signal rows from the broadband source
memory map. Full source-file hashing verifies integrity without constructing
outer-test EEG arrays. Each candidate trains to its fixed final epoch without
validation-based stopping or checkpoint selection. The score equally averages
fold BA within subject, then the nine subject means. Listed order breaks exact
ties. A is evaluated externally only if its maximum is strictly above A0. B is
evaluated only if its maximum exceeds `max(A0,best_A)` by at least 1.0 pp,
including when A0 remains the best A. This decision is frozen before outer-test
evaluation. There is no subsequent outer-test-based candidate selection.

New preprocessing parameters default to `reference=None` and
`bandpass_hz=(0.1,75.0)`. After dropping an inclusive endpoint and converting
microvolts to volts, optional CAR subtracts each trial's spatial mean at each
time sample. It precedes the new notch, optional bandpass, resampling and
scaling. Previously applied continuous source filtering cannot be undone.
Notch and any additional MNE zero-phase FIR bandpass operate on each epoch
with 40 seconds of reflection at each end, without adjacent trials. Scaler
statistics use only inner-train (CV) or calibration (final evaluation) EEG.
Per-channel scaling can change the zero spatial mean created by CAR.

`probe_epochs=0` uses the installed cosine shape over all updates with 10%
warmup, peak `lr`, full-phase `weight_decay`, and the encoder unfrozen before
the first forward. `probe_lr` remains recorded for completeness but has no
numerical effect in this case. Other probe schedules preserve their original
implementation. No YAML defaults or original identity ledger are edited.
`universal_brain_identity_tune_001_v1.json` approves exact reviewed source
hashes for omitted-flag compatibility; actual execution hashes are retained.
Two pre-existing changes add unrelated P300/SSVEP constants in `data/channels.py`
and `experiments/storage.py`; they are also reviewed explicitly in this ledger.

The resumed dispatcher admits at most four workers on GPUs 1–9, requires
at least 6000 MiB free and either utilization below 100% or fewer than three
compute processes including pending CUDA reservations. It ranks by process
count, utilization, then descending free memory. It uses distinct GPUs unless
fewer than four GPUs qualify and a shared GPU has fewer than two total
processes and at least 12288 MiB free. It staggers launches by at least
10 seconds and waits for CUDA registration. Every worker uses `nice -n 10`,
one numerical/PyTorch CPU thread and zero DataLoader workers. Other jobs are
preserved. Artifacts and predictions remain in the external results/cache
trees; reports go to the checkout's real `results/universal_brain_pilot_v1/
tune_001_v1/`. Temporary final-evaluation checkpoints are retired only after
completion identities, NPZ hashes and recomputed metrics pass validation.

The original twelve-candidate preregistration and seven completed CV cells
remain byte-for-byte intact. `resume_amendment.json` records the user-requested
additive B5 entry, resource policy, exact retained hashes and execution revision.
Reuse checks the original identity and predictions, unchanged numerical source
hashes, actual parameters, splits and independently fitted preprocessing. New
cells record the effective thirteen-candidate plan (351 cells). The previous
interrupted dispatch remains explicitly marked as interrupted in the audit.

The report presents Accuracy and BA separately, three-seed/subject variation,
subject-paired changes versus pilot, and timing/update cost. Historical CE
models are performance references with different preprocessing, RNG and
budgets. Outer-test subject patterns are explicitly post-hoc descriptions.
Any preprocessing winner retains its distinct `tune001_preproc_v1` identity.
No combination of modules or change to other datasets is authorized by this
study. Pretraining overlap remains unresolved as in the pilot documentation.

Run with the dedicated environment:

```bash
PY=/home/lixinli/anaconda3/envs/universal_brain/bin/python
$PY -B -m pytest -o cache_dir=/tmp/pytest_cache tests/test_universal_brain.py
nice -n 10 $PY -B -m experiments.finetune.dispatch_universal_brain_001 --stage resume
```

The user explicitly requested no commit or push for this study.
