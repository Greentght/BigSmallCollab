# DML-DS + AT: matched four-class LOSO validation

This is a separate, fixed-budget MIRepNet–EEGNet experiment. Implementing or
preparing it does not authorize starting training. The default runner only
prints resolved provenance; the default controller writes a reviewable manifest.

## Scope and comparisons

Configuration: `configs/experiments/loso/dml_ds_at.yaml`.

- BNCI2014001-4, 0train session, all four classes, nine subjects × 288 trials.
- Broadband source: `/data/llx/BNCI2014001/wide_fre_band/`.
- Nine LOSO folds: eight source subjects (2,304 trials) train, one complete
  held-out subject (288 trials) tests. There is no within-subject 30/70 split.
- Seeds: 666, 667, 668. Each fold independently resets its RNG streams.
- Conditions: `none` (independent CE), `dml_ds`, `dml_ds_at`.
  Three conditions × nine folds × three seeds = 81 paired training units.
  Each unit trains both models. Optional `ds_only` and `dml_kl` ablations require
  a separately named configuration/output directory; they are not queued by default.

The primary endpoint is EEGNet Accuracy (%). The two predeclared contrasts are
DML-DS+AT minus DML-DS and DML-DS+AT minus CE. MIRepNet metrics are also retained.
The large-model reference is its matched independent 100-epoch CE run, not an
unmatched historical ten-epoch teacher. No historical CE result is silently reused.

## Inputs and evaluation regime

`experiments.distill.mirepnet_t2s_data.load_inputs(..., auto_prepare=False)`
reads the current, hash-validated LOSO input views. Missing or invalid prepared
MIRepNet inputs fail rather than regenerate or replace an existing cache.
Physical trial UID sets, ordering, labels and subjects must match across models.
Input caches stay under `/data/llx/BigSmallcollab/cache/artifact-loso/model_inputs/`.

MIRepNet receives its existing 8–30 Hz, per-subject EA, inverse-distance 45-channel
mapping view. EEGNet receives its existing 8–32 Hz view. Inputs are already
prepared; adapters must not apply EA or filtering again to the concatenated
multi-subject training array. Each model classifies a complete four-second trial.

MIRepNet EA includes the whole **unlabeled held-out subject pool**. This is
explicitly **transductive LOSO**, matching the existing preprocessing baseline;
it is not strictly inductive domain generalization. No held-out label enters
training, hyperparameter selection, epoch selection or model updates. Test
labels/UIDs may be checked for provenance. Test EEG is passed through the models
only after training, in evaluation mode with no gradients or BN updates.
Smoke runs use only source-training examples, including for diagnostic scoring.

## Objective and fair controls

Each side's DML-DS loss is main CE + 0.5 × mean of two auxiliary-head CEs
+ 0.25 × T² × KL(detached peer main prediction || own main prediction), T=2.
There is no dense auxiliary-to-auxiliary prediction KL. Both backbones update
online, so fixed-teacher checkpoints and cached teacher targets are unused.

AT uses the existing `AttentionTransferAll`/`AttentionDirection` implementation:
pair shallow/middle/deep features, pool both spatial axes to the smaller native
extents, average squared activation energy over channels, L2 normalize each
flattened map, then sum three mean squared differences. Both directions detach
their peer targets independently. AT has no learned projection parameters.

| Model | Shallow | Middle | Deep |
| --- | --- | --- | --- |
| MIRepNet | embedding.pool | transformer.1 | transformer.3 |
| EEGNet | batchnorm1 | pooling2 | pooling3 |

AT weight is zero for epochs 1–5, rises linearly from 0.2 to 1.0 over epochs
6–10, and remains 1.0 afterwards. Main CE, auxiliary CE and prediction KL are
active from epoch one. The runner checks directional AT gradients on the first
active batch of each epoch. Gradient clipping is 1.0 per model/aux-head group.

| Setting | MIRepNet | EEGNet |
| --- | --- | --- |
| Initialization | Canonical official pretrained weights | Random |
| Optimizer | Adam | AdamW |
| Learning rate | 0.0001 | 0.001 |
| Weight decay | 0.00001 | 0.0001 |
| Joint epochs | 100 | 100 |
| Paired batch size | 8 | 8 |
| LR schedule | Cosine at epoch end, to zero | Same |

Resolved `loso` architecture/preprocessing options are retained; the experiment
explicitly overrides the joint training budget and paired batch size. Every
condition builds the same initial backbone and auxiliary-head states. Model
seeds are seed and seed+2017, with independent backbone/head dropout streams;
the shared trial-order generator uses seed+100003. CE creates but does not train
auxiliary heads, so adding heads cannot perturb backbone initialization/dropout.
Final singleton minibatches are merged with the preceding batch rather than
dropping source examples. In this fixed dataset, batches divide evenly.

## Commands (not run automatically)

Use the CUDA-enabled environment. All numerical backend limits are set before
imports; workers use one intra-op/inter-op CPU thread and no loader processes.

Resolve configuration and hashes without creating outputs or loading EEG:

```bash
/home/lixinli/anaconda3/envs/mirepnet/bin/python -B -m experiments.bidir.run_dml_ds_at_loso
```

Write the task manifest only (no GPU query, tensor input load or worker launch):

```bash
/home/lixinli/anaconda3/envs/mirepnet/bin/python -B -m experiments.bidir.queue_dml_ds_at_loso
```

Once execution is requested, the controller first completes isolated two-epoch,
two-batch-per-epoch source-only smokes for the three conditions. AT is fully
enabled during smokes so both gradient directions are exercised. Example phase:

```bash
/home/lixinli/anaconda3/envs/mirepnet/bin/python -u -B -m experiments.bidir.queue_dml_ds_at_loso \
  --execute --seeds 666 --gpus 0 1 2 3 4 5 6
```

Then use `--seeds 667 668` with the same config to finish the cohort. Omitting
`--seeds` requests all three seeds. GPU IDs above are examples, not automatic
host discovery or restrictions. The controller uses **memory-first sharing**:
prefer most available VRAM, require at least 8 GiB for a new worker, ignore
compute utilization and process count when memory fits, and reserve memory
for worker startup. Physical GPU selection is pinned by UUID; each child sees
its assigned device as `cuda:0`, including when the parent has a visibility mask.
It never kills or reconfigures unrelated jobs. At most two
experiment workers run concurrently by default. A failed worker is reported;
the controller does not silently change batch size, precision or parameters.

For an explicit single-cell diagnostic:

```bash
/home/lixinli/anaconda3/envs/mirepnet/bin/python -u -B -m experiments.bidir.run_dml_ds_at_loso \
  --execute --condition dml_ds_at --fold 0 --seed 666 --gpu 3 --smoke
```

`--zero-at` and `--stop-after 1` are smoke-only diagnostics. Use distinct
alphanumeric `--smoke-tag` values for different diagnostics. Resume the same
tag without `--stop-after` to finish its original two-epoch trajectory.
Removing `--smoke` creates a formal 100-epoch single-cell run. Direct execution
uses the explicitly assigned GPU; automatic selection/provenance belongs to
the controller.

Touch `results/dml_ds_at_loso_0014_v1/stop` to stop scheduling and checkpoint
owned workers at their next epoch boundary. Remove the stop file only when
resuming is requested. Rerun the same controller command to resume. Frozen
configuration, input source, official weights and numerical implementation
hashes must match; a mismatch is an error, not permission to overwrite results.
A restarted controller adopts its still-running recorded workers rather than
starting duplicate cells. Core paired contrasts wait until all three primary
conditions have complete seed/fold coverage, preserving the Holm test family.

## Storage, recovery and reporting

- Training states: `/data/llx/BigSmallcollab/results/bidir/dml_ds_at_loso_0014_v1/`.
- Reports: real checkout `results/dml_ds_at_loso_0014_v1/`.
- Five-epoch temporary `training_state.pt` records include both optimizers,
  backbones, auxiliary heads, global RNGs, independent dropout RNGs, trial-order
  generator and history. Epoch-boundary resume reproduces uninterrupted training.
- Completion retains a small external `completed_state.pt` with provenance,
  model/head hashes and terminal RNGs, plus report metrics, training diagnostics
  and trial-level predictions. Full model/optimizer states are retired only
  after the completed result and its dependencies validate. No existing
  teacher/student weights or earlier experiment caches are pruned.
- Completed readers require no trained model files. Missing identity records,
  changed predictions or partial completion records fail; they never silently
  trigger retraining.

Export CSV, JSON and the colored comparison workbook:

```bash
/home/lixinli/anaconda3/envs/mirepnet/bin/python -B -m experiments.bidir.summarize_dml_ds_at_loso
```

Accuracy is on a 0–100 scale. Average LOSO subjects equally within each seed,
then average seed means equally; report the sample standard deviation of those
three seed means. Incomplete seed/fold cohorts receive blank final cells.
Complete individual seed means can be shown as progress, not final results.
Balanced Accuracy and Kappa are separate metrics. Predictions, source identities,
initial states and batch order must match for every paired comparison.

The two primary EEGNet contrasts average seeds within each subject first and
use nine subject pairs, not 27 independent observations. Report descriptive
subject-bootstrap 95% intervals, paired Wilcoxon and Holm adjustment. LOSO
training folds overlap, so these intervals are descriptive rather than evidence
of independent training datasets. The workbook uses the required teacher/CE
row fills and strict-`>` method comparison colors. Generated reports remain
unstaged; the runner does not modify `docs/exp_log.csv`.

## Verification

`tests/test_dml_ds_at_loso.py` exercises the actual loop with small four-class
models: source/test separation, exact resume with dropout/BN/Adam state, zero-AT
equivalence, CE/DS initialization matching, active AT gradient isolation,
native MIRepNet/EEGNet full-trial hooks, memory-first scheduling, provenance
validation, missing seed handling, subject-level statistics and workbook export.
These checks use synthetic CPU data, not a formal EEG/GPU experiment.
