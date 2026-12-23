# Additional DML-DS LOSO model pairs

Configuration: `configs/experiments/loso/dml_ds_pairs.yaml`.
Preparing this code does not start training. The runner defaults to metadata-only
resolution, and the controller defaults to writing task manifests only.

## Scope

BNCI2014001-4, four classes, `0train`, nine subjects with 288 trials each.
Each fold trains on eight subjects and evaluates the complete held-out subject
once after epoch 100. Seeds are 666, 667 and 668. There is no target-label-based
selection, validation split or few-shot calibration.

| Large model | Small models |
| --- | --- |
| MIRepNet | IFNet, ADFCNN |
| CbraMod | IFNet, EEGNet, ADFCNN |
| NeuroGPT | IFNet, EEGNet, ADFCNN |

MIRepNet–EEGNet is excluded because its matched CE and DML-DS cells already
completed in `results/dml_ds_at_loso_0014_v1/`. Historical results are preserved;
they are not silently imported into these new experiment identities.

Each new pair has `none` (independent supervised CE) and `dml_ds`: two conditions
× nine folds × three seeds = 54 paired training units. Eight pairs total 432
units. A unit updates both models online. The matched `none` large-model score
is the teacher reference for that pair; an unrelated historical baseline is
not substituted. Models and auxiliary heads have identical initial states and
minibatch orders between the two conditions. Separate model/head dropout RNG
streams preserve that match.

## Inputs and objective

The canonical source is `/data/llx/BNCI2014001/wide_fre_band/`. Existing physical
input caches remain under
`/data/llx/BigSmallcollab/cache/artifact-loso/model_inputs/`. Their source, class
mapping, files and physical trial UIDs are validated by `data.loso_source` before
use; teacher and student rows are aligned by physical UID. Invalid existing
caches cause an error. The new runner never prepares or replaces caches.

- MIRepNet: required validated `[N,45,1000]` prepared cache; no additional EA or
  filtering. EA includes the unlabeled held-out subject pool.
- CbraMod: required validated `[N,22,4,200]` prepared cache; no repeated patching,
  filtering, normalization or EA.
- NeuroGPT: canonical `[N,22,1000]` broadband source, per-trial/channel temporal
  z-score once. The official fixed 22-channel matrix is hash checked, and source
  channel order must equal `BNCI2014001_chn_names` before model construction.
- IFNet: canonical 22-channel view, then its configured two-band filter bank
  once, yielding `[N,44,1000]` with the current model options.
- EEGNet and ADFCNN: the source reader's configured bandpass once; adapter
  preprocessing only tensorizes the already filtered input.

Source trials enter adapter preprocessing before training. Held-out trials
enter adapter preprocessing and model inference only after the final update;
normalization/filtering is per trial. Smoke evaluation uses source examples.
The protocol retains the explicit `transductive_loso` label across the suite
because of MIRepNet's EA. This does not claim that every other pair uses EA.

For each model, DML-DS is main CE + 0.5 × mean(two auxiliary CEs) +
0.25 × T² × KL(detached peer main prediction || own main prediction), T=2.
Auxiliary heads are training-only, using the existing architecture-specific
`build_heads`. Each model predicts independently with its original classifier.
No AT objective or feature projector is added.

All pairs use a fixed joint budget of 100 epochs, paired batch size 8, epoch-end
cosine LR decay to zero, gradient clipping at 1.0, FP32, one CPU thread per
worker and zero DataLoader workers. These are matched comparison budgets, not
model-specific historical baselines; in particular NeuroGPT uses 100 epochs
here rather than its separate 10,000-step baseline protocol.

| Model | Optimizer | Learning rate | Weight decay |
| --- | --- | --- | --- |
| MIRepNet | Adam | 0.0001 | 0.00001 |
| CbraMod | AdamW | 0.001 | 0.1 |
| NeuroGPT | AdamW | 0.0001 | 0.1 |
| IFNet | AdamW | 0.001 | 0.01 |
| EEGNet, ADFCNN | AdamW | 0.001 | 0.0001 |

Large models start from canonical official pretrained weights; small models
start randomly. Resolved architecture options, source/input manifests,
pretrained weights, implementation files, runtime and the channel matrix are
hashed into each pair's frozen specification. Any changed identity requires
an explicitly new run directory.

## Commands

Use the existing `mirepnet` environment, which can import all eight pairs.
Resolve one pair without loading EEG, writing outputs or launching workers:

```bash
/home/lixinli/anaconda3/envs/mirepnet/bin/python -B \
  -m experiments.bidir.run_dml_ds_pairs_loso --pair cbramod_ifnet
```

Prepare all eight manifests without querying GPUs or launching processes:

```bash
/home/lixinli/anaconda3/envs/mirepnet/bin/python -B \
  -m experiments.bidir.queue_dml_ds_pairs_loso
```

The following execution examples are for a later training request; preparing
this change does not run them. Execute all pairs or a selected subset:

```bash
/home/lixinli/anaconda3/envs/mirepnet/bin/python -u -B \
  -m experiments.bidir.queue_dml_ds_pairs_loso \
  --execute --gpus 0 1 2 3 4 5 6

/home/lixinli/anaconda3/envs/mirepnet/bin/python -u -B \
  -m experiments.bidir.queue_dml_ds_pairs_loso \
  --pairs cbramod_ifnet neurogpt_adfcnn --seeds 666 --execute --gpus 0 1 2 3 4 5 6
```

Pairs dispatch sequentially, with at most two concurrent cells within a pair.
Each pair first runs two isolated source-only smokes (two epochs, two batches
per epoch), then its requested formal cells. `--folds`/`--seeds` select unique
subsets of the frozen full scope. The queue picks most available VRAM with an
8 GiB minimum reservation. Compute utilization and process count do not block
launch when memory fits. Workers are pinned by GPU UUID; other jobs are left
untouched. A failed cell is reported, without silently changing its budget.

## Storage, resume and reports

Per-pair reports:
`results/dml_ds_loso_0014_pairs_v1/<pair>/`.
Per-pair training states and worker logs:
`/data/llx/BigSmallcollab/results/bidir/dml_ds_loso_0014_pairs_v1/<pair>/`.

Each pair has its own controller lock, stop file and frozen metadata. Touch
`results/dml_ds_loso_0014_pairs_v1/<pair>/stop` to stop scheduling and checkpoint
owned workers at an epoch boundary. Remove it when resuming is requested, then
rerun the same queue command. A controller adopts its recorded live workers;
it does not launch duplicate cells. Resume states retain optimizer, model,
heads, epoch and all RNG streams every five epochs and on stop. Completion
retains the small provenance/RNG record and removes the full resume checkpoint
only after predictions and completion records validate. A partial or changed
completion record is an error, not permission to retrain.

Export one pair after or during training:

```bash
/home/lixinli/anaconda3/envs/mirepnet/bin/python -B \
  -m experiments.bidir.summarize_dml_ds_pairs_loso --pair cbramod_ifnet
```

Exports are `fold_results.csv`, `seed_means.csv`, `summary.csv`, `summary.json`
and `dml_ds_loso.xlsx` in the real checkout report directory. Accuracy (%)
averages the nine subjects equally within each seed, then the three seed means
equally; incomplete seed/fold sets leave final scores blank. Balanced Accuracy
and Kappa remain separate. Statistics compare DML-DS to its own matched student
CE, averaging seeds within each subject before a paired Wilcoxon test and
subject bootstrap interval. There is one contrast per pair, with no claim of
multiplicity correction across the eight pairs. Intervals are descriptive
because LOSO training sets overlap. Excel colors use the matched teacher CE and
student CE with strict `>` comparisons. Generated reports remain unstaged.

`tests/test_dml_ds_pairs_loso.py` checks source isolation and single-pass
preprocessing, exact resume and completed-run reuse, missing-seed reporting,
queue selection, and all eight native models' hooked outputs and detached peer
gradients on synthetic CPU inputs. These checks do not run formal EEG training.
