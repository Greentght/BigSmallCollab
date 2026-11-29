# First batch of complete DML-DS hyperparameter combinations

This supersedes the stopped ablation-style nine-setting tuning queue. The old
`dml_ds_nine_fewshot_tuning_100_v1` stop file, 76 completed training units and all
historical results are retained. **Every new job trains complete DML-DS**:
both models have positive DS weights and both receiving directions have positive
main-output KL weights. There are no new CE-only, DS-only or DML-only jobs.

## Fixed scope

- CBraMod–IFNet: BNCI2014001, BNCI2014001-4.
- MIRepNet–IFNet and MIRepNet–ADFCNN: BNCI2014004.
- NeuroGPT–IFNet: BNCI2014004, BNCI2014001, BNCI2014001-4, BNCI2015001, AlexMI.

There are 83 subject/settings and seeds 666/667/668, or 249 subject/seed units
per parameter combination. All formal units run **100 epochs**. The eight
prespecified combinations require **1,992 validation-training units**. Selection
is locked before **249 final training units**, one selected combination per
setting, using the full calibration portion. No further search or extra control
training is automatically chained afterward.

## Parameter combinations

`S<-B` means the small model receives a detached big-model prediction target;
`B<-S` is the reverse direction. Big-model DS weight stays at 0.5. Both auxiliary
CE heads remain equally weighted, with their mean multiplied by the model's DS
coefficient. Main CE stays at 1. Each directional KL retains T² scaling.

| Profile | Small DS | KL S<-B | KL B<-S | T | Student lr | WD multiplier | Joint native batch |
|---|---:|---:|---:|---:|---:|---:|---|
| P0 | 0.5 | 0.25 | 0.25 | 2 | 1e-3 | 1 | Original pairing |
| P1 | 0.25 | 0.1 | 0.25 | 2 | 1e-3 | 1 | 16 |
| P2 | 0.1 | 0.05 | 0.25 | 4 | 3e-4 | 1 | 16 |
| P3 | 0.25 | 0.025 | 0.5 | 2 | 1e-3 | 0.1 | 8 |
| P4 | 0.5 | 0.1 | 0.1 | 1 | 3e-4 | 10 | 32 |
| P5 | 0.1 | 0.25 | 0.05 | 4 | 3e-3 | 0.1 | 16 |
| P6 | 0.25 | 0.05 | 0.5 | 1 | 3e-3 | 10 | 32 |
| P7 | 0.5 | 0.025 | 0.1 | 4 | 1e-3 | 0.1 | 8 |

WD multipliers apply to IFNet 0.01 and ADFCNN 0.0001, so the actual candidates
are IFNet 0.001/0.01/0.1 and ADFCNN 0.00001/0.0001/0.001. P0 uses the original
joint batch: CBraMod 16, MIRepNet 8, NeuroGPT 32. Other profiles use the listed
native batch for both models, without gradient accumulation.

Teacher optimizer, learning rate and weight decay stay fixed: CBraMod AdamW
3e-4/0.1; MIRepNet Adam 1e-3/1e-6; NeuroGPT AdamW 1e-4/0.1. Students use AdamW.
The epoch cosine schedule, clipping norm 1, native dropout, DS positions and
input frequency branches stay fixed. All losses begin in epoch 1, with no new
loss or learning-rate warmup. This is a finite joint-parameter batch, not a full
Cartesian grid or a per-component ablation.

## Data, validation and reporting

Preserve the original stratified within-subject 30% calibration/70% test splits.
During search, further split the calibration data 80%/20% for training/validation,
using inner seed offset 81013. Select the complete profile with the largest
equal-subject/seed mean student validation BA; exact ties follow profile order,
starting with P0. The current outer test data never enters selection.

Verified broadband sources and their original outer trial UID hashes must
match the retained historical reference. MIRepNet's model input uses 8–30 Hz and
EA fitted only on the actual training subset. IFNet retains 4–16/16–40 Hz and
both convolution branches. Other preprocessing, full four-second trial inputs,
and the original single main-head inference are unchanged.

Each backbone, DS head and sampler has its own resumable RNG stream. The shared
worker accepts separate big/small DS and receiving-direction KL coefficients,
student optimizer overrides and a real native batch size. Scalar coefficients
remain mathematically identical to the previous symmetric implementation, as
covered by gradient and loss tests. All resolved optimizer/loss values and
initialization hashes are retained in each unit's identity.

Historical CE and default DML-DS results are **fixed references**, not newly
trained controls. Since optimization and random-number control are part of the
new recipe, comparisons describe the whole tuned training recipe rather than
isolating a loss component. The nine settings were identified from historical
test performance, so conclusions remain targeted exploratory results.

Reports keep BA and Accuracy separate on a 0–100 scale, only aggregate complete
subject/seed cohorts, and retain per-subject/seed scores and provenance. Pairwise
95% t intervals average seeds within each subject first and are not adjusted
for multiple comparisons. Both models' independent inference is reported.

## Running and storage

```sh
python -m experiments.bidir.queue_param_batch1
```

Use the mirepnet CUDA environment. The controller runs eleven native-input GPU
smokes covering all settings, T=1/2/4, batch=8/16/32 including the one-trial tail,
parameter application, detached peer gradients, both IFNet branches and exact
interrupted resume before formal training. Short smoke results are excluded
from formal results. Different settings and profiles are interleaved early.

Each worker stays on one GPU for its full training unit, uses one CPU thread and
zero loader workers. It joins the existing shared dispatch lock and reservation
registry: fewer than three actual/reserved GPU processes, at least 8 GiB free,
four local workers and ten shared workers. Unrelated jobs are not changed.

- Training artifacts: `/data1/llx/BigSmallcollab/results/bidir/dml_ds_parameter_batch1_fewshot_100_v1/`
- Reports: `results/dml_ds_parameter_batch1_fewshot_100_v1/`
- Workbook: `DMLDS_首批参数组合与进度.xlsx`
- Parameter CSV: `首批参数组合.csv`

Temporary optimizer/model resume states are pruned after retained completion
metrics, predictions and provenance are written. Completed readers do not
depend on pruned states. A `stop` file in this new external root stops further
dispatch and lets existing workers finish; the old queue's stop file remains.
Generated reports remain unstaged.
