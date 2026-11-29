# Nine-setting DML-DS tuning and IFNet branch audit

The nine settings below failed to exceed their matched student CE mean in the
completed 100-epoch few-shot report. This experiment tunes **DML-DS only**;
AT and HFD are absent. Historical reports and artifacts are preserved.

| Teacher | Student | Task | Historical student BA gain vs CE (pp) |
|---|---|---|---:|
| CBraMod | IFNet | 001 | -0.66 |
| CBraMod | IFNet | 001-4 | -0.12 |
| MIRepNet | ADFCNN | 004 | -0.36 |
| MIRepNet | IFNet | 004 | 0.00 |
| NeuroGPT | IFNet | 004 | -0.68 |
| NeuroGPT | IFNet | 001 | -0.66 |
| NeuroGPT | IFNet | 001-4 | -0.16 |
| NeuroGPT | IFNet | 15001 | -1.35 |
| NeuroGPT | IFNet | AlexMI | -2.23 |

The source report is
`results/dml_ds_fewshot_100epoch_ce_compare_v1/DMLDS_100epoch_逐被试种子.csv`.
Source manifests and the original calibration/test trial UID hashes are checked
against its retained original DML-DS evaluations before every worker trains.

## Fixed search and validation

| Profile | Mean auxiliary CE weight alpha | Main-output mutual KL weight lambda | Role |
|---|---:|---:|---|
| CE | 0 | 0 | Matched independent supervised control |
| DS | 0.5 | 0 | Deep-supervision diagnostic control |
| DML | 0 | 0.25 | Output-mutual-learning diagnostic control |
| BASE | 0.5 | 0.25 | Default DML-DS candidate |
| KL_LOW | 0.5 | 0.05 | Weaker output KL candidate |
| DS_LOW | 0.1 | 0.25 | Weaker DS candidate |
| BOTH_MID | 0.25 | 0.1 | Intermediate joint candidate |
| BOTH_LOW | 0.1 | 0.05 | Weaker joint candidate |

All formal units train **100 epochs**, temperature **2**, seeds **666/667/668**,
with epoch cosine learning-rate decay and fixed final-epoch evaluation. KL is
multiplied by T² and uses detached peer main logits in both directions. The two
auxiliary CEs are averaged. No layer positions or model branches are changed.

Each original per-subject 30% calibration/70% test split is preserved. Search
uses a stratified 80%/20% split **inside the calibration portion**, with seed
offset 81013. The outer test portion is not used for selection. MIRepNet's
8–30 Hz input is derived from the verified broadband source and EA is fitted
only on the inner training trials during search. CBraMod retains its native
configured preprocessing without EA; NeuroGPT retains per-trial channel z-score.

There are 83 subject/settings, three seeds and eight profiles: **1,992 search
units**. For each setting, select the complete DML-DS candidate with the highest
equal-subject/seed mean validation BA. Exact ties follow configuration order,
starting with BASE. CE/DS/DML diagnostic controls cannot be renamed as a selected
DML-DS result. Persist the selection and its digest before allowing final tests.

On the full 30% calibration portion, train matched CE, BASE and the selected
profile again, at most **747 final units**; duplicate BASE selections are reused.
This is a bounded **2,739-unit maximum**, excluding short preflight diagnostics.
There is no automatic temperature, learning-rate or additional-method search.
The nine settings were identified from historical tests, so this is a targeted
exploratory correction rather than an independent validation of a general method.

## Controlled training and resources

The previous CBraMod/NeuroGPT paired CE and DML-DS entries shared a global torch
RNG. Constructing auxiliary heads or a different peer could shift later dropout
draws despite equal seed values. The new worker gives each backbone, auxiliary
head and sampler independent, checkpointed RNG streams. Every profile uses the
same per-model initialization and native minibatch order. New matched CE and
BASE controls establish comparisons under this corrected randomization protocol;
historical scores only define the scope and are not substituted for them.

| Model role | Optimizer | lr | weight decay | Native joint batch |
|---|---|---:|---:|---:|
| CBraMod teacher | AdamW | 3e-4 | 0.1 | 16 |
| MIRepNet teacher | Adam | 1e-3 | 1e-6 | 8 |
| NeuroGPT teacher | AdamW | 1e-4 | 0.1 | 32 |
| IFNet student | AdamW | 1e-3 | 0.01 | Same as its teacher's row |
| ADFCNN student | AdamW | 1e-3 | 1e-4 | 8 |

Native batches are used directly, with no gradient accumulation or altered
BatchNorm batch size. Each worker stays on one GPU for its entire run, uses one
CPU thread and zero loader workers. Admission requires fewer than three GPU
processes, including pending worker reservations, and at least 8 GiB free.
The controller cooperates with existing dispatchers via their shared reservation
lock and controller registry, with four local workers and ten shared workers.
Its explicit resource marker makes the pending workers visible to existing
dispatchers before CUDA registers them. Unrelated jobs are not modified.

## IFNet audit and diagnostics

The actual runtime enables `use_filter_bank=True`, `radix=2`. Filtering produces
all native electrodes at 4–16 Hz followed by all electrodes at 16–40 Hz.
The grouped spatial convolution maps the two groups independently to 64 channels
each; temporal kernels are 63 and 31 samples. Perturbing one frequency group
must leave the other branch's pre-fusion output exactly unchanged in eval mode.

The DS heads are **not one head per frequency branch**. Head 1 reads
`stem.sconv`, containing both 64-channel frequency groups before the temporal
convolutions. Head 2 reads `stem.interFre` after the branches have been summed
and GELU applied. Both precede the native logarithmic power readout. Both use
signed adaptive-average temporal pooling, unlike the main power-based readout.
This is a possible task/supervision mismatch, not proof of a routing failure.

The CPU audit checks 3/22/13/16 input channels, binary and four-class outputs,
filter selectivity, branch independence, and gradients to both spatial groups.
By construction DS1 has no gradient to the later temporal convolutions; DS2 and
the main CE reach both temporal branches. Native-input GPU preflight covers all
nine settings, peer-KL detachment, exact interrupted resume, and equality of
zero-auxiliary CE to direct CE under independent RNG.

At epochs 1/10/50/100, the first training minibatch records the main CE, each DS
CE and KL gradient on both spatial and temporal branches. It reports unweighted
component norms, actual weighted DS/KL-to-CE norm ratios, cosine with the main
CE gradient, and signed-mean pooling energy ratios. These measurements do not
use validation/test labels or change gradients used for optimization.

## Execution and outputs

Use the mirepnet CUDA environment:

```sh
python -m experiments.bidir.queue_nine_tuning
```

The controller automatically runs preflight, bounded search, locked validation
selection and the final matched test controls. A `stop` file in its external
artifact root stops dispatch and lets already-running workers finish naturally.

- Artifacts: `/data1/llx/BigSmallcollab/results/bidir/dml_ds_nine_fewshot_tuning_100_v1/`
- Reports: `results/dml_ds_nine_fewshot_tuning_100_v1/`
- Workbook: `DMLDS_九组调参_参数与进度.xlsx`
- IFNet CPU audit: `ifnet_branch_audit.json`
- Gradient probes and resolved identity: each unit's retained `training.json`

Only complete subject/seed cohorts receive aggregate scores. Final comparisons
report both models independently; the student is the tuning target. Model and
optimizer states are temporary and removed after retained metrics, predictions,
identity hashes and completion records are written. Completed readers never
require these pruned training states. Reports remain unstaged.
