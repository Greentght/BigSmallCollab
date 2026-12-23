# Few-shot experiments at a uniform 100-epoch budget

The earlier reports contained both 20-epoch and 100-epoch runs. Those numbers
must not be interpreted as a matched training-budget comparison. At the user's
request, every completed, reported 20-epoch few-shot condition is replayed with
100 epochs, including its supervised and deep-supervision controls.

The initial frozen manifest contains **5,451 new training units**. A unit is
one dataset, model pair or standalone model, condition, subject and seed; a
paired unit trains both models. Existing 100-epoch results are preserved:
there are 2,031 reuse references pointing to **1,977 distinct records**. The
difference comes from position-study aliases to an already completed CE100
control. These are not additional new runs.

| Historical family | New 100-epoch units |
| --- | ---: |
| DML-DS pairs and matched CE | 1,692 |
| DCM/DML/DML-DS/CE, 001 four-class pilot | 108 |
| DCM/DML-DS/CE, remaining datasets | 342 |
| Initial simplified HFD pilot | 27 |
| Cross-operator HFD pilot | 27 |
| Cross-operator HFD, all pairs/datasets | 819 |
| HFD position study and DS-only controls | 540 |
| MIRepNet 8–30 Hz corrected CE and DML-DS | 987 |
| MIRepNet 8–30 Hz corrected DS-only | 423 |
| SemCKD, uniform attention and AT | 162 |
| SemCKD/uniform, weight 50 | 108 |
| SemCKD/uniform, weight 400 | 108 |
| Terminal HFD, weights 0.1 and 1 | 108 |
| **Total** | **5,451** |

The main baseline tree includes 282 matched CBraMod–IFNet CE/DML-DS units
that were previously reused from DCM reports. This gives downstream HFD
readers a native 100-epoch baseline without changing historical reuse paths.
Position C2 continues to reference the ordinary shallow HFD run; it is not
counted again as a separate physical training unit.

## Training and identity

- The evaluation remains within-subject few-shot: 30% calibration, 70% test,
  seeds 666, 667 and 668. This queue does not start LOSO experiments.
- Models restart from their original initialization. No 20-epoch optimizer
  or trained checkpoint is extended. The cosine schedule has a fresh
  100-epoch horizon, and evaluation uses the original final-epoch rule.
- Auxiliary losses, weights, warm-up/ramp settings, preprocessing, trial
  splits and original optimizer recipes are preserved. This isolates the
  training-budget change within each experiment family.
- All BNCI source inputs originate from the verified `wide_fre_band` data.
  MIRepNet's corrected 8–30 Hz model-input branch and its older broadband
  teacher-input control are distinct protocols and are reported separately.
  Historical NeuroGPT normalization variants are also kept separate.
- The worker records source-result SHA256, exact config and numerical-code
  hashes, actual 100-epoch completion, trial UIDs and labels. It compares
  original initialization and preprocessing identities wherever those
  historical fields are present.
- Temporary optimizer/RNG checkpoints are written every five epochs instead
  of every epoch for older entries. This reduces disk I/O without changing
  training steps. Completed results remain readable from metrics and
  predictions without requiring model weights or resume checkpoints.
- Each worker stays on one GPU for the entire training unit. Admission
  requires fewer than three actual/reserved processes and at least 4 GiB
  free memory. The main queue has six workers, one CPU thread per process,
  and zero data-loader workers. Other running jobs are left untouched.

## Additional tuning branch

An optional, separate 100-epoch tuning queue handles the earlier
MIRepNet/CBraMod tuning work. It requires an explicit `--run-tuning` argument;
the primary replay does not start it by default. It replays completed 20-epoch candidates,
reruns the original A/B candidate search at 100 epochs, selects using only
inner calibration validation, and refits the selected settings on the full
calibration split. The number of these tasks depends on validation selections
and is **additional to 5,451**. Existing NeuroGPT 100-epoch tuning is retained.

Old selected settings are also replayed at 100 epochs as fixed candidates;
they are not presented as settings selected by the new 100-epoch validation.
Both task specifications and completed epoch history are checked when reading
the new tuning results. Smoke/resume checks are excluded from reported scores.

On 2026-11-29 the unnecessary automatic continuation into that search was
stopped after the user questioned the overall runtime. Its current MIRepNet
replay stage alone contained 11,295 tasks, beyond the completed 5,451-unit
method comparison. The controller stopped dispatching, existing workers were
allowed to finish naturally, and their results were retained. The original
independent tuning jobs were not changed. Further tuning is separate work;
the completed method report does not depend on it.

## Execution, storage and reporting

```bash
/home/lixinli/anaconda3/envs/mirepnet/bin/python -B -m experiments.bidir.prepare_budget100
/home/lixinli/anaconda3/envs/mirepnet/bin/python -u -B -m experiments.bidir.queue_budget100
/home/lixinli/anaconda3/envs/mirepnet/bin/python -B -m experiments.bidir.summarize_budget100
```

The manifest is immutable once the controller exists. A changed manifest or
numerical implementation causes the controller to drain rather than mix
implementations. Restarting the same queue recovers verified completions and
resumes interrupted 100-epoch jobs from their own temporary states.

- Training artifacts: `/data1/llx/BigSmallcollab/results/bidir/joint_fewshot_100epoch_v1/`.
- Reports: `results/joint_fewshot_100epoch_v1/`, a real checkout directory.
- `manifest.json` lists exact jobs, source records and dependencies;
  `controller.json` records active GPUs, completion counts and errors.
- `100epoch_统一预算重跑进度与结果.xlsx` and matching CSVs contain only verified
  100-epoch results. Different method families, pairs and input profiles have
  separate sheets. Accuracy and balanced accuracy are labelled separately.
- Aggregate cells remain blank until all expected subjects and the exact
  three-seed set are present. Means first average subjects equally within
  each seed, then average the three seed means equally. No partial completion
  is presented as a final result.

The numerical fingerprint also captures two pre-existing working-tree changes
in `data/split.py` and `configs/models/mirepnet.yaml`. Their exact patch is
already preserved in `docs/dml_ds_cross_hfd_fewshot_all_baseline.patch`; apply
that patch when reproducing from a clean checkout. This replay does not alter
those unrelated LOSO settings. All original 20-epoch artifacts are preserved
as historical records and excluded from the new 100-epoch score tables.

## Isolated EA identity recovery (2026-11-29)

Two completed 100-epoch records initially failed the source identity check,
leaving one downstream HFD unit pending. The investigation found different EA
hashes in a few historical records despite identical source manifests and
calibration/test UID orders. Numerical equivalence of those historical EA
matrices cannot be established from their hashes alone; no tolerance-based
exception or blanket removal of the EA check is used.

For BNCI2014001, MIRepNet–ADFCNN, zero-based subject 7, seed 668, the inconsistent
DS100 result is archived and retrained. Its historical CE100 comparison is
also replayed into a separate external directory. Both must exactly match
calibration-only EA recomputation and the completed CE/DML-DS references.
The original historical CE100 record remains intact; an audited report override
points to the new matched control, adding one control training beyond 5,451.

For BNCI2014001-4, MIRepNet–EEGNet, zero-based subject 8, seed 667, the old
DML-DS and HFD source records have an EA hash different from the other matched
CE/DML-DS conditions. The new 100-epoch results are accepted only with the exact
fresh calibration EA and independent completed CE/DML-DS witnesses. These two
records support matched comparisons among the new 100-epoch methods; they are
not strict epoch-only comparisons with their individual historical 20-epoch
source records. Trial order, labels, initialization, pretrained weights and
all other checked identity fields must still match exactly.

`experiments.bidir.recover_budget100_ea` restricts this review to the two exact
manifest job IDs. Each accepted result receives an immutable-hash review
certificate with source, prediction, calibration and witness provenance. The
frozen model, losses and training code remain unchanged. The workbook includes
a visible note, and the raw records point to the actual evaluated artifacts.

## Matched result comparison report

Run `python -B -m experiments.bidir.report_budget100_comparison` to export
`results/joint_fewshot_100epoch_v1/100epoch_核心结果_含配对增益与区间.xlsx`.
The report has paired teacher/CE references, stable method labels, separate
Accuracy and Balanced Accuracy sheets, all HFD positions, the corrected
MIRepNet 8–30 Hz branch, signed gains, and standalone-model raw records.
The accompanying PNG displays all 45 shallow-HFD student gains.

Every reported group requires the complete expected subject set and exactly
seeds 666, 667 and 668. Paired comparisons check source manifest, calibration
and test UID order, and matching EA/normalization where applicable. A
standalone small-model CE run has no teacher EA; its absent teacher field
does not invalidate the small model's raw-input comparison. Two joint-model
conditions still require their teacher EA to match.

Each paired confidence interval averages the three seed differences within
each subject, then uses a two-sided 95% t interval across subjects. Intervals
are exploratory and unadjusted for multiple comparisons. The overall gain
is a descriptive equal-setting mean; the 45 settings are not treated as
independent statistical observations, especially since 001 and 001-4 share
source data. No outcome changes the completed experiment selection.

## Requested AT expansion (separate fixed-scope experiment)

`configs/experiments/fewshot_dml_ds_at_all_100_v1.yaml` expands DML-DS+AT to
CBraMod/MIRepNet/NeuroGPT × IFNet/EEGNet/ADFCNN, five existing tasks and seeds
666–668. There are 1,269 paired subject/seed units: reuse the 54 completed
CBraMod–EEGNet AT units on 004/001 and train 1,215 new units. All matched
100-epoch DML-DS and CE baselines are reused. No weight grid, extra baseline
search or SemCKD/HFD experiment is appended.

AT weight is 1, with the same five-epoch warmup and five-epoch ramp. The existing
`AttentionDirection` is reused unchanged: pool both feature-map axes to their
minimum native extents, square/average channels, L2 normalize, then sum the
three squared-distance terms. Targets are detached independently in both
directions. Classifiers still receive one complete four-second trial and
produce one main classification per model. All AT views are training-only.

The fixed shallow/middle/deep layer views are:

| Model | Three views |
| --- | --- |
| CBraMod | patch embedding, encoder block 4, encoder block 8; exactly the existing AT taps |
| EEGNet | batchnorm1, pooling2, pooling3; exactly the existing AT taps |
| MIRepNet | embedding.pool, transformer block 2, transformer block 4 |
| NeuroGPT | patch embedding, transformer block 2, transformer block 4; concatenate the two native chunk token sequences back in full-trial time order |
| IFNet | stem.sconv, stem.interFre, stem.power |
| ADFCNN | both spectral branches; both spatial branches; fused backbone output. Branches are pooled to the shorter native time extent and joined along feature channels, retaining the complete trial |

MIRepNet uses the corrected 8–30 Hz calibration-only EA recipe and its existing
independent model/head dropout streams. The other pairs retain their existing
native input and joint RNG recipe. Source manifests, UID order, pretrained
weights, initialization, optimizer settings and baseline predictions are
validated. In particular, the corrected MIRepNet inputs are not compared with
the old broadband-teacher control. The raw source data remain broadband.

Before formal launch, GPU smokes cover all nine pairs at 3- and 22-channel
settings, check both AT gradient directions and native logits, compare the
original CBraMod–EEGNet smoke trajectory, and verify exact interrupted resume.
Smoke scores use calibration data only and are excluded from reports.

Run `python -B -m experiments.bidir.queue_at_all_fewshot` with the CUDA Python.
Each training unit stays on its selected GPU; at most six workers, fewer than
three processes/reservations per GPU, minimum 8 GiB free memory, one CPU thread
and no loader workers. Metrics, predictions and diagnostics are retained;
temporary five-epoch resume states are retired only after valid completion.
Training artifacts are under `/data1/llx/BigSmallcollab/results/bidir/dml_ds_at_fewshot_all_100_v1/`;
reports are under `results/dml_ds_at_fewshot_all_100_v1/`. Only full subject and
three-seed cohorts receive final mean and paired 95% interval cells. The reused
004/001 observations are labelled as previously observed development results.
