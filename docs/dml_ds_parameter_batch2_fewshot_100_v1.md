# Five-setting local DML-DS tuning and preserved successful recipes

The user requested another bounded search only for the five first-batch settings
whose student final Accuracy did not exceed its historical supervised reference:
CBraMod–IFNet/001, MIRepNet–ADFCNN/004, and NeuroGPT–IFNet/004, 15001, AlexMI.
The other four first-batch recipes are preserved, not searched again here.

`configs/experiments/fewshot_dml_ds_preserved_recipes_v1.yaml` records the four
successful settings: CBraMod–IFNet/001-4, MIRepNet–IFNet/004, NeuroGPT–IFNet/001
and 001-4. Each includes actual resolved teacher/student optimizers, learning
rates, weight decays, joint batch, both DS coefficients, directional KL weights,
temperature, preprocessing, results and source identities. These are expanded
from retained evaluations; unused nested adapter defaults are explicitly not the
authoritative training budget. Candidate recipes remain in the first-batch YAML
and the actual validation selections remain in its `selection.json`.

## Search protocol

All runs preserve the first-batch within-subject 30% calibration / 70% test UID
split, 100 epochs, seeds 666/667/668 and independent model/head RNG. Search uses
the same stratified 80%/20% inner calibration split (offset 81013). MIRepNet uses
8–30 Hz filtering and EA fitted only on actual training trials; IFNet retains
its two native frequency branches. All sources remain verified broadband data.

Each setting has six candidates in the new method YAML:

| Candidate | Change relative to that setting's first-batch selection |
| --- | --- |
| L0 | Retain the previous selected recipe, reusing its validation results |
| L1 | Halve student auxiliary CE coefficient |
| L2 | Halve the teacher-to-student KL coefficient |
| L3 | Reduce student lr: 1e-3 to 3e-4, or 3e-4 to 1e-4 |
| L4 | Divide student weight decay by ten |
| L5 | Double the teacher-to-student KL coefficient |

Teacher DS/KL coefficients, optimizer/lr/wd, the native joint batch and temperature
stay at each setting's L0 values. Every candidate still trains full DML-DS with
positive DS and both receiving-direction KL coefficients. No new CE-only,
DS-only, DML-only, AT or HFD jobs are introduced. This round intentionally fixes
batch so changes do not also alter the teacher's update frequency or BN batch.

There are 47 subject/settings × 3 seeds = 141 paired units per candidate.
The six candidates have 846 logical search units: 141 retained L0 references
and **705 new training units**. The highest equal-subject/seed student validation
BA selects one complete recipe per setting; exact ties prefer L0. Selection is
locked before final testing. Final training uses full calibration and requires
at most **141 additional training units**; selected L0 final results are reused.
The maximum new formal training budget is **846 units**, then the queue ends.
No outer-test score decides whether to keep an old recipe or a new one.

This targeted round uses already observed test failures and is exploratory.
Historical CE/DML-DS remain fixed references with their original RNG recipes;
comparison to first-batch selected DML-DS is the matching independent-RNG control.
Results cannot isolate the causal benefit of a KD loss from the full recipe.

## Execution and storage

```sh
python -B -m experiments.bidir.queue_param_batch2 --record-successes
python -B -m experiments.bidir.queue_param_batch2 --prepare-only
python -u -B -m experiments.bidir.queue_param_batch2
```

The queue reuses the established controller loop and unchanged numerical
`run_nine_tuning.run` function. The two controller callbacks are rebound only in
the new process; no old frozen source/config is edited. Reused references check
original completion, hashes, evaluation phase, actual batch and all coefficients.
GPU preflight covers all five native paths, actual overrides, detached targets
and exact interrupted resume on one GPU. Smoke uses inner calibration only.

Run the persistent controller in tmux. Each worker has one CPU thread and no
loader workers; at most four local and ten shared workers. Shared locking and
the existing reservation marker make it visible to the running older tuning
queue. Admission uses fewer than three actual/reserved processes per GPU and an
8 GiB memory guard; no GPU utilization metric is queried. Unrelated jobs are not
changed. A stop file drains only this queue. Temporary resume states are removed
only after completed metrics, predictions and provenance exist.

- Config: `configs/experiments/fewshot_dml_ds_parameter_batch2_v1.yaml`.
- Training: `/data1/llx/BigSmallcollab/results/bidir/dml_ds_parameter_batch2_fewshot_100_v1/`.
- Reports: real checkout `results/dml_ds_parameter_batch2_fewshot_100_v1/`.
- Workbook: `DMLDS_五组局部调参与结果.xlsx`, with both models, explicit teacher/student
  CE references, separate Accuracy/BA, per-case candidate parameters and seed details.
- Completed local selections are also exported as `selected_recipes.yaml` under
  the report directory; preserved four-setting source YAML is immutable.

Aggregation requires complete subject/seed cohorts. First average subjects
equally within each seed, then average the three seeds equally. Paired 95% t
intervals use seed-averaged subject differences and are exploratory, unadjusted
for multiple comparisons. Generated reports remain unstaged.
