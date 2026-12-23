# Teacher optimization and directional KL on five few-shot settings

This is the user-approved third tuning step. It covers CBraMod–IFNet/001,
MIRepNet–ADFCNN/004, and NeuroGPT–IFNet/004, 15001 and AlexMI. Its starting
parameters are the validation-locked selections of the completed local search.
Other forty recipes and all historical results are preserved.

Stage C compares five teacher optimizer settings per case: current recipe,
lower lr, higher lr, lower WD, higher WD. Teacher optimizers remain Adam for
MIRepNet and AdamW for CBraMod/NeuroGPT. LR values are 3e-4/1e-4/9e-4 for
CBraMod, 1e-3/3e-4/3e-3 for MIRepNet, and 1e-4/3e-5/3e-4 for NeuroGPT
(current/lower/higher). WD values are 0.1/0.01/0.3 for CBraMod/NeuroGPT and
1e-6/0/1e-4 for MIRepNet. Only one teacher parameter changes per C candidate.

After C is locked separately per pair/dataset, stage D compares five KL pairs.
Writing a=student receiving teacher, b=teacher receiving student, D0 retains
(a,b), D1 makes both (a+b)/2, D2 splits their total 80%/20%, D3 splits 20%/80%,
and D4 halves both original coefficients. If a=b, the otherwise duplicate D1
instead doubles both coefficients, as prescribed before training. DS and both
KL directions remain positive. Student optimizer, auxiliary coefficients,
native joint batch, temperature, architecture and input preprocessing stay fixed.

Every formal unit trains 100 epochs with seeds 666/667/668, the original
within-subject 30% calibration/70% test UID split, and a stratified 80%/20%
inner calibration split (offset 81013). Models, heads and sampler retain separate
RNG streams. MIRepNet keeps 8–30Hz filtering and EA fitted only on actual training
trials; IFNet keeps both native frequency bands. The source remains verified
broadband EEG and each classifier receives one full trial.

The unchanged `run_nine_tuning.run` kernel is reused. A new worker deep-copies
the fixed config and applies explicit per-job teacher_lr/teacher_weight_decay
to the teacher optimizer block before calling the kernel. These actual values
enter its identity, saved optimizer state and cosine schedule. No historical
training source is edited. GPU preflight checks actual optimizer overrides
(including WD=0), both detached KL directions, all five input paths, direct
versus explicit C0 equality and exact interrupted resume. Smokes use calibration
data only and are excluded from reported results.

Selection uses complete, unique subject/seed cohorts and only the equal-subject,
equal-seed mean student validation BA. Ties prefer C0/D0 then fixed profile order.
Teacher validation scores are reported separately. C is locked before D jobs
exist; D is locked before outer-test jobs exist. Selected models restart and
train on the complete calibration split. Test outcomes never select a recipe.
This remains targeted developmental tuning on previously observed datasets.

There are 47 subject/settings × 3 seeds = 141 units per profile. C has 705
logical units, including 141 verified previous-validation references, and 564
new units. D has another 705 logical units, reusing the selected C validation
cohort as D0, and 564 new units. Final refit has at most 141 new units. If C0 and
D0 are both selected, the exact previous final results are reused and marked.
The maximum new formal budget is **1269**. No additional grids, CE-only,
DS-only, AT or HFD runs are automatically appended.

Run with the CUDA environment:

```sh
python -B -m experiments.bidir.queue_teacher_direction --prepare-only
python -u -B -m experiments.bidir.queue_teacher_direction
```

The controller runs persistently in tmux. Each training worker uses one CPU
thread and zero loader workers. Shared admission locks count actual and pending
GPU processes: fewer than three per device, 8GiB memory guard, at most four local
workers and ten shared workers. GPU utilization is not queried. Existing jobs
are left untouched. A stop file drains this controller naturally. Resume state
is temporary; completed metrics, predictions and provenance remain readable
without retained model checkpoints.

- Parameter-only candidates: `configs/experiments/fewshot_dml_ds_teacher_direction_v1.yaml`.
- Artifacts: `/data1/llx/BigSmallcollab/results/bidir/dml_ds_teacher_direction_fewshot_100_v1/`.
- Reports: real checkout `results/dml_ds_teacher_direction_fewshot_100_v1/`.
- Excel: `DMLDS_教师优化与双向权重_进度结果.xlsx`; separate Accuracy/BA, teacher/student
  CE references, both models, candidate parameters, validation and fold details.
- Locked selections and final recipe records are JSON under results, not scores
  in parameter YAML. Once all final cohorts complete, only these five entries in
  the dataset-first method catalog are updated from actual resolved parameters.

Historical CE is a fixed reference with its original RNG/optimizer settings;
comparison to the previous independent-RNG DML-DS recipe measures the full
training recipe. Neither establishes a loss-only causal gain. All scores stay
on 0–100, complete-cohort aggregation only. Paired exploratory 95% t intervals
average seed differences within each subject before analysis; no multiplicity
correction is implied. Generated reports remain unstaged.
