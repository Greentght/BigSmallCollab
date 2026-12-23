# Decoupled KD + MMD dual-student pilot

The proposed failure is interference between label learning and imitation in a
single small model. The falsifiable hypothesis is that separating these objectives
produces useful teacher-dependent errors that complement native CE better than
an independently initialized second CE model. The primary comparison is the final
teacher KD+MMD mimic plus CE with `prob_avg`, versus two CE models with the same
operator. Positive CE-ensemble gains alone are insufficient evidence of transfer.

The fixed matrix is CBraMod/MIRepNet × IFNet/EEGNet/ADFCNN × binary/four-class
BNCI2014001, subjects 0–8 and seeds 666/667/668. Each teacher unit trains once for
100 epochs; all three students reuse its FP32 calibration trajectory and final
eval targets. This is within-subject 30% calibration / 70% test few-shot evaluation,
using fixed_fewshot splits, **not LOSO training**. Broadband source, calibration
and test identities, native recipe, initialization and dropout stream are audited
against the registry-selected CE. Exact argmax parity is mandatory for each CE.

Adapter probes on real four-class calibration inputs returned CBraMod
`[B,17600]`, MIRepNet `[B,256]`, IFNet `[B,512]`, EEGNet `[B,496]`, ADFCNN
`[B,552]`, all with `[B,K]` scores. CBraMod exposes the flattened backbone, not
the hidden 200-D MLP variant. Preserve these adapter features and match
`collab.distill` with `Linear(d_s,d_t)` even for 17,600-D targets; no feature
pooling, label-conditioned MMD or test-fitted dimensionality reduction. Projectors
are initialized with a separate CPU RNG fork and cost approximately 8.7–9.7M
parameters for CBraMod. They are training-only. Constrained-layer shape probes
operate on disposable model copies. ADFCNN's centered LogSoftmax scores equal
centered raw logits; CE itself still sees the native output.

Seven arms retain exact native batch size, batch order, optimizer, cosine schedule,
clipping and update budget: CE, independent CE (`seed+100003`), joint
CE + 0.5 KD + 0.5 MMD, and pure KD or KD+0.5 MMD with final or online targets.
Joint starts from native CE; all mimics start from the independent CE initialization
and dropout stream. Mimic loss does not receive labels and never calls CE.
KD is temperature-4 batchmean prediction KL times 16. MMD is the existing biased
multi-RBF estimator with sigmas 0.5/1/2/4 and L2 normalization, `labels=None`.
Online targets are detached training-pass features/scores before each teacher
optimizer update, restored to calibration-index order. Final targets are clean
eval/no_grad outputs after epoch 100. No warmup, ramp, tuning or early stopping.

All seven peers (independent CE, joint, four mimics, teacher) use identical fixed
raw centered-logit sum, calibration-RMS sum, per-trial unit-norm sum, probability
average and entropy-confidence probability average. No operator accepts labels;
RMS scaling uses calibration data exclusively. The teacher ensemble is a useful
large+small reference, not a guaranteed oracle upper bound. Two CE backbones
match the dual student's backbone/update budget; teacher training and projector
training are additional costs and are reported separately.

Accuracy is the equal subject mean within each seed, then the equal three-seed
mean. Paired deltas average seeds per subject first; two-sided unadjusted t 95%
intervals use df=8. Overall intervals first average the 12 cells within each
repeated subject, keeping n=9, not 108 independent subjects. A positive primary
lower bound supports retention; a negative upper bound supports removal relative
to two CE; otherwise inconclusive. All other timings/operators are exploratory,
with no test-based winner selection. Seed stability and subject win/tie/loss are
reported alongside all six requested controls, teacher agreement, disagreement,
rescue/corruption and centered logit scale. MMD is marginal distribution matching,
not proof of samplewise semantic alignment. Projector parameters, extra training,
and shared gradient clipping remain alternative explanations.

Run from the checkout with the mirepnet interpreter:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export BIGSMALLCOLLAB_CPU_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=/home/lixinli/anaconda3/envs/mirepnet/bin/python
nice -n 10 "$PY" -B -m pytest -p no:cacheprovider -q tests/test_decoupled_kd_mmd_dual.py
nice -n 10 "$PY" -u -B -m diagnostics.decoupled_kd_mmd_dual_experiment --parity-only --workers 4 --poll-seconds 10
nice -n 10 "$PY" -u -B -m diagnostics.decoupled_kd_mmd_dual_experiment --workers 4 --poll-seconds 10
```

The controller observes live utilization and 8 GiB free memory, limits itself to
four nice-10 single-thread workers, respects the ten-worker limit shared across
project queues (as defined in `docs/gpu_dispatch_policy.md`), and
reserves each assigned GPU until its worker exits (stronger than waiting only
for CUDA registration). At 100% utilization, fewer than three compute processes
plus pending reservations are required. Polling is at least ten seconds. The
existing shared dispatch lock protects snapshot/spawn; unrelated jobs are never
changed. Wall time is measured, not assumed to fit a 4–6 minute estimate.

All persistent run artifacts are under
`/data1/llx/BigSmallcollab/results/diagnostics/decoupled_kd_mmd_dual_v1/` using
`require_external_output`. Trajectories exist only in worker memory; no model,
projector, optimizer or resume files are saved. Completed units retain calibration
and test logits, ordered trial IDs, test labels, native-forward parity and source
hashes. Manifest/compact-logit mismatch fails closed without silent retraining.
Reports `report.md`, `summary.json`, `summary.csv` use `require_report_output`
under the real checkout `results/decoupled_kd_mmd_dual_v1/` and remain unstaged.
