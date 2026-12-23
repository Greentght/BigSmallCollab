# tta_vs_sfkd_arena_v1

Prespecified on 2026-12-06, before arena outer-test inspection. Isolated new
experiment; no previous experiments, result logs, model files, or Git index are
modified. Inputs are the exact broadband source and chronological session halves
used by `run_sfkd_3fm_deft_ablation`. Only lightweight predictions/metrics persist.

## Questions and decisions

Observed failure hypothesis: a frozen teacher's target-specific class offset can
bias reverse-KL distillation. Prediction: adapt-only logit/prior correction helps
balanced targets but can remove real prevalence information under label shift.
Test raw vs centered vs exact uniform marginal teacher, independently of student
initialization. Penultimate source-mean matching equals source-logit-mean matching
for an affine classifier; zero-logit centering is a distinct operator. Token
centering passes a nonlinear residual head and need not be equivalent. Primary
`fm_token_center` matches source token mean; `fm_token_center_zero` is a separate
explicit zero-mean control. Both are reported without choosing by score.

Collaboration hypothesis: cloud predictions supply information beyond source
small-model weights and target-only normalization/entropy/IM. Compare scratch
reverse KL, warm raw/center/prior reverse KL, warm center forward KL and warm EA
center reverse KL against 14 pure edge controls, using identical adapt/eval IDs.
Warm variants start from identical source weights in RAM. No model weights are
saved. Keep every method and negative result; no method/teacher is selected for
training using outer-test performance. Fixed sm_raw, sm_logit_center, and scratch
contrasts are primary. Requested best-TTA contrasts and unified leaderboard are
**post-hoc descriptive oracle comparisons**, with selection optimism explicitly
marked; they are not confirmatory superiority tests. Report all fixed contrasts,
subject differences, two-sided paired t p-values and familywise Holm p-values.
Require positive paired 95% lower bound and robustness across subjects/seeds for
support; otherwise call evidence inconclusive. There is no test-driven tuning.

## Source identity and privacy

Source CE exactly reuses Stage 1 `resolved_config`: AdamW, epoch-end cosine,
100 epochs, lr .001; IFNet batch 16 / wd .01 / 4–16+16–40 Hz filterbank;
EEGNet and ADFCNN batch 32 / wd .0001 / 8–32 Hz filtering. Model construction,
CPU shuffle and CUDA dropout streams match Stage 1. Epoch-zero and descriptive
source diagnostics in Stage 1 restore weights and RNG and have no training
effect. Verify initial state, shuffles, dropout RNG, full-target native logits,
predictions, recipe diff and reference checksums. Arena evaluates the second
half only; the historical approximately 71–76% scores evaluate the full target
session, so the sanity comparison uses that same full session separately.
No sanity-check score affects fitting or hyperparameters.

For EA students, fit each source subject separately on its broadband trials,
then native preprocessing. For held-out targets, fit on the exact chosen adapt
subset, apply the same matrix to adapt/eval, then native preprocessing. No
source/global normalizer or target labels enter edge adaptation functions.
Feature centering's source reference is cloud-computed and can be embedded in
readout bias (`W*mean_source`); only that source-trained model parameter and
adapt-fitted correction are needed at edge. No source raw EEG is transmitted.
Each fitter's API excludes eval data. The coordinator supplies eval data only
to frozen inference, and supplies labels only to scoring/stress construction.
Trial IDs sent across the logical edge boundary are opaque hashes.

Existing MIRepNet EA tokens contain source-subject EA tokens and target tokens
whose EA uses the full balanced adapt half. They are valid for balanced tests.
For 75:25, those tokens cannot satisfy subset-only EA. Default `strict` policy
marks these teacher/collaboration cells unavailable rather than silently violating
protocol. User authorization is required to override the explicit prohibition on
backbone re-extraction or to label a balanced-cache protocol exception. An
exception is not a matched strict-EA result and remains recorded visibly.

## Operator details

AdaBN uses one full-adapt pass with dropout off, all BN layers training, reset
buffers and cumulative momentum. Stores PyTorch unbiased variance; eval freezes
buffers. TENT: 10 Adam steps at .001, only BN/LN affine parameters, entropy;
SHOT-IM: classifier frozen, feature parameters adapted, 10 Adam steps .0005;
teacher SHOT-IM uses .001. Both disable dropout, update BN on adapt and refit
terminal BN statistics on adapt once, then eval. These are explicit inductive
variants, not online-transductive TENT or full pseudo-label SHOT. Sources:
[TENT](https://arxiv.org/abs/2006.10726), [SHOT](https://arxiv.org/abs/2002.08546).

ADFCNN's full-span Conv2d is an exact flattened affine readout followed by native
LogSoftmax. Feature centering uses pre-LogSoftmax affine logits; native raw/logit
calibrations preserve native outputs. The affine algebra is tested before
LogSoftmax; equivalence is not falsely claimed for log-probability centering.
Native max-norm forwards can change weights in eval; extraction/inference always
restore input state. Source checkpoints remain in RAM, isolated by deep copies.
Scratch KD: native student batch/wd, 100 epochs .001, cosine, T=2; warm KD:
30 epochs .0005, wd .0001, same native batch, cosine, T=2. All gradient clipping
norms are 1. No early stopping/target-label decisions. Smoke uses separate
2-epoch/2-step artifacts and never contributes to final reports.

Stress sampling: exact 3k:k and k:3k with k=floor(min(n0,n1)/3), dedicated
SHA256-keyed seed/dataset/subject/polarity RNG, sample without replacement,
restore chronological order. Same total count across polarities and all methods;
eval indices are unchanged. Average polarity scores within seed, seeds within
subject, then equal subjects. Original chronological halves need not be exactly
class balanced: `balanced` names the unchanged historical split; record actual
counts. Subsampling also reduces adapt N, so a balanced-vs-stress difference
cannot be attributed exclusively to prevalence. No label is exposed to fitters.

## Execution and outputs

`python -B -m experiments.loso.run_tta_vs_sfkd_arena --phase all --gpus 0 1 2 3`
performs teachers, students, then reports. `--phase teachers|students|report`
and dataset/student/teacher/subject/seed filters support audited resumption.
Run the same command with `--smoke --subjects 0 --seeds 666` first. Controller
lock limits concurrent dispatchers; <=4 workers, nice 10, numerical/torch threads
1, no loader workers, GPU util <=10% and free >=8192 MiB before each assignment,
poll >=10s. No unrelated process is changed. Failed workers stop further dispatch;
already-running arena workers finish their isolated fold.

Runtime root: `/data1/llx/BigSmallcollab/results/loso/tta_vs_sfkd_arena_v1/`.
Final reports: real checkout `results/tta_vs_sfkd_arena_v1/`.
Fold result identity contains exact recipe, source/cache hashes and code hashes;
resume validates identity and retained predictions and never requires weights.
Reports recompute every metric from checksum-verified predictions, require all
three seeds/both polarities per subject and all 9 subjects for final summaries.
Incomplete cells remain blank. Source/code changes reject reuse. No Git commands
that stage, commit, or push are used.
