# TSCSCD_EEG_ADAPTED_V1 implementation specification

## Scope and source audit

This is one EEG adaptation of the MIRepNet-to-IFNet pair on BNCI2014004,
session_3. Each fold loads train, feedback and target UID order directly from
the existing `sample_utility_c_metric_loso_seed666_v2` split manifest: seven
source training subjects, the next subject as a read-only feedback set, and
the held-out subject as the final evaluation set. Canonical dataset labels and
UIDs are checked against that manifest, but do not define a new partition.
The existing nine seven-source MIRepNet checkpoints, source targets, filterbank
inputs, epoch-10 IFNet warm-ups, and paired CE/KD student trajectories are
reused after identity and numerical audits.

The paper is *Teacher-student complementary sample contrastive distillation*,
Neural Networks (2024), DOI [10.1016/j.neunet.2023.11.036](https://doi.org/10.1016/j.neunet.2023.11.036).
The indexed [PubMed record](https://pubmed.ncbi.nlm.nih.gov/37989039/) and
[publisher record](https://www.sciencedirect.com/science/article/pii/S0893608023006597)
confirm the title, authorship, venue and high-level CSH, SSC and SSL components.
The publisher's full text was not accessible during this implementation, and
the checkout contained no full paper, formal supplement, or author-verified
implementation. Therefore the article's exact equations, tensor definitions,
W wiring, reductions and prediction fusion could not be independently checked.
No claim of strict reproduction is made.

The equations and choices below follow the task's fixed EEG_v1 protocol where
the paper implementation could not be verified. They are labelled adaptations,
not asserted to be the authors' exact implementation.

## Frozen data and training configuration

| Item | Setting |
|---|---|
| Dataset / session | BNCI2014004 / session_3 |
| Cross-validation | Existing nine-fold LOSO UID manifests; seven source, one feedback, one target subject per fold |
| Teacher / student | MIRepNet / IFNet, seed 666 |
| Class order | left_hand=0, right_hand=1 |
| Teacher source | Existing fold-specific seven-source fine-tuned checkpoint; frozen, eval/no_grad targets |
| IFNet input | Existing 4–16 Hz and 16–40 Hz filterbank input, 6×1000 per trial |
| MIRepNet preprocessing | Existing 8–30 Hz bandpass, per-source-subject EA, IDW45 pipeline |
| Optimizer / schedule | AdamW, lr 0.001, weight decay 0.01; cosine annealing, epoch-end step, T_max=100 |
| Batch / precision | 16 / FP32, AMP off |
| Warm-up | Shared original-head CE epoch 1–10 state; stage-two methods start at epoch 11 |
| KD | lambda=0.5, tau=2, tau² multiplier; class sum then batch mean |
| SSL coefficients | sigma1=0.1, sigma2=0.6, sigma3=0.3 |
| Checkpoint selection | Fixed epoch 100, no target-based selection |

The paper's high-level sample-contrast and multi-classifier ideas motivate the
experiment; the following mapping freezes the EEG_v1 conditions before target
evaluation.

| Condition | Heads | Teacher target | W | Regularizer |
|---|---:|---|---|---|
| BASE_CE (reused) | 1 | none | I | none |
| DELAYED_KD_ALL (reused) | 1 | original Teacher | I | none |
| KD_SINGLE_MATCHED | 1 | original Teacher | I | none; sigma1=0.1 |
| SSC_SINGLE | 1 | fixed real CSH SSC | I | none |
| KD_MULTIHEAD | 3 | original Teacher | I | none |
| SSC_MULTIHEAD_NO_REG | 3 | fixed real CSH SSC | learned bounded diagonal | off |
| SSC_SSL_FULL | 3 | fixed real CSH SSC | learned bounded diagonal | on |
| CSH_SHUFFLE_FULL | 3 | fixed shuffled CSH SSC | learned bounded diagonal | on |

The two reused references are historic controls and retain their original
training objective. In particular, the historic KD condition is not represented
as a fully matched control for the new sigma1=0.1 protocol. `KD_MULTIHEAD` is
the matched multihead reference for the sole primary comparison.

## Source-only CSH

For each source-training UID, the KD student is S, the CE student is S', and
the class columns are `[left_hand, right_hand]`. Probabilities are ordinary
softmax probabilities at temperature 1. The new fixed CSH uses only epochs
1–100; the shared epoch 0–10 captures are separately audited for equality and
epoch 0 never enters the score:

```text
D_i = sum(e=1..100) |p_i(e) - p'_i(e)|
B_i = sum(e=1..100) ((100-e)/100) p_i(e)
c_raw_i = D_i * B_i
```

Each fold min–max normalizes `c_raw` only over that fold's source-training UIDs.
When the range is zero, every normalized score is set to one so SSC leaves the
Teacher unchanged. `D`, `B`, `c_raw`, normalized scores, and hashes of each
trajectory are recorded. Scores are joined to training batches by `(fold, UID)`;
feedback and target samples are not used to fit CSH.

The shuffle condition applies one fixed seeded permutation within each
source-subject × true-class group after stable UID ordering. Groups with fewer
than two examples or constant scores are recorded as unshuffled. This preserves
the CSH marginal distribution; SSC probability clipping can still change the
applied transfer distribution.

## SSC probability adaptation

Because author-level details could not be verified, EEG_v1 treats Teacher
logits at tau=2 as a categorical distribution `q=softmax(z_teacher/tau)` and
adjusts KD probabilities. For true class `y`, the requested transfer is
`1-c_i`; its raw adjustment is audited for negative probabilities. The applied
transfer is capped at `delta=min(1-c_i, max(q[y]-1e-6, 0))`. It subtracts
`delta` from `q[y]` and divides that mass evenly among other classes. The result
is finite, nonnegative and sums to one. No extra softmax is applied after the
transfer. This nonnegative cap is an EEG legality adaptation, not a verified
author detail. This run does not add R-SSC or blend non-target probabilities
from S'. CE always uses the ground-truth label.

KL uses Teacher-to-Student `KL(q_target || softmax(z_student/tau))`, matching
the repository's existing EEG KD convention and `F.kl_div(log_p_student,
q_target)`. It is not possible to confirm whether the paper's symbolic
`KL(p || q')` uses the same argument order.

## IFNet heads and SSL adaptation

The three taps are actual points along the IFNet computation graph:

1. `stem.sconv`: shallow projected temporal feature map, before the parallel
   temporal branches.
2. `stem.interFre`: fused output of both temporal branches, before power pooling.
3. `IFNet.fc`: original classifier over the existing pooled log-power feature.

The parallel temporal branches are not reported as two depths. Auxiliary
shallow and middle heads time-average the channel feature map and apply Linear
classifiers. The original IFNet `fc` remains the deep head. All heads update the
same unfrozen backbone. Auxiliary-head construction uses a forked, fixed RNG so
it does not change the shared warm-up state or the continuing backbone random
stream. Its optimizer state starts fresh; original backbone/FC AdamW and cosine
scheduler state are restored from the shared epoch-10 checkpoint.

EEG_v1 uses per-head learned class weights `w=2*sigmoid(v)`, with `v=0` and
`W=diag(w)`. Thus initial W is identity and each element stays in `(0,2)`.
Effective logits are `z_eff=z*w`. KD conditions without learnable W use fixed
identity. The bounded diagonal parameterization is an adaptation and is not
claimed as the paper's matrix structure.

Each head's classification term is CE plus
`lambda*tau²*KL(q_target || softmax(z_eff/tau))`; multihead classification
loss is the mean across the three heads. For the full objective,
`R_shallow` and `R_deep` are average absolute W entries for the first two and
last head respectively:

```text
L = sigma1 * mean_h(CE_h + lambda*tau²*KL_h)
    - sigma2 * R_shallow + sigma3 * R_deep
```

`SSC_MULTIHEAD_NO_REG` keeps the same learnable W wiring and turns off only the
two regularizer terms. Head-wise raw and effective logit norms, W values,
training entropy/ECE and target calibration are recorded to check for logit
scale compensation. Multihead target predictions use the equal-weight mean of
the three tau=1 head probabilities; no target labels fit fusion weights.

## Controls, evaluation and inference limits

The primary comparison is the per-target-subject balanced-accuracy difference
`SSC_SSL_FULL − KD_MULTIHEAD`. Secondary paired comparisons are SSC_SINGLE vs
KD_SINGLE_MATCHED, KD_MULTIHEAD vs KD_SINGLE_MATCHED, SSC_SSL_FULL vs
SSC_MULTIHEAD_NO_REG, SSC_SSL_FULL vs CSH_SHUFFLE_FULL, and SSC_SSL_FULL vs
each historic reference. Each multihead condition also reports ensemble vs its
own deep head. Paired bootstrap resamples the nine target subjects 10,000 times;
secondary p-values are Holm corrected. Subjects are the resampling units, not
trials.

The nine folds share most training subjects and only seed 666 is run. These
results describe this fixed dataset, split and seed; they do not establish
general performance. Target UID/label identity in the existing split manifest
is read to verify the frozen partition. Target signals and labels do not enter
CSH, normalization, optimization, checkpoint selection or method decisions;
they are used for epoch-100 prediction metrics only after every one of the 54
new runs has completed. Feedback trials are excluded from optimization and CSH
and are used only in the audited split/provenance and existing read-only
diagnostics.

Expected compute budget: six new conditions × nine folds = 54 Student runs;
each is 100 recorded epochs with ten reused warm-up epochs and 90 newly trained
epochs (4,860 optimizer-epochs and 332,640 optimizer steps in total). The
one-fold smoke has six 12-epoch runs (two newly trained epochs each, 840 steps).
All nine CE/KD reference pairs and nine Teachers are reused if their hashes and
UID audits pass.

