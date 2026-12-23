# Physiological head distillation: predeclared experiment

The diagnosed problem is that a frozen shallow FM can encode both motor
physiology and nuisance, while a temporal auxiliary classifier can become
collinear with the native student readout. The falsifiable hypothesis is that
predicting explicit sensorimotor factors from frozen shallow representations
denoises physiology and supplies useful complementary training gradients.
Pretraining must add value beyond an untrained reservoir, and the FM must add
value beyond physiological targets alone. Label-supervised auxiliary learning
by itself does not establish transferred knowledge.

Step A uses both BNCI001 tasks, all nine subjects and seeds 666/667/668. The
fixed 30/70 split and model adapters are reused. MIRepNet B1, CBraMod B3 and
NeuroGPT B1 are strictly frozen; MIRepNet/CBraMod random controls are reset
before freezing. No FM optimizer exists. All factor bases, scalers, heads,
regularizers and aggregation weights are fitted to calibration data only.
The six factors are four bandwise tangent-space PCA-16 Ridge classifiers,
four-band CSP/shrinkage LDA, and time-dynamics PCA-8 Ridge. Factor columns use
training-fitted unit centered-logit standard deviation. The physiological
bottleneck uses one joint PCA-16 over the concatenated four-band tangent
spaces, plus FBCSP and ERD PCA-8, matching the reference Stage A. Its size
is 40 for the binary task and 88 for the four-class task. The four separate
PCA-16 spaces belong to Form-1 factor classifiers. The standalone Riemannian
anchor uses the full concatenated tangent spaces with exact LOO Ridge.
Nuisance PCA-8 is diagnostic only; residual task prediction is direct Ridge.

Partitions are persisted stratified five-fold identities. Every outer fit
rebuilds bases and OOF factor targets inside its own available training rows.
Internal five-fold validation independently selects each joint head's
regularization from [.01,.1,1] using that head's OOF NLL.
Both joint heads use beta=1, deterministic full-batch L-BFGS (60 iterations),
and exact train-span feature reduction. LOO Ridge is the analytical SVD
implementation in `physio_projection_lib`, standardized with 1/sqrt(D).
Training targets and full-test fits have distinct provenance.

Default Form 1 is projection plus one residual task column; default Form 2
is the two-stage physiological bottleneck. The joint alternative is selected
only with at least .01 nats better OOF NLL and no loss of OOF accuracy.
For honest OOF targets this family selection happens again inside each outer
fold. Global OOF selection controls the full-calibration fit only. No test
metric enters selection. No residual subspace is added to primary Form 2;
this optional architecture is deliberately deferred to preserve its meaning.

OOF Form-2 PCA/CSP frames are fold-local. Block order and PCA loading signs
are deterministic, but rotations and CSP filters can differ. OOF logits use
the fold's readout, never the full-calibration readout. Student inference uses
the full-calibration readout trained on inner-OOF projected physiology. Frame
variation remains an alternative explanation when comparing in-sample and
OOF feature targets; this experiment does not claim identical coordinates.
Nested head-family selection can also differ between an outer OOF fit and
the full-calibration fit. The comparison is between honestly selected fitting
pipelines, not a change of target sampling alone with identical fitted heads.

Step B covers the six requested cells and seven arms, with 100 epochs and
each student's retained native CE initialization, dropout stream, optimizer,
batch/update schedule and data identities. Completed CE references are reused
after ordered prediction/label/UID verification. Three full 100-epoch Zero-KD
gates replay IFNet, EEGNet and ADFCNN before any full KD training. Auxiliary
initialization preserves CPU/current-device CUDA generators. Auxiliary heads
have no dropout, no label CE, the native LR, detached feature warmup for five
epochs and a five-epoch ramp to .5. Main/auxiliary gradient clipping is separate
so detached warmup does not rescale native CE gradients. Auxiliary effective
weights receive the native classifier's row norm constraint. Form 2 preserves
the frozen readout using a pseudoinverse correction to its projection.
The no-physiology KD control uses the residual task column's inner-OOF
unit-standard-deviation scaling. This is the same pure frozen-FM Ridge,
independent of the physiological columns; matching scale prevents an unscaled,
near-uniform Ridge target from making that falsification control too weak.
When KD is disabled for a parity gate, auxiliary pre-alignment/updates are
disabled and deployment uses alpha=0. Both native and deployed predictions
must match retained CE. Enabled KD arms all keep alpha=.5.

Form-2 readouts can have very large coefficients on denoised coordinates with
tiny variance. Use the same train-only affine parameterization in every cell:
`Phi_S = mu + diag(s) (A_parameterized f + c_parameterized)`, where `mu` and
the initial scale come from the full-calibration teacher's predicted features,
and `s_j = min(max(std_j, 1e-8), 1/max(norm(V[:,j]),1))`. Each conditioned
readout column has norm at most one. The frozen physical readout V and bias,
physical teacher targets and physical alignment loss stay unchanged. Folding
uses `V diag(s) A_parameterized` and the corresponding affine bias. This is
an optimizer coordinate choice, has no extra inference cost, and is recorded
in every resolved Form-2 identity. Earlier unconditioned numerical failures
are archived separately; their results are not relabeled as this recipe.

The final copy retains precisely the native architecture. Form 1 aggregates
column weights; Form 2 composes its two affine maps. Alpha=.5 mixes this with
the native classifier. ADFCNN keeps its full-time convolution and LogSoftmax;
comparison scores are normalized mixtures. Every run must have <1e-4 maximum
output difference, no prediction mismatches, zero extra parameters and hooks.
CPU unit tests require <1e-5 and equal profiler FLOPs for all six form/model
combinations, exact multi-update zero-KD parity, held-label invariance and
frozen-teacher immutability. Runtime tests also check CUDA initialization RNG.

Diagnostics include main/aux/folded accuracy, centered-logit RMS ratio,
classifier cosine, first-backbone-weight CE/KD gradient cosine, calibration
NLL/ECE/entropy/collapse, test Haufe/Riem agreement, and train-fit nuisance
prediction R²/test correlations. Test physiology diagnostics are post-hoc
descriptions, not fit or selection inputs. Historical WCC/default/tuned,
Aux-FC and direct KD are read-only performance references; differing teacher
and optimization recipes prevent causal attribution to individual modules.

Paired inference first averages the three seeds within each subject, then
uses the nine subject differences for unadjusted two-sided t 95% CIs and
strict win/tie/loss. Retain a collaboration claim only if physiological FM
targets improve over both no-FM and no-physiology controls with positive
lower CI bounds and stable subjects/seeds. A negative upper bound supports
removal; overlap with zero is inconclusive. Multiplicity and frame variation
limit interpretation. Report negative findings and compute cost.

All caches, targets, states, logs and dispatch records stay beneath external
`results/diagnostics/physio_head_kd_v1/`. Reports alone use the real checkout
`results/physio_head_kd_v1/` via `require_report_output`. Four local workers,
ten shared workers, nice 10, one numerical/PyTorch thread, zero loader workers,
8 GiB free VRAM and utilization-first dispatch apply. The controller drains
its children on error/interruption and never terminates unrelated processes.

After queue completion, run `experiments.bidir.verify_physio_head_kd_results`
in the same one-thread environment. It checks retained scores/predictions,
all folding and CE gates, training-only selections, class-template collapse
and allocated training parameter counts. It also exports exact count-based
paired statistics: equal seed means and exact subject differences/variance
before the t interval, avoiding floating-point pseudo-wins for true ties.
The final verification supplements the main report and its CSV/JSON exports.
