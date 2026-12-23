# Literal CAM folding and the missing zero-teacher control

This fixed follow-up asks whether the apparent WCC average-head gain survives
comparison with the identical inference rule after single-model CE+CAM training.
No model, head weight, schedule or pair is selected using these final test scores.

The terminal CAM is a pointwise linear readout followed by temporal averaging:
it is an average-feature linear classifier. For channel-major features [D,T],
fold `W = (1-alpha) W_main + alpha W_cam/T` (broadcast over T) and
`b = (1-alpha) b_main + alpha b_cam`. Use alpha=0.5 without tuning.
IFNet directly flattens stem output; its internal dropout is identity at eval.
EEGNet has only eval-identity dropout and flatten after pooling3.
IFNet's native LinearWithConstraint projects weights on *every* forward, even at
eval. Folding first materializes that projection and sets the cloned classifier's
`max_norm=inf`, so the merged weights are not projected again. Module types,
state-dict keys, parameters and the native forward operations are unchanged.
Reloading a bare state dict into default IFNet must also restore `max_norm=inf`;
the folding helper returns a correctly configured inference model. This is an
inference transformation, not an equivalent continued-training recipe.

The falsifiable teacher hypothesis is that aligned teacher targets induce extra
complementarity beyond the CE+CAM heads alone. The decisive contrast is WCC v1
folded minus zero-KD CE+CAM folded. A strictly positive lower paired-subject
accuracy CI is needed against that control and v1 uniform/shuffled to support
incremental teacher gain on a pair. Otherwise report negative/inconclusive.
This does not establish temporal localization or prove that every teacher helps.

Run 54 zero-KD controls (two student/dataset cases, 9 subjects, seeds 666/667/668),
one MIRepNet/EEGNet cross-pair anchor, and two v1 anchors. Keep the frozen
standalone CAM recipe: main CE + CAM CE, CAM weight1, head offset910007,
ce_rng_replay, native per-model batch/update counts, 100 epochs. Teacher CE is
independent and checked against the frozen CE predictions; KD is identically
zero for controls. Teacher training/probe computation is retained in the runner
to preserve its original numerical operation order, but supplies no student loss.

Every new control must exactly reproduce retained standalone CAM main predictions.
Every native folded forward must agree with average-head logits within 1e-4 and
have zero prediction differences, zero added parameters and zero hooks. The two
v1 anchors must reproduce the historical v1 main/CAM/average predictions exactly.
The cross-pair EEGNet anchor must have identical main/CAM/folded predictions.
Original v1/v2 weights were not retained: historical comparison cells use their
validated saved average-head predictions (algebraic folded equivalents), with
literal real-run folding verified on the two specified v1 anchors. Do not claim
all historical checkpoints were folded or that float32 logits are bitwise equal.

Report Accuracy and Balanced Accuracy (%), equal subjects per seed then equal
seeds. Pair after averaging three seeds within each of nine subjects;
95% t intervals use df8, critical value2.306004, pos/zero/neg and all subject
deltas. Intervals are unadjusted, final/post-hoc descriptions; the retention
rule requires the three positive lower endpoints jointly. No extra tuning.
Keep teacher/student scores and actual worker cost separately.

Use `python -B -m experiments.bidir.queue_wcc_reparam_control --workers 4
--poll-seconds 10` with the retained PyTorch2.1.0+cu118 environment. Shared GPU
selection uses the utilization-first policy and shared lock/budget10, reserves
8GiB free and waits for CUDA registration, with nice10 and one CPU thread.
Run artifacts stay in external `results/bidir/wcc_reparam_control_v1`; compact
reports stay in checkout `results/wcc_reparam_control_100_v1` and are unstaged.
