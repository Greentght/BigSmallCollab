# Window-wise Class-Axis CAM KD: fixed minimal validation

The motivating offline observation is weaker boundary-bin classification in shallow
CNN CAM maps, together with informative low-entropy transformer window outputs.
This observation motivates a test; it does not establish a transfer benefit.

Hypothesis: aligned class distributions in teacher temporal bins provide additional
sample-specific supervision beyond a student's own CAM label CE. Transfer is
teacher-to-student only, from the final CBraMod backbone (electrodes concatenated,
never averaged) or MIRepNet transformer to the student's TemporalCAM. The linear
teacher readout learns calibration-label CE on detached features with separate
AdamW and cosine decay. It cannot alter teacher features or the CE trajectory.

All arms pool maps to four bins. KL sums over classes, not time; T=4 probabilities
receive T=1 entropy confidence weights. The gate is continuous 1-H/log(K), not a
top-quartile selector. Uniform targets use gate one. Batch-shuffled maps and gates
are rolled together within each native student batch. Trial broadcast uses the
untouched teacher main logits and their trial-level gate, repeated across bins.

The four explicit fixed entries per pair live in
`configs/methods/window_class_cam_kd.yaml`. Student objective is native main CE +
CAM CE + 0.5*ramp*window KL. Ramp is zero through epoch 10, increases through 20,
then stays at one. The CAM initialization offset is 910007; teacher probe offset
is 920003. Each model retains its own CE anchor initialization, historical forward
RNG counters, native optimizer, batch, update counts and cosine schedule. Teacher
and probe train on native teacher batches first each epoch. Pre-update teacher
maps/main logits are detached and matched by calibration row for student updates
within that epoch. No additional teacher evaluation forward changes its buffers.

Three 100-epoch s0/seed666 zero-KD jobs must exactly reproduce frozen teacher CE
and standalone student cam_only argmax predictions before the 324-job sweep.
MIRepNet/EEGNet uses the CBraMod/EEGNet standalone student baseline. Every full job
also requires exact teacher CE predictions and verified UID/label order. Native
forward logit parity evidence is retained for historical anchor RNG tracing.

Predeclared decision: retain a transfer arm as an incremental improvement only
when the lower 95% paired subject t-CI is positive against CE+CAM, shuffled targets
and uniform smoothing. Window-specific transfer must additionally exceed trial
broadcast. Average seeds 666/667/668 per subject before estimating nine paired
subject deltas (t critical 2.306004). Report both models, main accuracy and balanced
accuracy, each head, four bin accuracies, seed stability, compute cost and failed
or inconclusive comparisons. Intervals are unadjusted; no test-driven selection.

Calibration diagnostics at epochs 1/10/20/50/100 record selected KD, shuffled KD,
mean gate, probe accuracy and the weighted-KD/main-CE gradient cosine and norm
ratio on one training batch. Epoch 10 has zero transfer gradient and null cosine.
These diagnostics are descriptive rather than a causal proof. Auxiliary probe
capacity and computation are shared by all arms, including uniform smoothing.

The historical standalone reports retained only main predictions and pruned
weights. Auxiliary/average/window baseline metrics remain null. The authorized
zero-KD parity runs provide only single s0/666 descriptive CAM-window anchors;
they cannot substitute for the full baseline cohort. CE+CAM's teacher reference
is the independent frozen CE teacher, explicitly separate from the historical
CAM-supervised teacher. No baseline retraining is authorized here.

CAM readout plus averaging equals a linear classifier of average features. Four
pooled feature-coordinate bins are nominal one-second bins; convolutions and
global attention give overlapping/global receptive fields, so bin accuracy is
not a validated temporal localization measure. Boundary comparisons against
controls are available, but full CE+CAM boundary improvement is unidentifiable
without its missing retained predictions.

Run `python -B -m experiments.bidir.queue_window_class_cam_kd`. The controller
serializes parity jobs, gates the sweep, then admits at most four nice-10 workers
through the existing shared lock and utilization-first GPU policy (shared ten
workers, 8 GiB free, wait for CUDA registration). All numerical threads are one;
polling is at least ten seconds. Runtime, checkpoints and logs stay under the
external `results/bidir/wcc_cam_kd_v1/`; final reports are exported to the real
checkout `results/wcc_cam_kd_100_v1/` only after all 324 validations pass.
