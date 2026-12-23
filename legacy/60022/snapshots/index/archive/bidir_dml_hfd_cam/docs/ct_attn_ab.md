# C × T receivers: fixed litmus experiment

The historical EEGNet/001 auxiliary average can cancel signed temporal features.
Route A tests whether a learned signed channel–time matrix restores useful
teacher-map reception while permitting literal native linear folding. Route B
tests input-dependent modulation plus joint class–window KL. Both preserve native
CE recipes, replay each model's retained RNG positions, and use a strictly
detached spatial teacher probe. The receiver has no label CE. The probe alone has
its historical detached label CE; it cannot update the teacher backbone.

Use `configs/methods/ct_attn_ab.yaml` and the dedicated protocol, worker, queue,
and report modules. The three cells are CBraMod→IFNet/001,
CBraMod→EEGNet/001, CBraMod→EEGNet/004. Six complete 100-epoch zero-KD checks
(s0/666, both routes) must exactly reproduce native teacher and student CE
predictions. Then run 162 real jobs before 324 uniform/shuffled controls; every
arm uses subjects 0–8 and seeds 666,667,668. Retained CE, direct KD, aux-FC and
no-CAM baselines are verified by source hashes, parameters, ordered trials and
prediction artifacts. They are never resubmitted.

Route A uses F*A followed by pointwise readout, time average and four pooled
windows. Its fixed alpha=.5 ensemble is folded with W_eff=W*A/T. IFNet's native
classifier norm constraint is materialized and disabled on the eval copy. Each
job verifies logit error <1e-4, identical argmax, native module types and graph,
no hooks and no extra parameters/FLOPs. Unit checks require <1e-5 and profile
both native architectures. Route B uses F*(1+tanh(Conv1d(F))), pointwise readout,
WCC plus .5 times joint flattened class×4 KL at temperature 4. Entropy gates,
including their batch rolls, are shared by both losses. Uniform controls use
zero teacher logits and unit gates. KD is .5 after ten warmup and ten ramp
epochs. Main CE alone is returned literally at zero effective KD weight.

Diagnostics are prespecified on calibration training batches (epochs
1,10,20,50,100): aligned/shuffled WCC loss, teacher/student entropy, gate,
window KL, joint KL and main/KD gradient magnitudes and directions. Final tests
are for evaluation and explicitly post-hoc description of signed A statistics,
main/aux agreement and standalone auxiliary performance. No probes or parameter
selection are fitted on the test data. Positive scores alone cannot establish
phase cancellation or temporal localization. This design tests transfer with
fake-teacher controls; it does not isolate dynamic capacity from joint loss or
establish that a large model is universally the better teacher.

Report main and folded Route A endpoints, and main and averaged Route B
endpoints separately. Main B discards the receiver, while averaged B retains its
parameters and operations. Show accuracy and balanced accuracy separately,
subject means within seed then equal seed mean. No incomplete-arm average is
published. Paired subject differences average seeds first; use unadjusted
95% t intervals and show subject signs, seed variation and observed compute.
Retention requires positive lower accuracy CI against CE, no-CAM, uniform and
shuffled on the declared endpoint. Any wholly negative required contrast
supports removal; otherwise inconclusive. Direct and aux-FC contrasts add
context. These three historically selected cells and multiple comparisons
limit generalization. Do not stack the modules or tune after these tests.

Artifacts are external under `results/bidir/ct_attn_ab_v1` within the project
artifact tree; user reports are in the real checkout `results/ct_attn_ab_100_v1`.
Only temporary resume states are saved, removed on verified completion; no
trained weights are retained. Existing distillation artifacts are preserved.

Both queues use the shared dispatch lock and durable pending-CUDA ledger. Count
only NVIDIA compute PIDs whose `/proc` owner is `os.getuid()`, plus own pending
reservations, with a cap of four. Dispatch only to empty GPUs, >=16000 MiB free,
and utilization <=10%. Workers use nice=10 and one numerical/PyTorch thread;
controller nice=0, poll >=10 seconds, data-loader workers=0. The original all45
manifest is immutable. An explicit hash-bound resource amendment permits only
its scheduler, resource-policy test and the verifier's amendment handling to
change; no training identity changes. All 486 verified jobs and the final report
must finish before the detached all45 handoff is launched.
