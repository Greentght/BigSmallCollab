# Matched direct native-classifier KD control

The retained WCC no_cam condition receives detached teacher information through
a temporal shared linear head and averages that readout with the native head
at inference by literal linear folding. Its results alone cannot establish
whether that route adds value beyond conventional logit distillation.

The falsifiable hypothesis is that the receiver/folding route improves student
accuracy compared with native-classifier KD at matched temperature, entropy
gating, CE initialization, preprocessing, calibration/test split, native batch
and update count, optimizers, schedule, seeds and budget. Direct KD uses only
the native `fc` (IFNet) or `fc1` (EEGNet), with no auxiliary parameters, spatial
probe, feature hooks, or folding. Teacher trial logits are detached and captured
on each native teacher training forward before its CE update. "Frozen teacher"
means a frozen CE **trajectory**, rather than an eval-mode checkpoint.

The seven requested fixed arms are T=4 classic and T=4 gated on the three
selected pairs, plus T=2 gated on CBraMod–IFNet/BNCI2014001. Each has 9 subjects
and seeds 666/667/668, 100 epochs, KD weight .5, 10 warmup epochs and 10 ramp
epochs. Three zero-KD s0/666 runs must match both retained native CE predictions
exactly before any nonzero-KD run is submitted. No reference is retrained.

The loss is trial-level T² KL(teacher || student). Classic uses a batch mean;
gated uses T=1 teacher normalized-entropy confidence and a gate-sum denominator
plus 1e-8, as requested. The gate operates on teacher trial logits here; WCC's
gate operates on its own probe's window logits. Matched scalar hyperparameters
therefore do not imply identical targets or identical numerical gates. WCC also
has a trained spatial probe and receiver, so a difference does not isolate
receiver geometry from those other route components. The classic-vs-gated
contrast helps assess confidence reweighting; T=2 is a predeclared control,
not a temperature chosen from these outer test outcomes.

Calibration training-batch diagnostics at epochs 1/10/20/50/100 measure KD
loss, mean gate, CE-vs-weighted-KD gradient cosine and norm ratio on the first
trainable student weight, and effective weight. Warmup cosine is undefined and
the KD gradient norm is zero. No diagnostic fits on the outer test.

Report Accuracy and Balanced Accuracy separately: equal subject mean within
seed, then equal seed mean. Paired differences average seeds within each of 9
subjects first; use t(8)=2.306004 and unadjusted 95% intervals. Lower bound >0
supports improvement, upper bound <0 supports degradation, otherwise the
comparison is inconclusive. This follow-up was motivated by previously seen
results; all outer-test conclusions are post-hoc, with no automatic model or
parameter selection. A WCC advantage over these controls supports the complete
WCC route, not temporal localization or a particular internal mechanism.

Every completed job verifies exact ordered teacher test predictions against
the unique retained CE, native parameter recipes, source/split identities and
RNG replay evidence. Run artifacts and temporary resume files are external at
`/data1/llx/BigSmallcollab/results/bidir/direct_fc_kd_v1/`; completed jobs retain
only metrics, predictions, diagnostics, history and provenance. User reports
are real files under `results/direct_fc_kd_100_v1/` and remain unstaged.

The dedicated queue uses one thread per numerical backend and PyTorch worker,
zero DataLoader workers, controller nice 0 and effective worker nice 10, at
least 10 seconds between polls, an 8 GiB GPU free-memory guard, and at most four
observed host GPU workers including unrelated GPU PIDs and own pending CUDA
workers. It reads only GPU resource metadata for unrelated jobs, never their
command lines or artifact trees. Dispatch is serialized with the existing
shared resource lock, and a selected GPU must register the assigned CUDA PID
before it can be assigned again. No unrelated job is altered.

The resource-only adapter `experiments.bidir.direct_fc_kd_persistent_resource`
keeps an assigned CUDA process alive across successive independent jobs. Start
it with the same `--workers 4 --poll-seconds 10` arguments; `--report` invokes
its final resource auditor. The original trainer, protocol, report files and
their frozen hashes remain unchanged. Each job rebuilds its native models,
optimizers and RNG streams, validates predictions, and removes resume state.
Separate policy, transition, process-launch and per-job dispatch records prove
that reusing an already counted process does not add a host worker. Resource
sampling within each process remains at least ten seconds apart. This adapter
was introduced after the independent queue repeatedly filled short openings;
completed jobs are reused without rerunning them.
