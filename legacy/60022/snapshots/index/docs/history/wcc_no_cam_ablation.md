# WCC-KD: remove student CAM hard-label CE

The observed question is whether the receiver CAM head needs its own label CE
when it already receives teacher class-distribution targets. Competing hard-label
and soft-label gradients could reduce useful teacher transfer. The falsifiable
hypothesis is that removing only the CAM CE term improves native-main and/or
fixed folded inference relative to the unchanged WCC v1 recipe. A degradation
would instead support retaining label anchoring; overlapping uncertainty is
inconclusive. This is an explicitly requested fixed ablation, not a new module
or a search using the outer test.

Run exactly 81 jobs: cbramod_ifnet/BNCI2014001, cbramod_eegnet/BNCI2014004,
mirepnet_eegnet/BNCI2014004; subjects 0..8, seeds 666/667/668, 100 epochs.
`configs/methods/wcc_no_cam.yaml` owns a copy of each v1 window_cam_kd entry,
with only cam_weight changed from 1 to 0. Preserve native model preprocessing,
verified broadband sources, calibration/test splits, initialization, independent
CE RNG replay, batch sizes and update schedules. Head offset910007, KD weight.5,
temperature4, warmup10, ramp10 and fixed alpha.5 are unchanged. The teacher
continues its independent CE trajectory and must exactly match frozen CE
predictions, not merely its rounded accuracy.

The student objective is CE(main) + effective_weight * WCC. The CAM hard-label
loss is absent from the backward graph at zero weight. Its parameters remain
in the student optimizer; during zero-KD warmup they have grad=None and receive
no optimizer/weight-decay update. Once KD starts they receive exclusively WCC
data gradients, alongside unchanged optimizer regularization. Shared backbone
features still receive main CE gradients, and the detached teacher probe is
label-trained. Removing direct hard-label CE from CAM does not establish the
absence of all label/teacher conflicts. Global clipping and loss scale provide
alternative explanations of any performance change.

Compare frozen CE, retained single-model CE+CAM controls, retained WCC v1 and
new no-CAM runs. Verify UIDs, labels, parameters, completion hashes and native
forward parity. The same EEGNet CE+CAM controls can be reused for both teachers
only with the retained exact cross-pair anchor check. Historical v1 average-head
predictions provide algebraic folded metrics; literal folding was verified on
retained anchors, rather than all unavailable historical checkpoints. New runs
must all verify native folded logits within1e-4, zero differing predictions,
zero additional inference parameters/FLOPs and no CAM hook in the folded model.

Predeclare five subject-paired accuracy contrasts: no-CAM main vs CE,
vs CE+CAM main, vs v1 main; no-CAM folded vs CE+CAM folded and vs v1 folded.
Average three seeds within each of nine subjects; use unadjusted descriptive
95% t intervals with df8 and critical value2.306004, pos/zero/neg and all nine
deltas. Report Balanced Accuracy separately, seed stability, teacher scores,
worker cost, CAM auxiliary accuracy and four nominal window accuracies.
For each pair and inference endpoint: remove CAM CE only if the lower bound
for no-CAM minus v1 is strictly positive; keep if the upper bound is strictly
negative; otherwise declare inconclusive and keep the existing recipe pending
independent validation. Opposite endpoint results must be reported separately.
This fixed test evaluation supplies post-hoc evidence, not an independent
validation of a selected recipe or proof of a gradient-conflict mechanism.

Diagnostics use one calibration training batch at epochs1,10,20,50,100:
KD/shuffled loss, entropy gate, teacher-probe accuracy, effective KD-to-main
gradient cosine and norm ratio. Epoch1/10 KD gradients are zero and cosine is
undefined. Nominal feature windows do not prove temporal localization; CAM is
a pointwise linear map plus averaging, equivalent to an average-feature linear
classifier. No new probes or choices are fitted to final test outcomes.

`python -B -m experiments.bidir.queue_wcc_no_cam --workers 4 --poll-seconds 10`
uses the retained PyTorch2.1.0+cu118 environment. The reporter is implemented
before launch and called automatically only after all81 completion records
validate. Queue and workers use one numerical CPU thread, workers run at nice10,
and shared utilization-first GPU policy reserves8GiB, enforces shared10/local4,
and waits for CUDA registration. Existing unrelated jobs are untouched.
Artifacts/logs live in external `results/bidir/wcc_no_cam_v1`; compact JSON/CSV/MD
reports live in the checkout's real `results/wcc_no_cam_100_v1` and stay unstaged.
Resume checkpoints are temporary and removed by the runner on completion.

Completion reader correction: MIRepNet's existing `isolated_reference_stream`
records initial model hashes rather than pair-replay `native_forward_parity`.
A versioned validation layer checks that retained isolated CE hash and protocol;
pair-replay models still require exact native-forward parity. Numerical runner,
original frozen protocol, parameters and frozen identity remain unchanged. The
queue/worker wrappers and report record their separate validation policy hashes.
Three already-finished MIRepNet evaluations were validated and finalized from
retained predictions and full 100-epoch histories; no completed run was retrained.
The correction is documented separately in external validation-recovery evidence.
