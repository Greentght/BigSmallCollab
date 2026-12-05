# WCC-KD v2: predeclared targeted schedule fix

The v1 report diagnosed a rising effective KD/main-CE gradient ratio as main CE
shrinks, and near-saturated calibration entropy gates late in teacher training.
The falsifiable hypothesis is that weaker, earlier, time-limited peer supervision
preserves useful sample-aligned transfer while eliminating late teacher gradients.
Teacher generalization is not inferred from calibration probe training accuracy.

The exact transfer operation, direction, teacher feature location, entropy gate,
student CAM, optimizer, native batch/update counts and ce_rng_replay are unchanged.
The student objective remains main CE + 1.0 CAM CE + effective_weight * KD. CAM
seed offset is 910007; the teacher probe learns detached features and cannot
change the teacher CE trajectory. No frozen CE, cam_only or v1 runs are repeated.

Every pair and arm uses the same v2_decayed module parameters in
`configs/methods/window_class_cam_kd_v2.yaml`: KD weight0.25, temperature4,
warmup5, ramp10, hold end35, cosine decay end60. One-based epoch weights are
0 through5, 0.025 at6, 0.125 at10, 0.25 at15..35, 0.0863728757 at50 and exactly
0 at60..100. The last40 epochs use only CE+CAM. Both optional decay endpoints
must be supplied together; None preserves the exact v1 flat-ramp computation.
The original runner defaults and original v1 parameter YAML remain unchanged.
Historical frozen v1 hashes are preserved; a code change does not relabel or
resume a historical v1 run under a new identity.

The 243 fixed jobs are three arms (window_cam_kd, shuffled_window_kd,
uniform_smooth), subjects0..8 and seeds666/667/668 on cbramod_ifnet/BNCI2014001,
cbramod_eegnet/BNCI2014004 and mirepnet_eegnet/BNCI2014004. Shuffled maps/gates
use the identical schedule; uniform is teacher-free but keeps matched probe
computation. Thus any window-vs-control gain requires sample-aligned peer
information beyond student label supervision or uniform regularization. This
experiment changes schedule start, amplitude and decay jointly, so it does not
identify each scheduling component's separate causal contribution.

Predeclared retention requires a strictly positive lower paired 95% accuracy
CI against each of matched CE+CAM, v2 shuffled and v2 uniform. Report CE and v1
contrasts as well. Average the three seeds per subject before computing the nine
subject deltas, t(8)=2.306004, and positive/zero/negative counts. Intervals are
unadjusted. Nonpositive or uncertain required contrasts prohibit a validated
gain claim. No test-driven tuning, extra arms or architecture changes are allowed.

Calibration training-batch diagnostics at epochs1/10/20/35/50/100 measure
weight, selected/shuffled losses, mean gate, probe accuracy and weighted KD/main
CE gradient cosine and norm ratio at the first trainable weight tensor. Expected
effects are reduced active-window ratios and exactly zero late KD gradient;
a 0.5–1.5 active-window ratio is a hypothesis, not a hard cap. The schedule does
not desaturate teacher gates or prevent teacher overfitting. Its testable action
is to remove those late gradients from the student. Historical v1 epoch35 and
full-cohort CE/CAM auxiliary/averaged/window predictions are unavailable; report
null and do not infer them from one parity anchor. Feature-coordinate windows
are nominal seconds and do not establish temporal localization.

Run `python -B -m experiments.bidir.queue_window_class_cam_kd_v2 --workers 4
--poll-seconds 10` in the retained CE CUDA environment (torch2.1.0+cu118). The
controller revalidates retained v1 zero-KD parity without retraining, freezes
sources and training dependencies, uses the shared GPU admission lock, checks
utilization first and at least8GiB free VRAM, waits for CUDA registration and
allows fewer than3 processes on saturated GPUs. Local/shared worker limits are
4/10; workers use nice -n10 and all numerical/PyTorch threads1, loader workers0.
Other jobs remain untouched. Runtime outputs and dispatch logs go to external
`results/bidir/wcc_cam_kd_v2/`. Only after all243 jobs validate does
`experiments.bidir.report_window_class_cam_kd_v2` export summary.json,
summary.csv and report.md to the checkout's real
`results/wcc_cam_kd_v2_100_v1/`. Generated reports remain unstaged.

Evidence: `results/wcc_cam_kd_100_v1/report.md`, retained v1 frozen identities and
predictions, and the user-specified schedule. Executed manifests, hashes,
diagnostics, runtime cost and final retain/inconclusive decisions live in the
external experiment root and final compact reports.
