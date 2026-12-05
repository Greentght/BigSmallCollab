# Matched Aux-FC KD Folded control

The observed WCC no_cam route combines decoupled teacher-only auxiliary learning,
temporal weight sharing, window targets and averaged inference. Its advantage
cannot yet be attributed specifically to temporal sharing/window alignment.
The falsifiable hypothesis is that a flattened auxiliary classifier trained only
on teacher trial logits can recover that benefit with the same zero-cost fold.
If WCC exceeds this control, the complete window route gains evidence; signal
source, receiver capacity and gate differences remain alternative explanations.

The exact native flattened fc/fc1 input feeds a separate unconstrained Linear of
the same dimensions. Its only data loss is detached trial KD, T=4 (all pairs)
or T=2 (CBraMod/IFNet only), entropy gated at T=1 and gate-sum normalized.
Native main CE, teacher CE, optimizers, schedules, split and per-model RNG replay
stay fixed. Maximum KD weight is .5 after 10-epoch warmup and 10-epoch ramp.
Auxiliary CPU initialization uses fork_rng(devices=[]) and offset 910007 plus
the retained model seed offset. Auxiliary optimizer lr/wd match the native head.
There is no auxiliary hard-label loss graph. Global student clipping includes
auxiliary parameters, as in WCC; this is a potential optimization mediator.

At alpha=.5, merge the two classifier weights/biases on an eval copy. IFNet's
effective native norm is materialized before folding and the copy's cap is
disabled. Original model weights and module types are preserved; the inference
graph and parameter count equal the native architecture.

Before any new final test evaluation, freeze all four arms (27 runs each),
three s0/666 zero-KD gates, calibration diagnostics and decision rule. Reuse all
retained CE, direct-fc and WCC controls after ordered prediction, identity and
source validation. Calibration batches at epochs 1/10/20/50/100 measure KD loss,
mean gate, weighted KD/main-CE gradient cosine and ratio on the first trainable
student weight. Standalone auxiliary accuracy and main/aux prediction agreement
are final test descriptions, not tuning targets.

Compare paired subject differences after averaging the three seeds; use all nine
subjects, df=8, t=2.306004, unadjusted 95% intervals, all subject deltas and sign
counts. Lower CI >0 supports improvement; upper <0 degradation; otherwise
inconclusive. Do not infer equivalence, temporal localization or superiority of
the teacher on every example. No module is automatically retained or stacked.
Historical-result-motivated follow-ups and final test descriptions are post-hoc.

Run `python -B -m experiments.bidir.queue_aux_fc_kd_folded` in the retained
PyTorch 2.1.0+cu118 environment after the dedicated pytest suite passes. The
controller stays nice 0; workers run nice 10, one numerical/PyTorch thread,
zero loader workers, at most four observed host GPU compute workers including
own pending CUDA reservations, >=8 GiB free, and >=10-second polls. Resource
accounting reads NVIDIA metadata only, never unrelated process command lines.
External pre-CUDA jobs remain unobservable without prohibited process inspection;
participating dispatchers share the existing resource lock.

All training state, logs and frozen identities live under external
`results/bidir/aux_fc_kd_folded_v1`; completed runs retain only small predictions,
metrics, diagnostics and provenance. Final report.md/summary.csv/summary.json
go in the real checkout `results/aux_fc_kd_folded_100_v1` and remain unstaged.
