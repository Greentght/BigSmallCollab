# WCC no_cam Folded: checkpoint interpretability Step 2

Scope: CBraMod/IFNet binary and four-class BNCI2014001, and CBraMod/EEGNet
binary; s0–s8 × seeds 666/667/668; Student CE, Direct fc KD, Aux-FC Folded,
WCC no_cam Folded, and verified frozen Teacher CE. This continuation authorizes
checkpoint recreation by exact frozen numerical replay because the original
evaluation folders retained predictions without model weights. Historical
sources, configs, production runners and unrelated queues remain read-only.

The failure motivating the suite is IFNet's stronger s_cam/folding benefit and
EEGNet's weak s_cam in Step 1. Hypotheses are (1) receiver logit scale affects
rescue versus corruption; (2) temporal averaging discards signed/cancelling
information; (3) collaboration alters geometry and physiologically relevant
sensitivity. Predeclared controls are calibration-only scale matching, fixed
α curves, pooled versus flattened ridge probes (fixed penalty 1), native weight
DC/AC decomposition, Teacher/Student-CE CKA, input perturbations, channel deletion
and weight randomization. All outer-test findings and representative subjects
are descriptive; no diagnostic selects a production recipe. A positive plot
does not establish causality or authorize another training condition. Unsupported
mechanisms remain inconclusive.

Storage: model states, sealed per-run analysis records, stage outputs, dispatch
evidence and temporary resume states use
`/data1/llx/BigSmallcollab/results/diagnostics/wcc_nocam_folded_step2_v1/`.
Teacher epoch targets use the external `cache/diagnostics/` tree. Final CSV/JSON,
Markdown and five 300-DPI PNG/PDF pairs use the real checkout
`results/wcc_nocam_folded_interpretability_step2_v1/`, guarded by
`experiments.storage.require_report_output`; reports stay unstaged. Broadband
source, exact 22-channel montage, ordered UIDs, labels and frozen source hashes
are checked. No source EEG/pretrained weights are copied into the checkout.

The fast gate replays s0/666 across all three cells and all four student arms
before any remaining group is dispatched. Every saved prediction head must have
zero differing argmax values, with identical ordered UIDs/labels. Folded models
must have raw-logit max error <1e-4, unchanged argmax and zero added
parameters/FLOPs/hooks. Any mismatch is terminal and suppresses final export.
Training resume states restore native optimizer/model/RNG/sampler state;
pre-evaluation model capture allows interrupted completion to finalize without
retraining. Sealed, identity-checked analysis records skip completed groups;
per-arm stages resume expensive IG/perturbation work.

Modules: confidence/ECE/NLL/Brier and four quadrants; feature polarity,
cancellation, ridge probes and weights; penultimate geometry and fixed-seed
t-SNE on s6/s0/s4, seed666, all cells; IG (20 trapezoidal intervals, calibration
mean waveform baseline), sensorimotor ROI/hand LI, calibration Haufe forward
patterns, both band-stop and in-band phase scrambling for five bands, input
1s occlusion and circular shifts; MoRF/LeRF/Random full-channel deletion AUC
plus randomized-weight sanity. CBraMod lacks a comparable sensor-spanning first
spatial filter; its Haufe statistic is explicitly inapplicable. All other
Teacher-CE interventions cover the full cohort. IG fixes the unperturbed
predicted logit target and deletion rankings use no test labels. ±50ms rounds to
±52ms at 250Hz. Pointwise linear readout plus averaging is an average-feature
linear classifier; input sensitivity is not a CAM localization claim.

Run from the checkout using the mirepnet interpreter. Set all numerical thread
variables to 1 before imports; append cbramod site-packages to PYTHONPATH only
if needed. Never change conda environments. All suite processes run at nice10,
PyTorch intra/inter-op threads1, loader workers0. Dispatch uses the shared lock
and durable reservations: maximum two suite workers, shared limit10, at least
8192MiB free, utilization-first selection; 100% GPUs require fewer than three
compute/pending workers. CUDA registration must precede another same-GPU
assignment. Polling is at least ten seconds; unrelated processes are untouched.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_THREAD_LIMIT=1 NUMEXPR_MAX_THREADS=1
export BIGSMALLCOLLAB_CPU_THREADS=1 PYTHONDONTWRITEBYTECODE=1
nice -n 10 /home/lixinli/anaconda3/envs/mirepnet/bin/python -B -m pytest -q tests/test_wcc_nocam_folded_step2_mechanisms.py
nice -n 10 /home/lixinli/anaconda3/envs/mirepnet/bin/python -u -B -m diagnostics.wcc_nocam_folded_step2_mechanisms --inventory
nice -n 10 /home/lixinli/anaconda3/envs/mirepnet/bin/python -u -B -m diagnostics.wcc_nocam_folded_step2_mechanisms --run --parity-only --workers 2 --poll-seconds 10
nice -n 10 /home/lixinli/anaconda3/envs/mirepnet/bin/python -u -B -m diagnostics.wcc_nocam_folded_step2_mechanisms --run --workers 2 --poll-seconds 10
```

Final export requires all 81 validated groups. Accuracy averages subjects within
seed then seeds equally; paired differences average seeds within subject before
the nine-subject t interval. Undefined optional quadrant statistics retain valid
counts without full-cohort intervals. PNG/PDF existence, nonempty bytes, PNG
dimensions and DPI are verified before pruning. Only suite-owned temporary
checkpoints/teacher targets may then be removed; keep compact checkpoints for
s6/s0/s4 seed666 under `representative_checkpoints/`, plus reporting records and
provenance. Completed-result readers must continue without pruned states and
must never silently retrain completed runs.
