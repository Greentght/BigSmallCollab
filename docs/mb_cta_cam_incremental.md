# Incremental class temporal transfer on matched CAM supervision

The observed IFNet CAM-only gain exceeds the prior native MB-CTA gain. The experiment asks whether teacher class temporal structure adds information after the identical label-supervised CAM head is already present. It does not tune parameters using the outer test.

The hypothesis is that detached CBraMod block readouts retain useful sample-specific class temporal structure. Uniform targets control for temporal smoothing; trial-rolled targets control for the marginal teacher signal without the correct sample association. All six arms keep identical CAM initialization (offset 910007), CAM CE weight 1, native CE optimization and replayed initialization/dropout positions. In the head family transfer acts on TemporalCAM maps; in the native family it acts on `stem.power × fc.weight` while retaining exactly the same CAM head and supervision. Teacher block probes receive detached features and calibration labels only; teacher parameters receive CE only. Auxiliary pointwise linear CAM plus averaging is an average-feature linear classifier and does not by itself establish temporal localization.

Two 100-epoch subject-0/seed-666 zero-transfer jobs must match retained CAM student predictions exactly and retained CE teacher predictions exactly before any full-arm submission. All 27 CE and CAM sources are hash-checked and trial-aligned; none are regenerated. Historical CAM training also supervised the teacher's own CAM head. Its teacher accuracy must retain that historical identity; the incremental experiment uses the CE teacher trajectory. Missing historical auxiliary-head predictions stay unavailable.

Before the new outer-test results are inspected, retain a transfer mode as evidence for incremental sample-specific teacher benefit only if its paired subject mean accuracy gain has a positive 95% t-CI lower endpoint against CAM, uniform and shuffled, with exact teacher CE predictions. Report each mode independently; a positive mean with uncertainty spanning zero is inconclusive. Report harmful outcomes and discard unsupported mechanism claims. These are marginal, unadjusted intervals, not multiplicity-controlled confirmatory evidence; this single dataset/pair remains limited evidence even if all controls pass.

Average seeds 666/667/668 within each subject before paired comparisons (9 subjects, t critical 2.306004). Report accuracy and balanced accuracy separately, main and auxiliary heads, subject signs, seed stability, calibration-training diagnostics at epochs 10/50/100, wall time and resources. Diagnostics are descriptive training measurements; outer-test outcomes are final evaluation, with no further selection. Uniform/shuffled diagnostics describe the target actually optimized; real-target losses in those arms are not silently inferred.

Run with the retained PyTorch 2.1.0+cu118 environment:

```
/home/lixinli/anaconda3/envs/mirepnet/bin/python -u -B -m experiments.bidir.queue_mb_cta_cam_incremental --workers 4 --poll-seconds 10
```

Artifacts, per-run logs and scheduling records use `/data1/llx/BigSmallcollab/results/bidir/mb_cta_cam_inc_v1/`. Only after all 162 jobs finish, the report writer exports `summary.json`, `summary.csv`, and `report.md` through `experiments.storage.require_report_output` to the real checkout `results/mb_cta_cam_inc_100_v1/`. The existing shared lock, ten-worker budget, dynamic utilization-first GPU selection, 8-GiB guard and CUDA-registration wait remain enforced. Each worker is launched with nice 10 and all seven CPU limits at 1; there are no DataLoader workers.
