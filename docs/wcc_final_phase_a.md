# WCC-Final P0 release and Phase A

WCC-Final preserves native CE, Direct fc KD, Aux-FC Folded, all historical
WCC versions and their original identities. Its only ADFCNN architecture change
is an external auxiliary receiver and its exact linear folding. The native
backbone, including `(attn @ v).reshape(B, N, C)` and residual, is unchanged.

The 1,000-sample input has 31 branch-1 pooling spans `[32p,32p+32)` and 38
branch-2 spans `[25p,25p+75)`. The receiver discovers these pool settings from
the model. Each branch separately overlaps four uniform trial windows and
normalizes overlap weights per window; corresponding branch windows are then
averaged with weight 0.5. These pooling-grid coordinates exclude spectral
convolution context and do not establish physiological or post-attention
locality. `audit_adfcnn_attention_locality` measures squared Jacobian and signed
impulse sensitivity before and after actual native attention, for both old and
new pooling, with input-window rows and output-window columns.

Folding uses `c = cat(0.5*A1.mean(0), 0.5*A2.mean(0))`, so the training four-window
mean and deployed auxiliary contribution use the same linear functional. It
preserves LogSoftmax, native module types, parameter shapes and parameter count,
with no inference hooks. Tests cover random and briefly trained models.

`configs/methods/wcc_final_all45.yaml` owns the exact recipe for all 45 MI
pairings. `frozen.json` includes current dependency hashes, official weight
content hashes (including NeuroGPT), actual reconstructed broadband splits,
calibration UIDs/counts, and historical frozen manifest hashes. Each new job
records its actual calibration count, scale, probe/head LRs and receiver version.

Historical readers validate original completion hashes, modules, frozen
identities, resource settings, CE traces, ordered UIDs/labels, metrics and
folding. The new reuse audit additionally checks WCC-Final optimization
semantics. It never edits a historical module field, even in memory. Expected
reuse is 423 v4 IFNet + 72 v2 AlexMI EEGNet + 342 v1 non-AlexMI EEGNet = 837;
423 historical ADFCNN and 9 v1 BNCI2014004 subject=1 EEGNet are rejected.
Historical dependency differences remain disclosed in `reuse_plan.json`.

All artifacts are under
`/data1/llx/BigSmallcollab/results/bidir/wcc_final_all45_v1/`; compact exports
are under the checkout's real `results/wcc_final_all45_100_v1/` directory.
Reports leave incomplete subject/seed cells blank. They retain original modules,
paths, versions and effective LRs and explicitly disclose prior test exposure,
15 changed ADFCNN cells and 6 LR-affected BNCI2014004 cells (3 overlap).

Use the labram Python environment, one CPU thread for all numerical backends,
`num_workers=0`, and nice >=10. The dispatcher takes the existing shared GPU
reservation lock, discovers legacy workers including Universal Brain without
altering them, caps shared workers at four, waits >=10 seconds between polls,
requires >=8 GiB free VRAM and uses utilization-first selection. Pending CUDA
registrations reserve their GPU. Stages never cascade automatically.

```bash
PY=/home/lixinli/anaconda3/envs/labram/bin/python
nice -n 10 "$PY" -B -m experiments.bidir.wcc_final_protocol --write-config --prepare
nice -n 10 "$PY" -B -m pytest -q tests/test_wcc_final.py tests/test_wcc_unified_pack4_v4.py tests/test_all45_nocam_vs_kd.py
nice -n 10 "$PY" -B -m experiments.bidir.queue_wcc_final --stage parity --workers 4 --poll-seconds 10
nice -n 10 "$PY" -B -m experiments.bidir.queue_wcc_final --stage spotcheck --workers 3 --poll-seconds 10
nice -n 10 "$PY" -B -m experiments.bidir.report_wcc_final
```

Phase A stops after nine real 100-epoch zero-KD runs and three current-code
cross-version prediction equivalence checks (one per teacher). Formal training
is a separate explicit stage, gated by those checks. Its 423 groups cover
exactly 432 pending jobs: both EEGNet and ADFCNN for BNCI2014004 subject=1,
ADFCNN only otherwise. Phase A does not launch that stage.

The first Phase A build exposed an additional numerical reproducibility gap:
CBraMod raw inputs, resampling and filter coefficients matched between labram
and the retained mirepnet environment, but `filtfilt` initial states differed.
WCC-Final now freezes the label-independent retained filter coefficients and
initial states, then executes the same odd padding and two `lfilter` passes in
labram. A synthetic fixture and four real calibration/test input pairs match
the retained NumPy 1.24.4 / SciPy 1.11.4 pipeline byte-for-byte. Other adapters
retain their existing paths. The corrected frozen identity records the numeric
backend and runtime package versions. The first build's complete evidence is
preserved under `phase_a/attempt1_original_labram_filters/`, including the two
failed CBraMod teacher parity checks (26 and 1 differing predictions), seven
passing native student/teacher checks and three passing equivalence checks.
No failed record was relabeled as passing.

## Full P0 execution

The user subsequently authorized all formal training after the Phase A gates,
followed by complete final reporting. Run the same single-threaded, nice-10
commands above, then explicitly execute:

```bash
nice -n 10 "$PY" -u -B -m experiments.bidir.queue_wcc_final --stage formal --workers 4 --poll-seconds 10
nice -n 10 "$PY" -u -B -m experiments.bidir.report_wcc_final
```

Completion requires 423 verified teacher groups, 432 new trainings, 837 audited
reused runs, 45 complete cells, nine real zero-KD parity jobs and three
cross-version checks. The final exporter records literal folding verification
counts and maximum error, original provenance, new/reused counts, blank cells,
equal-cell Accuracy rollups, and both overlapping before/after comparison sets.
Its workbook retains strict matched-reference comparison colors. Rollups weight
each teacher/student/dataset cell equally; each cell first averages subjects
within a seed, then equally averages seeds 666, 667 and 668.

The 2026-12-12 execution preflight found that the reporter had been edited ten
seconds after preparation, leaving its dependency hash stale. There were no
current-release parity, spot-check or formal jobs. The prepared manifests and
reports were preserved under the external artifact root's
`phase_a/preflight_report_hash_20261212T151114Z/`. After adding the final report
fields, preparation audited the original 837/432 reuse split again and froze
identity `811da0a28cc923ec3d4cf2a07637b101c96b3b2cd33867f1addb3b6c3dce05a7`.
An explicit comparison verified that only the reporter dependency hash changed;
training code, parameters, preprocessing, splits, references and weights did not.

The first formal attempt then exposed MIRepNet numerical differences on
BNCI2014001 subject 1, seeds 666/667/668: labram and the retained environment
received byte-identical raw inputs, but filter/EA rounding changed native
teacher predictions. All nine parity checks and three spot-checks, 31 completed
formal runs, three failed formal records and queue logs remain preserved under
`phase_a/attempt2_labram_mirepnet_inputs/`; none is relabeled or reused as a run
under the corrected identity.

MIRepNet inputs are now prepared on CPU in its original NumPy 1.24.4, SciPy
1.11.4 and MNE 1.6.1 environment, with one thread and inherited nice >=10.
The helper constructs no model and fits EA using calibration trials only.
Labram trains the models from a manifest-validated, content-addressed input cache
under `/data1/llx/BigSmallcollab/cache/wcc-final/model_inputs/`.
Requests include source-array hashes, adapter settings and preprocessing code
hashes; manifests include tensor/file hashes and actual resource/package values.
Training rejects an EA hash that differs from the original CE record. Real
calibration and test tensors for subjects 0 and 1 were byte-identical to the
retained environment. A regression test rejects corrupted cache files even
when NumPy would accept their ZIP content. The three requested test files pass
128 tests. Identity
`99c4417be9131ec5bf18241e8fbdce241281feb984147a6b3130d869b2ec95b3`
reruns all parity, spot-check and formal jobs. Parameters, protocols, splits,
references, official weights and historical frozen identities remain unchanged.
