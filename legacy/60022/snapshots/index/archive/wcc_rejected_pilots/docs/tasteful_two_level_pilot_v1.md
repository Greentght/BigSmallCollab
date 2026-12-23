# CBraMod + TASTEFUL Two-Level Alignment Pilot (`tasteful_two_level_pilot_v1`)

## Research Rationale

### Observed Failure
In `results/all45_nocam_vs_kd_100_v1` and `results/ct_attn_ab_100_v1` on 22-channel `BNCI2014001` (30/70 few-shot), `CBraMod` reaches `75.14%` Teacher CE while `WCC no_cam Folded` fails on `EEGNet` (`68.43%` vs `Student CE 68.46%`, standalone `s_cam 56.62%`) and underperforms `Direct fc KD` on `ADFCNN` (`73.63%` vs `75.28%`). Two structural causes stand out:
1. `DetachedSpatialCAMProbe` flattens CBraMod's final layer `[B, 22, 4, 200]` into `[B, 4400, 4]`, discarding explicit physical-electrode spatial saliency `p_ch` over the 22 channels and reading only the final layer.
2. Small students (`EEGNet`, `IFNet`, `ADFCNN`) collapse physical electrodes in their very first spatial convolution; terminal time-averaged linear readouts cannot guide spatial electrode selectivity and can cancel signed temporal features in `EEGNet`.

### Falsifiable Mechanism Hypothesis
Using a detached **TASTEFUL** (`TaKF`, Jeon et al., CIKM 2025) side extractor across all 12 layers of `CBraMod` (which preserves `[B, C, 4, 200]` throughout all Criss-Cross layers) extracts:
1. **Level 1 (Focused Task Representation)**: low-dimensional task-relevant representation `z_tf` (`[B, d_q=40]`) aggregated across all 12 layers.
2. **Level 2 (Explicit Spatial + Temporal Saliency Distributions)**: physical-electrode saliency `p_ch` (`[B, 22]`) and 4-window temporal saliency `p_t` (`[B, 4]`) marginalized from TASTEFUL's layer-wise Cross-Attention weights.

One-way transfer of `(z_tf, p_ch, p_t)` into the student's first spatial convolution (via per-electrode weighted activation energy, 0 extra params) and a training-only terminal temporal/projector head (discarded at eval, 0 extra inference params/FLOPs) is hypothesized to improve student test accuracy over `Student CE` and fake-teacher controls while aligning student electrode/window sensitivity with the teacher.

### Exact Operation, Direction, Locations & Losses
- **Strict one-way two-stage pipeline** (no bidirectional collaboration, no conditioned query):
  - **Stage 1 (`27` splits: `BNCI2014001`, `s0..s8 × seeds 666,667,668`)**:
    - `T1` (primary teacher): exact replayed fine-tuned `CBraMod` Teacher CE (100 ep, verified 0.00pp parity vs retained `Teacher CE`), frozen completely (`eval()`, `requires_grad=False`), hooked via `layer.norm2.register_forward_pre_hook` to capture detached 12-layer `x_resi` (`[N, 22, 4, 200]`). Train lightweight `CBraModTASTEFULHead` (`K=5, d_q=40, heads=8`, periodic channel `pos_embed` every 4 layers, QK-Norm + proper `head_dim**-0.5` scaling, LayerScale `0.1`) for 50 ep on calibration only. Export compact per-trial calibration targets `(z_tf, p_ch, p_t, p_ct, tf_logits, entropy_gate)` and test diagnostics.
    - `T2_diag` (diagnostic comparison only): official pretrained frozen `CBraMod` (0 backbone FT) + identical `CBraModTASTEFULHead` trained 50 ep on calibration only.
  - **Stage 2 (`3 students × 5 arms × 27 splits = 405` jobs + `3` zero-weight parity gates on `s0/666`)**:
    - Students: `EEGNet`, `IFNet`, `ADFCNN` on `BNCI2014001`, keeping exact native CE recipes, initialization, and `ce_rng_replay` streams.
    - **Level 2B (Spatial saliency `L_space`)**: differentiable sample-level per-electrode weighted activation energy at the student's first spatial conv (`EEGNet.conv2`, `ADFCNN.backbone.spatial_1[0]` + `spatial_2[0]` with functional norm constraint, `IFNet.stem.sconv.conv`), converted via `log_softmax(log(e + 1e-8) / tau_s)` and matched to `p_ch` with entropy-gated KL (`lambda_space=0.5`).
    - **Level 2A (Temporal saliency `L_time`)**: auxiliary `Conv1d(D_s, 1, 1)` on pre-classifier temporal features (`IFNet.stem`, `EEGNet.pooling3`, `ADFCNN.backbone` with exact chronological dual-branch split `31/38` before pooling to 4 windows), matched to `p_t` with entropy-gated KL (`lambda_time=0.5`).
    - **Level 1 (Focused feature `L_feat`)**: pool `F_s` with student temporal attention weights `softmax(u_t / tau_t)`, project via `Linear(D_s, 64) -> GELU -> Linear(64, 40)`, and match `z_tf` with entropy-gated cosine distance (`lambda_feat=0.5`).
    - Schedule: warmup 10 epochs + linear ramp 10 epochs; literal native `ce_loss` returned at zero effective weight; separate auxiliary AdamW optimizer so native student optimizer state and gradient clipping remain isolated at zero weight.

### Controls & Diagnostics
- **Arms**:
  1. `l1_l2_real` (`lambda_feat=0.5, lambda_space=0.5, lambda_time=0.5`, real `T1` targets)
  2. `l2_attn_real` (`lambda_feat=0.0, lambda_space=0.5, lambda_time=0.5`, real `T1` targets)
  3. `l1_feat_real` (`lambda_feat=0.5, lambda_space=0.0, lambda_time=0.0`, real `T1` targets)
  4. `l2_attn_uniform` (`lambda_feat=0.0, lambda_space=0.5, lambda_time=0.5`, uniform `p_ch=1/22, p_t=1/4`, unit gate)
  5. `l1_l2_shuffled` (`lambda_feat=0.5, lambda_space=0.5, lambda_time=0.5`, batch `roll(1, 0)` shuffled `(z_tf, p_ch, p_t, gate)`)
- **Zero-weight parity gates**: `s0/seed666` for all 3 students must reproduce retained `Student CE` with `0` differing predictions (`delta=0.00pp`).
- **Diagnostics**: Stage 1 `T1` vs `T2_diag` Acc/BAcc, sensorimotor ROI mass (`C3,C1,Cz,C2,C4,CP3,CP1,CPz,CP2,CP4` & core `C3,Cz,C4`), channel/time entropy; Stage 2 calibration & post-hoc test `KL(p_ch || p_hat_ch)`, 22-channel Spearman correlation, ROI mass shift, `KL(p_t || p_hat_t)`, real vs shuffled cosine similarity, main vs aux gradient norms & cosine.

### Retention / Removal Criteria
- Accuracy and Balanced Accuracy (%) reported separately (equal subject mean within seed, then equal seed mean over `666/667/668`). Paired subject deltas average seeds within subject before unadjusted 95% two-sided t-CI.
- **Retain** a real arm in a cell if its paired 95% lower CI is `> 0` against `Student CE` AND against the matched fake-teacher control (`l2_attn_uniform` for L2; `l1_l2_shuffled` for L1+L2/L1).
- **Remove** if wholly negative (`upper CI < 0`) against `Student CE` or fake-teacher controls.
- Otherwise **inconclusive**. Single-dataset 3-cell pilot; do not generalize without broader multi-dataset validation.

### Storage & Resource Policy
- External artifacts / teacher targets / logs: `/data1/llx/BigSmallcollab/results/bidir/tasteful_two_level_pilot_v1/`.
- User reports (unstaged): `results/tasteful_two_level_pilot_v1/{report.md, summary.csv, summary.json}`.
- Strictly zero modification to existing native/shared files (active `queue_all45_nocam_vs_kd` remains untouched).
- Single CPU thread, `nice -n 10` workers, `--workers 2`, poll `>= 10s`, shared `RESOURCE_LOCK` and durable reservations (`own_host_cap=8`, `max_per_gpu=2`, `min_free_mb=8192`, excluding any GPU with other-user PIDs).
