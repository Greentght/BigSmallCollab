# WCC-Basis Pilot (`wcc_basis_pilot_v1`): Universal Zero-Overhead Folded Window Distillation

## 1. Observed Failure (Step 2 Interpretability + Completed 45/45 Benchmark)

Across the completed 45-cell benchmark (`results/all45_nocam_vs_kd_100_v1/report.md`), `WCC no_cam Folded` achieves strong gains on IFNet (`72.12` vs CE `70.09`, Aux-FC `70.23`), but fails to generalize universally to EEGNet and ADFCNN:

- **EEGNet** (`60.91` vs Aux-FC `60.95`; loses across all 3 teachers on `BNCI2014001`: `68.43/67.84/68.17` vs `69.67/70.04/69.71`): pre-classifier `pooling3` outputs signed `F.elu` waveforms (`T_s=31`). Constant temporal averaging (`TemporalCAM`) cancels 70.4% of norm (`cancellation = 0.296`), drops linear probe accuracy by `-13.13 pp`, flips `grad_cosine` negative (`-0.235`), and collapses `s_cam` scale (`rms_ratio = 0.132`).
- **ADFCNN** (`67.31` < Direct `67.62` & Aux-FC `67.76`; drops below Student CE `82.31` on `BNCI2014004` across all 3 teachers: `81.45/81.74/81.83`): `ADFCNN_Backbone` concatenates two heterogeneous 0–4 s branches along the time axis (`T_s = 69 = 31 [signed ELU] || 38 [Square-AvgPool-Log]`). A single `Conv1d(8,K,1)` + `adaptive_avg_pool1d(..., 4)` mixes incompatible modalities and misaligns teacher windows `0–1` solely onto Branch-1 and `2–3` onto Branch-2.
- Conversely, unconstrained full-rank **Aux-FC Folded** rescues EEGNet/ADFCNN but collapses collinearly on IFNet (`weight_cosine = 0.71–0.85`) with severe logit-scale explosion (`rms_ratio = 2.61–3.34x` due to lacking IFNet's `max_norm=0.5` cap), yielding near-zero IFNet gain (`+0.14 pp`).

## 2. Falsifiable Mechanism Hypothesis & Exact Operation (`collab/wcc_basis.py`)

Any linear functional of the pre-classifier feature map $F_s \in \mathbb{R}^{B \times D \times T_s}$ folds algebraically into native `fc` / `fc1` / `Conv2d` with zero added inference parameters, FLOPs, or hooks. `WCCBasisReceiver` bridges rank-1 `WCC` and full-rank `Aux-FC` via:

1. **DC-Anchored Low-Rank Signed Temporal Basis**:
   $$S[b, k, m] = \sum_{d} W_{\text{DC}}[k, d] (H_0[m] \cdot F_s[b, d]) + \sum_{r=1}^{R} \sum_{d} U[k, d, r] (V[m, r] \cdot F_s[b, d]) + b[k]$$
   with architecture-agnostic rank $R = \min(4, \max(1, \lfloor T_s / 4 \rfloor))$ (IFNet `2`, EEGNet/ADFCNN `4`), zero-initialized $U$, deterministic zero-mean orthonormal DCT-II initialized $V$, and per-window AC Frobenius shrinkage (`ac_reg_weight = 0.1`, `ac_weight_decay = 0.01`).
2. **Native-Matched Norm Control**: enforces `||W_eff[k]||_2 <= native.max_norm` whenever the native classifier defines `max_norm` (IFNet `0.5`), preventing Aux-FC-style scale explosion.
3. **Detached Warmup Pre-Alignment**: during the 10-epoch KD warmup (`effective_kd_weight = 0`), trains only the auxiliary receiver on detached `F_s` (strictly disabled when `kd_weight = 0` to guarantee exact zero-KD CE parity), preventing initial misaligned basis gradients from harming the backbone.

## 3. Pilot Matrix, Arms, Controls, and Retain/Remove Criteria

- **Decisive 5 cells** (9 subjects × 3 seeds = 27 runs/cell; frozen CE/Direct/Aux-FC/WCC baselines reused read-only):
  1. `cbramod_eegnet / BNCI2014001` (EEGNet failure recovery)
  2. `cbramod_adfcnn / BNCI2014004` (ADFCNN negative-transfer recovery)
  3. `cbramod_adfcnn / BNCI2014001` (ADFCNN secondary recovery)
  4. `cbramod_ifnet / BNCI2014001` (IFNet strong-gain regression guard)
  5. `cbramod_ifnet / BNCI2014001-4` (IFNet weak-teacher-surpass regression guard)
- **Fixed Pre-Registered Arms** (no test-based tuning):
  - `wcc_basis_folded`: pure 4-window entropy-gated KL (`T=4.0`, `kd_weight=0.5`, `alpha=0.5`).
  - `wcc_basis_ms_folded`: convex multi-scale `0.7` 4-window KL + `0.3` trial-logit KL (`T=4.0`, `kd_weight=0.5`, `alpha=0.5`).
- **Mandatory Gates**:
  - Zero-KD CE parity (`0` differing predictions vs frozen CE on IFNet, EEGNet, ADFCNN).
  - Exact literal folding (`max_abs_logit_diff < 1e-4`, `differing_predictions = 0`, `extra_parameters = 0`, `extra_inference_flops = 0`, `hooks = 0`).
- **Retain Criterion**: recovers EEGNet/001 and eliminates ADFCNN/004 negative transfer (with `s_aux` recovery and positive/improved `grad_cosine`, healthy `rms_ratio`) while preserving IFNet/001 and IFNet/001-4 gains without collapsing into Aux-FC.
