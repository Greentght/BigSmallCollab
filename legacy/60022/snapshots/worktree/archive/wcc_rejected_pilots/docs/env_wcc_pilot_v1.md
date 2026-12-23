# Route B: Nyquist-Preserving Dual-Moment Envelope WCC (`env_wcc_pilot_v1`)

## 1. Physical Root Cause & Design

Step 2 mechanistic probes plus pre-pooling checkpoint probes established two exact physical causes of `WCC no_cam` failure on EEGNet and ADFCNN:

1. **Nyquist Null + Signed-Waveform Cancellation (`EEGNet` & `ADFCNN` Branch 1)**:
   - `EEGNet`'s `pooling3 = AvgPool2d((1, 8))` operates at `62.5 Hz` (128 ms boxcar, first spectral null at **`7.81 Hz`**), attenuating 8–30 Hz $\mu/\beta$ oscillations before `fc1`; `ADFCNN`'s `spatial_1[7] = AvgPool2d((1, 32))` at `250 Hz` has the identical `7.81 Hz` null.
   - Moving readout extraction before `pooling3` (`batchnorm3` at `62.5 Hz`) and computing `[Mean, LogPower]` raised linear probe accuracy on **frozen** EEGNet CE checkpoints by **`+9.90 pp`** (`55.78% -> 65.68%`), while preserving IFNet (`74.26%` vs `74.26%`, whereas naive `LogPower`-only drops IFNet `-5.61 pp`).
2. **ADFCNN Multi-Branch Time Concatenation**:
   - `ADFCNN_Backbone` applies channel-only `[8, 8]` self-attention across `[31 ELU || 38 LogPower]`, so `spatial_1[5]` (250 Hz pre-pool Branch 1) and `cls_in[:, :, T1:]` (post-attention Branch 2) remain chronologically aligned over 0–4 s when pooled separately into 4 windows and concatenated along the channel axis.

## 2. Architecture & Trade-Off Transparency

- **Unified 4-Window Operator**: `dual_moment_window_pool` (`[Mean, LogPower]` over 4 chronological 1s windows) -> `BatchNorm1d(D_env)` -> shared `Conv1d(D_env, K, 1)` supervised by pure 4-window detached teacher probe KL (`WindowClassCAMKDLoss`, identical `T=4.0`, `kd_weight=0.5`, warmup/ramp `10/10`).
- **Explicit Deployment Trade-Off**: Because `LogPower` is nonlinear, `s_env` cannot be algebraically folded into a linear layer. Every run transparently reports:
  1. `Main-only` (`0` extra params, `0` extra FLOPs, strictly unmodified native student),
  2. `s_env` (standalone 4-window envelope head),
  3. `Dual` (`0.5 Main + 0.5 s_env`, tiny `+98` to `+258` param bypass),
  4. `Cal-Dual` (`0.5 Main + 0.5 beta * s_env`, calibration-split RMS matched `beta`, zero test leakage).
