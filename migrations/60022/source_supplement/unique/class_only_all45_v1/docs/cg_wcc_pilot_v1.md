# V2 Coherence-Gated WCC (`cg_wcc_pilot_v1`): Physics-Driven Universal Zero-Overhead Folded Distillation

## 1. Scientific Progression (Step 2 Audit -> V1 Falsification -> V2 Solution)

1. **Step 2 & 45-Cell Mechanistic Law**:
   - Rank-1 DC 4-window `WCC` wins massively when pre-classifier features are temporally coherent (`IFNet`: `+2.03 pp` vs CE, `+1.89 pp` vs Aux-FC) due to 4× temporal weight sharing, low `weight_cosine (~0.3)`, and matched logit scale (`rms_ratio ≈ 1`).
   - `WCC` fails when temporal averaging causes destructive interference (`EEGNet/001`: signed ELU cancellation, `rho_DC = 0.257`, `grad_cosine = -0.235`) or crosses heterogeneous time-concatenated branches (`ADFCNN/004`: `31 [ELU] || 38 [LogPower]`, `rho_DC = 0.277`, negative transfer below CE).
   - Unconstrained `Aux-FC` rescues `EEGNet/001` (`69.67%`) & `ADFCNN/004` (`83.66%`) via full-time linear decoding + Trial-KL, but collapses on `IFNet` (`70.23%`) due to collinearity and missing `max_norm = 0.5` (`rms_ratio = 2.6–3.3x`).
2. **V1 (`WCC-Basis`) Clean Falsification**:
   - Giving each of the 4 windows an unshared low-rank AC projection `V[M, R, T_s]` cured `grad_cosine` (`-0.235 -> +0.095`) and `ADFCNN/004` negative transfer (`81.45 -> 82.84`), **but** broke 4-window weight sharing on `IFNet/001` (`AC_frac = 0.748`, `-5.13 pp` regression) and still overfit 4-window probe noise on `EEGNet/001` (`67.58%`).
3. **V2 (`CG-WCC`) Exact Unsupervised Physical Gate**:
   - Measured strictly on calibration features at the end of CE warmup (epoch 10, zero labels, zero test leakage, zero architecture `if/else`):
     $$\rho_{\text{DC}} = \mathbb{E}\left[\frac{\|\frac{1}{T_s}\sum_t F_s[:, :, t]\|_2}{\frac{1}{T_s}\sum_t \|F_s[:, :, t]\|_2 + \varepsilon}\right] \in [0, 1], \qquad \gamma = \sigma\left(\frac{\rho_{\text{DC}} - 0.5}{0.1}\right)$$
   - Epoch-10 calibration audit confirmed monotonic alignment across all 3 students & multiple datasets: `IFNet/001 (0.980 -> 0.99)`, `IFNet/001-4 (0.721 -> 0.90)`, `ADFCNN/2015001 (0.518 -> 0.55)`, `ADFCNN/001 (0.414 -> 0.30)`, `EEGNet/2015001 (0.403 -> 0.28)`, `ADFCNN/004 (0.277 -> 0.10)`, `EEGNet/001 (0.257 -> 0.08)`.
   - Keeps both linear receivers pure (`wcc_readout`: exact rank-1 DC 4-window `Conv1d(D, K, 1)`; `aux_fc`: exact full-time `Linear(D*T_s, K)` with native-matched `max_norm`), gates both KD loss and linear combination by `gamma`, and folds algebraically into native `fc` / `fc1` / `Conv2d` with `0` extra params, `0` extra FLOPs, `0` hooks, `<1e-4` error.
