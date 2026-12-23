# Physiological Projection & Causal Verification Audit (`physio_projection_audit_v1`)

## 1. Research Rationale & Scientific Question

Across the 5-dataset MI-BCI benchmark (`results/all45_nocam_vs_kd_100_v1/report.md`), pretrained EEG foundation models do **not** uniformly outperform lightweight convolutional baselines (`IFNet`, `ADFCNN`, `EEGNet`):
- On `BNCI2014001-4` (4-class), `BNCI2015001`, and `AlexMI`, 2-band `IFNet` surpasses general pretrained EEG transformers (`CBraMod`, `NeuroGPT`) by +4 to +13 pp.
- Only paradigm-aligned `MIRepNet` consistently outperforms `IFNet` in the 30%-calibration regime.
- Moreover, all-block probing (`results/teacher_all_blocks_probe_v1/report.md`) showed that shallow blocks (`MIRepNet B1`, `CBraMod B3`, `NeuroGPT B1`) already match or exceed deeper layers, while deeper layers experience effective-rank collapse and norm inflation.

This audit directly answers:
1. **Where does a large pretrained EEG model's feature advantage actually live in explicit neurophysiological space?** (2nd-order sensorimotor μ/β covariance, temporal ERD dynamics, cross-region wPLI connectivity, or non-neural/aperiodic/low-frequency nuisances?)
2. **How do large pretrained transformers (shallow Best-Block vs. deep Last-Block vs. Frozen-Pretrained vs. Random-Init) compare against lightweight CNNs (`IFNet`, `ADFCNN`, `EEGNet`) when projected onto explicit physiological axes without black-box MLP cheating?**

## 2. Anti-Cheating Methodology (Zero MLP, Zero Test Leakage, 0-Mismatch Parity)

Because foundation-model flattened features have $D \gg N$ ($D \approx 15{,}616\text{–}17{,}600$ vs. $N_{\text{cal}} \approx 86\text{–}172$), fitting an MLP or unconstrained forward probe risks measuring probe memorization rather than true physiological encoding. We enforce **four independent, mutually reinforcing layers**:

1. **Layer 1 — Zero-Parameter Analytical Projections (70% Test Split)**
   - **Haufe Forward Activation Patterns (Haufe et al., 2014)**: standardized forward covariance $A^{\text{std}}_{c,f} = \mathrm{Cov}(P_{c,f}, \tilde{s})$ and Pearson/Spearman correlation between explicit physical bandpower (raw & 1/f-detrended periodic) and frozen model decision scores $s$.
   - **Label-Conditioned Within-Class Residual Haufe ($r^{\text{within}}_{c,f}$)**: subtracts per-true-class test means from both $P$ and $s$ before correlating, rigorously eliminating ground-truth label-$y$ confounding. Complemented by **Error-Trial Sign-Flip Rate** on misclassified trials, **Matched 6-vs-6 Sensorimotor ROI Specificity** (`MOTOR_HAND_6` vs. `NONMOTOR_MATCHED_6`), and **Spectral Purity Ratio** ($\mu+\beta$ vs. $\delta+\gamma$).
   - **Zero-Parameter Geometry Alignment**: Unbiased Linear CKA (Song et al. 2012 / Kornblith et al. 2019) between model representations and 6 explicit physiological spaces.

2. **Layer 2 — Reverse Projection ("Low-Dim Explicit Physiology → Frozen Model Logits", Orthogonal Residual Onion-Peeling)**
   - Flips the $D \gg N$ trap: all explicit physiological bases (Riemannian Fréchet mean $M$, FBCSP filters, PCA) are fitted strictly on the 30% calibration split; to avoid memorized-training-set logit scale distortion, the low-dimensional linear Ridge mapping from explicit physiology $\Phi_{\text{phys}}$ to unseen test model logits $z_{\text{model}}$ is evaluated via **strictly out-of-fold 5-fold nested-CV Ridge** on the unseen 70% test split across progressive stages:
     - Stage A: `Phi_2ndOrder` (4-band Affine-Invariant Riemannian tangent space PCA-16 + 4-band FBCSP)
     - Stage B: `+ Phi_TimeDyn` (4-window motor μ/β ERD trajectory & slope, PCA-8)
     - Stage C: `+ Phi_Conn` (motor-strip μ/β wPLI connectivity, PCA-8)
     - Stage D: `+ Phi_Nuisance` (1/f offset/exponent, δ/γ power, 0.5–4 Hz slow-wave means, PCA-8)
   - **Decisive Residual Criterion**: evaluates the test accuracy of the orthogonal residual $z_{\text{res}} = z_{\text{model}} - \hat{z}(\Phi)$ alone against true test labels $y_{\text{test}}$. Chance-level residual accuracy proves the model relies strictly on the modeled physiological basis; above-chance residual accuracy isolates genuine beyond-basis discriminative signal.

3. **Layer 3 — Controlled Forward Linear Probing (`Model Features → Explicit Physiology`, Exact 5-Fold OOF Ridge, Zero MLP)**
   - Exact SVD/LOO-CV 5-fold out-of-fold Ridge (with $1/\sqrt{D}$ feature scaling so regularization is dimension-invariant across $D \in [1, 17{,}600]$) evaluated strictly on **unseen 70% test activations** (eliminating memorized-training-set activation collapse shift) across physiological targets (`MuBeta_Motor_Periodic`, `Riem_2ndOrder_PCs`, `TimeDyn_EarlyLate_Slope`, `Conn_Motor_wPLI`), a **negative/selectivity target** (`Nuisance_Aperiodic_Delta`), and a **null leakage check** (`Null_Permuted`).
   - Benchmarked against **4 mandatory controls**: `Raw_EEG_Downsampled`, `Positive_Control`, `Random_Init`, and `Frozen_Pretrained` (teachers), plus shallow `Best-Block` vs. deep `Last-Block`.

4. **Layer 4 — Zero-Probe Causal Interventions & Disagreement Trial Anatomy**
   - Deterministic test-time physical perturbations (3 fixed-seed draws averaged for stochastic operators):
     - `shared_phase_full` / `shared_phase_mubeta` (identical random FFT phase across all channels: **mathematically preserves exact cross-channel spatial covariance & cross-spectral density**, destroys time waveform & cross-frequency phase coupling)
     - `indep_phase_full` / `indep_phase_mubeta` (independent random FFT phase per channel: **preserves per-channel PSD**, destroys cross-channel covariance)
     - `subwindow_shuffle_0.5s` / `1.0s` (destroys cross-second temporal ordering while preserving local spatio-spectral statistics)
     - `bandstop_6` (`delta, theta, mu, low_beta, high_beta, gamma`)
     - `roi_occlude_motor6` vs. `roi_occlude_nonmotor6` (exact 6-vs-6 channel-count-matched **EA-safe derangement trial-shuffle occlusion**, preserving exact channel marginal variance and 1/f PSD so Euclidean Alignment $R^{-1/2}$ stays well-conditioned while destroying trial-specific neural signals on occluded channels)
   - Paired disagreement anatomy (`MIRepNet vs. IFNet`, `MIRepNet vs. EEGNet`, `IFNet vs. CBraMod`, `IFNet vs. NeuroGPT`) stratified by physiological SNR quartiles, temporal latency atypicality, subject difficulty tier, and disagreement-subset Stage-A projected vs. residual accuracy.

## 3. Experimental Scope, Controls & Storage

- **Datasets**: `BNCI2014001` (2-class) and `BNCI2014001-4` (4-class), broadband 4s @ 250 Hz, 30% cal / 70% test (`fewshot_fixed` exact split).
- **Models**: `mirepnet`, `cbramod`, `neurogpt`, `ifnet`, `adfcnn`, `eegnet` (6 models × 9 subjects × 3 seeds `666/667/668` × 2 datasets = **324 verified 0-mismatch CE runs**).
- **External intermediate artifacts**: `/data1/llx/BigSmallcollab/results/diagnostics/physio_projection_audit_v1/`
- **Reports & figures**: `results/physio_projection_audit_v1/`
- **Resource compliance**: single CPU thread across all backends, `nice -n 10`, max 4 workers, >=10s queue poll, idle GPUs only.
