# Unified Black-Box Neurophysiological Time-Frequency KD Probe (`neuro_tf_probe_v1`)

## Design Principle (100% Architecture-Agnostic)

Zero student hooks, zero teacher hooks, zero model-specific branches, and zero extra inference parameters or FLOPs. All alignment happens strictly in the universal physical EEG signal domain (`[B, C, T]`) and output logit space (`[B, K]`):

1. **Prichard-Theiler Multivariate Phase-Randomized Surrogates (Parseval-exact)**:
   - Shared Fourier phase shifts across channels preserve exact per-channel PSD, exact variance/RMS, and exact cross-channel spatial covariance.
   - Because all 4-second EEG trials share frequency resolution `df = 0.25 Hz` regardless of sampling rate (`200 Hz` CBraMod vs `250 Hz` students), Teacher and Student receive bin-for-bin aligned physical surrogates.
2. **Three Orthogonal Neurophysiological Axes**:
   - **Broadband (`X`)**: native full-trial entropy-gated KL (`1/3`).
   - **Spectral (`X_ind` 8–30 Hz μ/β + `X_evk` 0.5–8 Hz ERP)**: out-of-band multivariate phase randomization (`1/3`).
   - **Temporal (`X^(0..3)`)**: 4 chronological 1-second smooth Hann-windowed views against stationary multivariate surrogate background (`1/3`).
3. **BatchNorm & RNG Isolation**:
   - Auxiliary view forwards preserve all BatchNorm running statistics and isolate auxiliary RNG, ensuring exact zero-KD CE parity (`0` differing predictions vs frozen CE across IFNet, EEGNet, and ADFCNN).

## Fast Probe Matrix (`seed 666`, 27 jobs + 3 parity jobs)

- `cbramod_ifnet / BNCI2014001` (9 subjects)
- `cbramod_eegnet / BNCI2014001` (9 subjects)
- `cbramod_adfcnn / BNCI2014004` (9 subjects)
