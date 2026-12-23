# Teacher-only CSP with selective class transfer

T uses the G class gate, temperature, ramp, native initialization and training budget. Only the large model adds a linear CSP regression head with weight 0.1. The student has no CSP head. No CSP prediction is transferred. Both models update from class KL with detached epoch-start snapshots.

Run the CPU contract test and the shared-resource dispatcher from this source root using the cbramod environment. Launch all validation and training within a named tmux session. T_DEPENDENCIES.json records source/configuration and frozen reference hashes. Completed outputs are verified by per-fold hashes and native initialization/UID parity against G. First pilot attempt failed at result collection and produced no completed results. The fix is covered by the CPU contract test.
