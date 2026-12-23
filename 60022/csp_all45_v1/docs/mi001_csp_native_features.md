# MI-001 native CE feature recovery for CSP probes

This recovery uses BNCI2014001 0train, left versus right hand, with the frozen 43/101 same-session split for each of nine subjects and seeds 666, 667, 668. The original wide-band 250 Hz source and frozen UID hashes determine every row. The 29/14 inner-validation features are incompatible.

## Features

Each feature is the flattened input to the native final classification layer, captured in evaluation mode after 100 epochs of independent native CE training. No distillation or auxiliary head is trained.

| Model | Captured module | Meaning |
| --- | --- | --- |
| MIRepNet | clshead | Mean-pooled encoder representation |
| CBraMod | classifier | Input to the configured final classifier |
| NeuroGPT | final_layer | 32-dimensional hidden representation after the native MLP |
| IFNet | fc | Flattened full-segment stem output |
| EEGNet | fc1 | Flattened full-segment output |
| ADFCNN | classifier[0] | Input to the native classification convolution, flattened |

These features do not retain the original electrode axis. NeuroGPT's returned encoder feature is distinct from the final-layer input used here.

## Provenance and verification

The frozen native CE reference provides model-specific initialization, random stream and optimizer settings. Recovery validates source and split identities, initial state or native RNG replay, and compares the final outer predictions with the reference per trial. The reference stores class predictions, so this check establishes exact class agreement and does not establish logit equality. Both recovered train and test logits are retained for further comparison.

Feature files are under `/data1/llx/BigSmallcollab/results/bidir/mi001_csp_probe_43_101_v1/features/s{subject}_seed{seed}/{model}.npz`. Each accompanying JSON records the reference, preprocessing, initialization, dimensions, checks and hashes. Ordered raw EEG and labels are in the external cache at `/data1/llx/BigSmallcollab/cache/mi001_csp_probe_43_101_v1/raw/s{subject}_seed{seed}.npz`. Features and raw files carry matching UID and label arrays.

Run the queue inside a named tmux session with nice 10 and the independent cbramod environment. The queue shares the GPU dispatch lock and limits concurrent workers. The first six-model fold gates further dispatch. Completed files are validated and skipped on restart. Worker and controller logs are under the result root's `logs/` directory.

```bash
nice -n 10 /home/lixinli/anaconda3/envs/cbramod/bin/python -B -u -m experiments.bidir.mi001_csp_features_queue --workers 6
```


The final resource policy uses up to six workers, a 12 GiB free-memory guard, and the shared dispatch lock. GPU query timeouts wait for a fresh snapshot.

After queue completion, run `python -B -m experiments.bidir.mi001_csp_features_audit --output <external-result-root>/feature_coverage.json` inside a named tmux session with nice 10. This verifies all 162 feature files and 27 raw folds.
