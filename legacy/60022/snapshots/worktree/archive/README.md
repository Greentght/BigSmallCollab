# Archived research branches

The five folders below preserve deprecated or rejected research work at its
original project-relative path. For example,
`archive/early_retired/collab/sample_utility.py` is the former
`collab/sample_utility.py`.

| Category | Contents |
| --- | --- |
| `early_retired/` | CodeBrain, TSCSCD-EEG, sample-utility/lookahead and augmentation work, retired adapters and ensembles, one-off distillation pilots, and legacy `test/qc/`. |
| `bidir_dml_hfd_cam/` | Retired bidirectional DML/DS, attention transfer, HFD, multiblock attention, and CAM-CE experiments. |
| `loso_tta_sfkd/` | Retired test-time adaptation, SFKD, identity-collaboration, and related LOSO audits. |
| `wcc_rejected_pilots/` | Rejected WCC variants and teacher-block, projection, and physiology pilots. |
| `blackbox_aug_pilots/` | Rejected NeuroTF and foundation-model augmentation pilots. |

The active tree retains the core framework and supported models, the WCC
mainline and its matched controls and diagnostics, P300/SSVEP and Universal
Brain work, and the reusable offline distillation and fusion comparison
framework. Shared helpers used by retained code were extracted into active
modules before their former providers were moved here. See
[`active_inventory.md`](active_inventory.md) for the exact remaining files in
`collab/`, `diagnostics/`, `models/`, and `experiments/`.

Historical report folders use the same five-category layout under
`results/archive/`. The existing `results/archive/codebrain/` remains in place;
active reports and retained distillation/fusion comparisons remain in their
original `results/` locations.
