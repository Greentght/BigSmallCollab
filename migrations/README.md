# Selected migration source archive

This tree preserves selected research source, tests, configuration and protocol documentation from the migration directories on hosts 60022 and 7002. It is a supplemental source archive, not a runnable standalone package. The historical snapshots may depend on baseline modules, datasets and pretrained weights kept outside this tree. No training, evaluation, data preparation or result generation was run while assembling this archive.

Every version directory has `SOURCE_MANIFEST.json` with the original migration path, Git HEAD and dirty-state summary when available, exact selected paths, modes, byte sizes and SHA-256 hashes. Files were added from an empty temporary Git index. Source directories, their `.git` data, the main repository index and worktrees were not modified.

## Snapshot guide

| Host and version | Contents and limits |
| --- | --- |
| `60022/class_only_all45_v1` | WCC non-CAM/class-only control code, plans and tests. |
| `60022/csp_all45_v1` | CSP all-45 implementation, MI-001 CSP methods, audit and protocol sources. |
| `60022/mi001_csp_single_35a0388` | MI-001-only CSP single-head and paired CSP pilot sources. |
| `60022/teacher_csp_class_t_v1` | Teacher-only CSP class-temperature control, tests and its untracked CSP audits. |
| `60022/wcc_explicit_lr_v1` | WCC-P source snapshot and WCC-P/control configurations from the explicit-LR migration. |
| `60022/wcc_p_loso_v1` | Full five-task by 47-fold by three-seed WCC-P LOSO data-preparation snapshot. |
| `60022/wcc_p_global_inner_v1` | WCC-P global-inner tuning source and report checks. |
| `60022/wcc_p_beta30_outer_v1` | WCC-P beta-30 outer-split sensitivity source. |
| `60022/wcc_loso_p001_v1` | MI-001-only WCC LOSO pilot source files; separate from the full five-task preparation snapshot. |
| `60022/wcc_csp_windows_v1` | Initial copied WCC-CSP window sweep source subset, without copied project scaffolding. |
| `60022/wcc_csp_windows_v1_repro` | Versioned WCC-CSP window sweep and reproducibility audit sources. |
| `60022/wcc_csp_im_v1_repro` | Versioned WCC-CSP I-M source and window-sweep dependencies. |
| `60022/wcc_csp_im_merge_v1` | WCC-CSP I-M merge audit plus untracked 7002 shard helpers. |
| `60022/wcc_csp_strength_v1` | WCC-CSP strength sweep and resume sources. |
| `60022/wcc_csp_strength_audit_v1` | WCC-CSP strength audit sources. |
| `60022/wcc_bandpower_audit_v1` | Named bandpower audit snapshot whose selected implementation includes the channel-logvar audit helper. |
| `60022/wcc_channel_logvar_v1` | WCC channel-logvar sweep and OOF implementation. |
| `60022/wcc_temporal_sensitivity_v1` | WCC temporal-sensitivity source and input audit. |
| `60022/wcc_ce_temporal_sensitivity_v1` | CE temporal-sensitivity source and readout tests, including untracked implementation files. |
| `60022/frozen_fm_audit_v1_object_uid_initial_20261204` | Frozen-foundation-model feature audit implementation only; generated features and evaluation artifacts are omitted. |
| `60022/retired_loso_configs` | Retired LOSO configuration references, kept as historical configuration only. |
| `7002/wcc_explicit_lr_v1` | WCC-P source snapshot, documentation, check and queue sources from 7002. |
| `7002/wcc_p_loso_v1` | WCC-P LOSO controls, data preparation and supporting scripts from 7002. |
| `7002/wcc_csp_im_7002_formal_v1` | 7002 WCC-CSP I-M formal export and queue source. |
| `7002/wcc_csp_im_7002_xcheck_v1` | 7002 WCC-CSP I-M cross-check helper sources and source-commit marker; data archives omitted. |
| `7002/retired_loso_configs` | Retired LOSO configuration references, kept as historical configuration only. |

`60022/wcc_p_loso_v1` is the full five-task, 47-fold, three-seed data-preparation snapshot. `60022/wcc_loso_p001_v1` is a separate MI-001-only pilot. `60022/wcc_p_global_inner_v1` is a tuning snapshot, and the beta-30 folder is an outer-split sensitivity snapshot. These labels do not establish a formal training entry point or reported result.

The WCC-P source ZIPs are expanded as source/config entries under each `wcc_explicit_lr_v1/source_snapshot/` path. The two registry CSVs are kept byte-for-byte because they contain configuration/source hashes and references only. Any referenced `results/...` or `/data1/...` path remains an external historical reference. Its target files are not included.

Output data, CSP features, predictions, evaluation tables, logs, checkpoints, pretrained weights, cache files, private instruction/progress files and symlinks were excluded. Common private-key, token, bearer-credential and hard-coded password patterns were scanned in every selected text file, with no matches. See `EXCLUDED_SNAPSHOTS.json` and each source manifest for exclusions.

## Supplemental source selections

The archive includes two additional source selections. 60022/source_supplement/unique/ preserves 814 canonical entries from the 60022 migration sources. 7002/source_supplement/unique/ preserves 206 canonical entries from 7002. Their source manifests map selected paths to the archived entries and record blob IDs, hashes, modes and source-state metadata.

SOURCE_REACHABILITY_AUDIT.md records which source blobs were already reachable in repository history or earlier archives. The 60022 supplement adds 814 source paths, including 272 previously missing blobs. The 7002 supplement adds 206 source paths, including 205 previously missing blobs and one additional explicit path for an existing blob. Historical source does not establish runnable entry points or reported results.
