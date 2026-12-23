# Supplemental 7002 source recovery

This supplement extends the local migration preservation chain. It contains deduplicated source-only files selected from the 7002 migration snapshots. It is not a runnable project.

The source snapshots did not contain nested Git metadata. The manifest records each source path, per-file Git blob ID and SHA-256, file mode, and all source snapshot occurrences. Entries shared with the initial archive or current main HEAD point to the existing target. Unique content is stored once below 7002/source_supplement/unique/.

The source-only selection retains independent WCC-P, WCC-CSP, LOSO preparation, and their required model/config/test support. It excludes datasets, trial tables, outputs, evaluation reports, logs, weights, checkpoints, caches, hardware inventory, private instruction/progress files, and symlinks. No experiment or training was run.
