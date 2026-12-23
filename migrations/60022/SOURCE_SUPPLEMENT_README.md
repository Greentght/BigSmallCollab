# Supplemental source recovery

This supplement extends the initial migration source archive at refs/preservation/migrations. It is a source archive, not a runnable project.

The migration snapshots on 60022 contain independent nested Git repositories. Their HEAD commits and many source blobs are not reachable from the unified repository object database. The manifest records each snapshot HEAD, dirty-state summary, path, Git blob ID, SHA-256, file mode, and whether the source can be recovered from the initial archive, current main HEAD, or a new canonical entry.

New source blobs are stored once below 60022/source_supplement/unique/ and shared through Git object deduplication. SOURCE_SUPPLEMENT.json maps selected snapshot paths to their canonical archive target. The selection includes method code, configs, tests, launch helpers, selected research protocols, and bundled third-party license text. It preserves independent WCC, CSP, temporal, DCM, HFD, MCC, and related source where present.

The archive excludes datasets and trial tables, outputs, evaluation reports, logs, model weights, checkpoints, caches, hardware inventory metadata, private instruction/progress documents, and symlinks. No training, evaluation, data preparation, or result generation was performed.
