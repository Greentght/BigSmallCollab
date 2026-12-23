# 60022 source-preservation snapshots

This filtered snapshot chain preserves the 60022 checkout committed source at ee1ff3b, the stage-0 index state, and the working-tree state. The worktree snapshot includes eligible tracked, untracked, and ignored source files. Each version has a SOURCE_MANIFEST.json with per-file Git blob IDs and SHA-256 digests.

Only source, configuration, tests, and research-design text are included. Dataset/result/cache/weight/artifact directories, binaries, symlinks, private AGENTS instructions, progress and tuning logs, user prompts, sensitive-named files, and high-confidence credential-signature matches are excluded. Ordinary historical filesystem path constants remain unchanged.

Bundle review found no filtered source blob unique to the three local bundle histories. GitHub refs and their independent ancestry are recorded in manifests/origin_refs.json; their source is not duplicated here.

The original checkout and its index/worktree remain preserved separately. This is a source-only recovery record and contains no data or experiment outputs.
