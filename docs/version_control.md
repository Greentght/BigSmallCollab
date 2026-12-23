# Version control and historical source archive

<a id="daily-workflow"></a>
## 日常开发流程

你只需用自然语言说明目标，不必指定 Git 命令或分支。Codex 会先检查工作区和现有任务是否冲突，再按下面的默认流程处理。

| 情景 | 默认做法 |
| --- | --- |
| 普通文档或代码修改，没有并行任务 | 在正式 `dev` checkout 工作。只改请求范围，检查差异并运行适用测试，提交到 `dev`。通过验证后再把同一提交快进到 `master`。 |
| 需要独立开发，或现有实验会读同一份代码、依赖或结果目录 | 使用 `feature/*` 分支。必要时在 `~/BigSmallCollab-worktrees/` 建共享 Git 历史的 worktree，让正在运行或暂停排队的任务继续使用原目录。例如 LOSO 还在运行时要调整 CSP，就隔离到 feature worktree，不能改运行任务依赖或结果。 |
| 用户提出做实验 | Codex 先说明沿用版本和配置、对照改动、数据与划分、师生配对、分窗与目标、损失和梯度去向、冻结项、推理头与融合、指标及运行范围，并区分校准集内诊断和外测。用户不需要提供 Git 命令。只讨论可行性时不启动训练。获准运行时使用唯一 run ID、独立日志和 artifact 路径，并在命名 tmux 会话中启动。 |
| 实验或实现完成 | 核对计划、源码和数据身份、预测与报告，再将采用的实现提交到 `dev`，测试通过后快进到 `master`。有价值但未采用的源码按 `archive/legacy` 的 source-only 规则保存来源和哈希，不把它混入稳定版。重要结果通过来源、配置、预测和报告复核后再创建新 tag，已有 tag 保持不动。 |

日常路径是先检查冲突，再选 `dev` 或隔离的 feature worktree，随后验证并逐步进入 `dev` 和 `master`。清理旧目录、备份、worktree 或实验产物前先取得用户确认。

## Canonical repository and branches

GitHub `origin` is the single synchronization source for this project. `dev` is the default integration branch. `master` is the stable branch and receives reviewed changes after their checks pass. Use `feature/*` branches for isolated implementation and documentation work. Keep feature worktrees under `~/BigSmallCollab-worktrees/` so the shared source tree and experiment sessions remain undisturbed.

Linked worktrees require a Git version that supports them. Use the approved tools Git by its absolute path when the system default is too old. A local shell can create a worktree from `origin/dev` as follows.

```bash
GIT_TOOLS_BIN=/path/to/git-tools/bin
export PATH="$GIT_TOOLS_BIN:$PATH"
export BSC_GIT_EXECUTABLE="$GIT_TOOLS_BIN/git"
"$BSC_GIT_EXECUTABLE" fetch origin
"$BSC_GIT_EXECUTABLE" worktree add -b feature/my-topic \
  "$HOME/BigSmallCollab-worktrees/my-topic" origin/dev
cd "$HOME/BigSmallCollab-worktrees/my-topic"
"$BSC_GIT_EXECUTABLE" status --short
```

For an existing branch, add its worktree without `-b`. Do not make a full project copy to create a version-control workspace. Do not edit an active run tree. Each new SSH session should first change to the authorized project directory before running project commands.

Synchronize only by fast-forward. Review the working tree and stage only intended source, configuration, and documentation files. Do not force-push, reset a shared branch, or move or delete a formal result tag. A project integrator reviews and coordinates each change. A feature branch may be published with an ordinary push for collaboration, for example with `$BSC_GIT_EXECUTABLE push origin feature/my-topic`. The integrator then merges the reviewed change into `dev`, pushes `dev`, and fast-forwards `master` after its checks pass. Keep generated outputs unstaged unless a user explicitly requests a tracked artifact.

```bash
"$BSC_GIT_EXECUTABLE" fetch origin
"$BSC_GIT_EXECUTABLE" status --short
"$BSC_GIT_EXECUTABLE" merge --ff-only origin/dev
```

The candidate tag `v1.0-wcc-p-rc.1` identifies a release candidate and does not establish a formal paper reproduction. Once a tag is tied to verified important results, keep it immutable. A later source change receives a new tag after review and verification.

## Git in the training process

Run training from a named tmux session with the actual interpreter selected by absolute path. Set `BSC_PYTHON` to the validated `labram` interpreter and set `BSC_GIT_BIN_DIR` to the directory containing the intended modern Git binary. Put `BSC_GIT_BIN_DIR` at the front of that child process's `PATH` and set `BSC_GIT_EXECUTABLE` to `BSC_GIT_BIN_DIR/git`. This lets the run record inspect the linked worktree while leaving the host's default Git and the selected Python environment unchanged. The [README training template](../README.md#training-example) demonstrates this setup.

## Source, data, reports, and run artifacts

Keep source code, tests, configs, and documentation in Git. Keep datasets outside the checkout under `BSC_DATA_ROOT`, pretrained weights under `BSC_PRETRAINED_WEIGHTS`, and generated caches, checkpoints, predictions, and training artifacts under `BSC_ARTIFACT_ROOT`. Use site-specific mount points through these variables and do not publish private host paths in shared project documentation.

For the active runner, the per-run directory is `BSC_ARTIFACT_ROOT/results/runs/<run-id>/`. Model weights and caches also stay under the external artifact root. Compact per-run report JSON files are written to the checkout's real `results/runs/` directory. Git ignores `results/` by default. Keep that directory as a real local directory and do not commit generated reports unless asked.

New runs record the resolved plan, current Git commit and dirty state, source and data identities, dependency environment, run timestamps, output paths, and hashes of associated artifacts. The record is written next to run artifacts as `run_record.json` with a `run_record.json.sha256` checksum sidecar. Historical runs are not automatically backfilled. If an old run lacks provenance, report the missing fields as unknown.

## Recovering archived research source

The designated preservation branch is `archive/legacy`. It keeps source-only migration snapshots at the original versioned paths under `migrations/60022/` and `migrations/7002/`, with per-source manifests and a reachability audit. The archived source can help recover code and configurations. It is not a copy of historical data, model weights, training results, logs, private agent instructions, or all of the original Git repository history. Read the source snapshot README and manifest for each version before interpreting a file.

After `archive/legacy` is available from `origin`, inspect the archive index and extract only the required migration subtree into a separate recovery directory. Do not extract it over an active worktree.

```bash
"$BSC_GIT_EXECUTABLE" fetch origin \
  refs/heads/archive/legacy:refs/remotes/origin/archive/legacy
"$BSC_GIT_EXECUTABLE" show origin/archive/legacy:migrations/README.md
mkdir -p "$HOME/BigSmallCollab-migration-recovery"
"$BSC_GIT_EXECUTABLE" archive --format=tar origin/archive/legacy \
  migrations/60022 migrations/7002 migrations/SOURCE_REACHABILITY_AUDIT.md \
  | tar -x -C "$HOME/BigSmallCollab-migration-recovery"
```

Use the manifest's source path, source Git state, and SHA-256 entries to verify recovered files. A snapshot may include dirty or untracked source described in its manifest. Preserve the original source entry and its checksum when relocating a file. Do not infer experiment outcomes from archived code or a configuration alone.

## Before a result is cited

Associate a result with its method, task, teacher/student pair, subject, seed, split and evaluation scope, configuration hash, source identity, runtime, prediction artifact, and report. Verify that the cited tag or commit contains the code associated with the record. Separate calibration-set internal diagnostics from outer-test metrics. The experiment protocol is described in [reproducibility and data preparation](reproducibility.md).
