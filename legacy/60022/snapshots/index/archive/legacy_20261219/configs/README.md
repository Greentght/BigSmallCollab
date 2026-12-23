# 实验配置维护

当前对照从 [final/](final/) 查找，入口见 [实验管理](../docs/experiment_management.md)。每个 YAML 包含 `method` 和 `entries`。键依次为数据集和单模型名或 `教师_学生`。普通条目含 `status` 和 `params`。WCC 在每个配对下共享 `params`，各融合方式的状态和附加设置在 `fusion` 下。用 `python -B -m experiments promote` 定稿，预览通过后加 `--apply` 只替换目标条目。

- [teacher_ft](final/teacher_ft.yaml) 和 [student_ce](final/student_ce.yaml) 维护训练基线，配对直接引用。
- [fusion_concat](final/fusion_concat.yaml) 和 [fusion_gate](final/fusion_gate.yaml) 分开维护两种简单融合。
- [kd_offline](final/kd_offline.yaml) 保存教师微调结束后的 KL 对照。
- [wcc](final/wcc.yaml) 通过 `fusion.mode` 选择 `raw_equal`、`scaled_equal`、`fixed` 或 `dynamic`。命令行 `--fusion` 只覆盖本次选择。
- [wcc_linear_post](final/wcc_linear_post.yaml) 只在 Linear 后做整段 KL。
- [csp_transfer](final/csp_transfer.yaml) 仅覆盖 MI-001，按 `--arm` 指定 A 到 F。

公共拆分与随机数见 [MI 协议](protocols/fewshot_fixed.yaml) 和 [跨范式协议](protocols/managed_erp.yaml)。`datasets/` 保存数据集事实，`models/` 保存模型基本设置。旧方法配置和搜索范围位于 `methods/`、`experiments/`、`reproductions/`，供原脚本与历史复现使用。
