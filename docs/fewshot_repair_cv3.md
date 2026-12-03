# 八项 DML-DS / AT 调参的三折验证

本轮是开发性 few-shot 调参，保持先前八项设置和每阶段五个候选。
只跑 DML-DS 与 DML-DS+AT，不新增 CE 或 DS-only。

- 每位受试者的外层划分保持 30% 校准、70% 测试，种子 666、667、668。
- 校准集内采用分层三折，`shuffle=True`，划分种子为外层种子 + 81013。
  每折训练约占全部样本 20%，验证约占 10%。每个校准 trial 恰好验证一次。
- 三折均独立从对应的官方预训练教师、随机初始化学生及辅助头开始，训练
  100 epoch。MIRepNet 沿用 8–30 Hz、45 通道和仅训练数据拟合 EA。
- 一个候选的三折预测先合并为每受试者/种子的 OOF 预测，再计算 Accuracy
  与 BA。先被试等权，再三个种子等权；不直接平均大小不同的折准确率。
- 选择学生 OOF Accuracy 最高的候选；同分时依次按学生 OOF 交叉熵较低、
  冻结候选顺序选择。交叉熵来自实际评估 forward 的 logits，不额外前向，
  不读取测试分数选参。
- 完成 D 阶段后固定其选择再执行 B 阶段。锁定后使用完整 30% 校准集独立
  重训 100 epoch，最终结果只报告 70% 测试集。Accuracy 和 BA 都保留。
- D 阶段 1,575 个训练、B 阶段 1,575 个训练、最终匹配重训 237 个，最多
  3,387 个正式训练单元。短训预检另计，不记为正式结果。

配置：`configs/experiments/fewshot_dml_ds_repair_cv3_v1.yaml`。
启动（在项目目录使用已配置训练环境）：

```bash
python -u -B -m experiments.bidir.queue_repair_cv
```

tmux 会话为 `dml_ds_repair_cv3_v1`，可在同一冻结配置下重启队列并接管仍在
运行的 worker；训练断点按原五轮间隔保存。预检包含真实三折划分、原生及
历史 RNG 路径、实际 logits/预测一致性、AT 梯度和中断恢复。

数值实现复用未修改的 `run_repair_eight`，新 wrapper 只替换内部划分并保留
评估 logits。完整训练身份包括 fold、数据 UID、参数和数值源码指纹。最终
重训沿用已有正式复现实现；完成后更新唯一正式配方
`configs/experiments/fewshot_dml_ds_final.yaml`，候选分数不写进参数 YAML。
历史结果与初始 CE 参考保留。正式结果读取器仅在全部匹配最终训练完成并
核验实际参数、预测哈希之后接入本轮来源。

训练文件保存于
`/data1/llx/BigSmallcollab/results/bidir/dml_ds_repair_cv3_fewshot_100_v1/`；
进度、验证候选与测试结果报表保存于 checkout 的真实目录
`results/dml_ds_repair_cv3_fewshot_100_v1/`。汇总不完整时留空。
每个训练 worker 的数值库、PyTorch intra-op/inter-op 均为一个 CPU 线程，
DataLoader workers=0；本队列最多四个、共享最多十个 worker。GPU 按现有
利用率优先、100% 时进程数限制及 8 GiB 空余显存规则调度。
