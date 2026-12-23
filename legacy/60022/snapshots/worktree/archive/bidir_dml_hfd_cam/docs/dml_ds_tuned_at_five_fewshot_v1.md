# 五组调优 DML-DS 加入 AT

新增条件为 DML-DS+AT，比较对象是最近已完成的
`dml_ds_parameter_batch2_fewshot_100_v1` 最终 DML-DS 配方。
教师优化器及方向权重搜索仍独立运行；本实验不采用尚未锁定的搜索候选。

| 教师 | 学生 | 数据集 | 被试数 | 三种子任务数 |
| --- | --- | --- | --- | --- |
| CBraMod | IFNet | BNCI2014001 | 9 | 27 |
| MIRepNet | ADFCNN | BNCI2014004 | 9 | 27 |
| NeuroGPT | IFNet | BNCI2014004 | 9 | 27 |
| NeuroGPT | IFNet | BNCI2015001 | 12 | 36 |
| NeuroGPT | IFNet | AlexMI | 8 | 24 |

各被试独立 few-shot：分层 30% 校准训练、70% 固定测试；种子
666、667、668，100 epoch，固定终点模型。共新增 141 项正式训练。
参数在 `configs/experiments/fewshot_dml_ds_tuned_at_five_v1.yaml`，不记录分数。
完整复用双方初始化、独立随机数流、样本顺序、优化器、学习率调度、batch、
辅助头 CE 及双向主头 KL 配方。运行前检查与匹配基线的初始化和输入身份。

AT 直接复用 `collab/attention_transfer_all.py` 及
`collab/cross_domain_features.py`，三层注意力图，目标端 detach，双向在线训练，
无额外可学习参数。分别池化到两侧原生空间/时间的较小尺寸，再按通道计算能量、
归一化、均方误差；三层损失求和。教师、学生各加权重 1 的 AT；
epoch 1–5 权重为 0，6–10 从 0.2 线性升至 1，此后保持 1。
MIRepNet 继续使用宽带源经 8–30 Hz、训练集拟合 EA、45 通道映射；
IFNet 保留两个完整频率分支，NeuroGPT 保留两个原生 chunk。

预检仅从 30% 校准集内划内部验证集，训练两轮；在预检中立即启用 AT
以检查五条原生输入路径及双向梯度隔离。另在三个教师路径上，将 AT 权重设为零，
与原 `run_nine_tuning` 核心比较最终权重和预测的完全一致性；再核对一次中断恢复。
预检不计入正式结果，全部通过后才运行正式 141 项。

通过 `python -B -m experiments.bidir.queue_tuned_at --prepare-only` 冻结任务及生成初始报告。
使用 tmux 会话 `dml_ds_tuned_at_five_v1` 运行同一命令（去掉 `--prepare-only`）。
队列以共享锁协调：本队列最多 4 个、共享队列合计最多 10 个训练进程，
GPU 投放按 2026-11-30 更新的用户要求：先选计算利用率低于 100% 的卡；
达到 100% 时再要求计算进程与预留进程少于 3；保留 8 GiB 空闲显存检查。
活动队列通过 `experiments.bidir.launch_gpu_dispatch --queue at` 启动，
资源策略与决策另行记录，详见 `docs/gpu_dispatch_policy.md`。
各数值库线程和 PyTorch intra/inter-op 均为 1，DataLoader worker=0。
恢复时检查冻结代码、来源文件、参数、预测及完成身份；不要求保留已完成模型权重。

训练产物在 `/data1/llx/BigSmallcollab/results/bidir/dml_ds_tuned_at_five_fewshot_100_v1/`。
小型报告在真实 checkout 目录 `results/dml_ds_tuned_at_five_fewshot_100_v1/`：
`manifest.json`、`preflight.json`、`controller.json`、`summary.json`、逐被试种子 CSV 及 Excel。
Excel 分别报告教师和学生的 Accuracy、Balanced Accuracy，
每种子先平均被试再等权平均三个种子；任何缺失均留空。
AT 和匹配 DML-DS 的分数均由实际预测复算。

主比较为 AT 减匹配 DML-DS，不从 AT 测试表现选择参数。
历史 CE 仅用作固定参考，明确标出；不声称本次重新训练过 CE。
每被试先平均三个种子的差值，再给受试者配对 t 区间；
区间未校正，五组双方共十项检验的 p 用 Holm 校正。
这些设置曾被查看测试表现，属于开发性实验。
