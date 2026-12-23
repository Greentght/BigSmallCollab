# 全长卷积 C 外测对照

NeuroGPT → EEGNet，SSVEP、MI-001、P300-008，三个种子共81组。沿用原 C-Linear 100轮、训练划分、优化器、温度、权重及固定融合系数。双方各用独立的 Conv1d(D,K,T)，T 为本侧完整特征长度，groups=1、padding=0，输出每类一个值。

教师特征停止梯度，教师头用标签交叉熵训练。学生用原生及辅助交叉熵和整段 KL。原四窗方案的置信权重由聚合前各窗熵求和。本方案没有窗口，改用教师全长输出的 T=1 熵置信度，按批次归一化加权 T² KL。主比较为学生主头与独训，另列辅助及固定融合。复用经划分、初始化和配置核验的历史 C-Linear 与独训结果。

运行源码来自隔离快照 /data1/llx/BigSmallcollab/cache/fullconv_workspace_v1，基于 wcc-mlp-outer-v1，补齐 archive/legacy_20261219/experiments/bidir 下缺失的 Python 依赖。使用命名 tmux、共享 GPU 调度锁、单线程和显存保护。外部产物在 /data1/llx/BigSmallcollab/results/bidir/wcc_fullconv_outer_v1，汇总在 results/wcc_fullconv_outer_v1。

## Reproducing the source snapshot

The isolated branch `wcc-fullconv-outer-v1` includes the five historical Python modules imported by this experiment that were absent from its parent tree. Their bytes match the executed private snapshot. Export the branch with `git archive` into a separate directory and run from that directory with the project environment and existing data/baseline paths. Do not overwrite the active checkout. The source snapshot is required because the main working tree is being reorganized.
