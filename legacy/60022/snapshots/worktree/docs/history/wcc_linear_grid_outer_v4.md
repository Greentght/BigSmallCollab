# C 方法跨模型外测

## 协议

三项任务使用完整校准集训练 100 轮，外测仅用于最终评估。种子为 666、667、668。MI 使用 BNCI2014001 的 0train 左右手数据，按种子固定 43/101 校准/测试划分。P300 使用 BNCI2014008 的 210/3990 划分，SSVEP 使用 Nakanishi2015 的 144/36 划分。UID、来源和分割由既有冻结协议核验。

教师为 NeuroGPT、CBraMod、MIRepNet，学生为 IFNet、EEGNet、ADFCNN。每位教师的离线校准目标服务三个学生。C 使用主头 CE、辅助头 CE 和整段蒸馏 KL。教师和学生聚合器独立学习，温度为 4，权重按原置信度规则计算，前 5 轮预热，随后 5 轮渐进至 0.5。辅助头学习率按学生各自的冻结倍率和低样本规则设置。P300 单物理 token 的教师输出在聚合器输入处重复为四槽，避免引入空窗。融合权重固定为 MI 0.8、P300 0、SSVEP 0.7。

Only Student CE 使用原生单头。学生初始化、优化器、批次、调度、随机流及类别权重在同一学生的各教师和方法间一致。原 NeuroGPT→IFNet 的 81 个 C/CE 折来自既有外测，离线目标未保留，重放教师并核对目标 SHA 后用于新增学生。历史 ERP 原生 CE 经初始化、分割、配置、环境和预测验证后登记至共享缓存。其余匹配 CE 只训练一次。

## 输入适配

MI 使用既有 WCC 的模型输入处理。P300/SSVEP 的 MIRepNet 为首次迁移，教师训练优化器参数沿用 MI-001。以原始 256 Hz 重采样至 250 Hz，保持物理时长。P300 使用 0.5–40 Hz 四阶零相位滤波，SSVEP 保留宽频。EA 仅在校准数据拟合并应用于外测，按源通道顺序使用标准电极坐标插值至 45 通道。探针按 11/61 个实际 token 配置。此迁移单列溯源。

## 执行与恢复

远端训练产物位于 /data1/llx/BigSmallcollab/results/bidir/，正式清单分别为 wcc_linear_alignment_grid_outer_v4 和 wcc_linear_alignment_grid_erp_mirepnet_v4。每组保留 evaluation.json、predictions.npz 和 completion.json。共享 CE 位于主目录的 ce/。清单记录参数、代码和源文件哈希。

在仓库目录中以 nice -n 10 启动命名 tmux 会话，使用 /home/lixinli/anaconda3/envs/labram/bin/python -B -u -m experiments.bidir.supervise_wcc_linear_grid_resume 恢复主队列，使用同一解释器运行 experiments.bidir.supervise_wcc_linear_erp 恢复迁移队列。监督器遵循共享锁、显存保护和 CPU 线程限制，明确 OOM 时有限重试。恢复时复用完成记录。日志写入各正式目录 logs/。

主队列通过 wcc_linear_grid_worker_fixed 修正 MI 参考索引为零基。早期 v4 的参考元数据偏移已通过冻结参数、随机协议、初始化、实际 UID 和 MIRepNet EA SHA 核验。证据位于主目录 logs/reference_audit.log、logs/reference_fold_audit.json。早期 v3 的 EEGNet/ADFCNN 辅助头倍率错误，其 C 结果未纳入。v3 仅在身份匹配时复用 IFNet 及原生 CE。

## 导出

运行 experiments.bidir.report_wcc_linear_grid，或以 --dataset 指定单一数据集。报告写入仓库 results/wcc_linear_alignment_grid_outer_report_v1/。逐组、逐人、逐种子、汇总 CSV 与覆盖审计 JSON 同目录。BA 使用百分比，配对差使用百分点。先对每人三个种子取均值，再以被试为单位计算描述性 t 区间及胜平负，容差为 1e-9。教师与学生等权汇总，不以外测选择超参数。报告 watcher 在各数据集完整后导出。


## 既有工作区依赖

`docs/wcc_linear_grid_dependencies_v4.json` 列出静态可达且相对 Git 基线缺失或不同的既有 Python 文件及 SHA-256。复现需要保留这些原工作区文件。动态导入和配置的身份另见各运行清单。生成清单的脚本为 `experiments/bidir/inventory_wcc_linear_dependencies.py`。
