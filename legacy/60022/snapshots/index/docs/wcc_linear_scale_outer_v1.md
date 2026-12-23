# C 校准尺度匹配外测

训练身份沿用 wcc_linear_alignment_grid_outer_v4 和 wcc_linear_alignment_grid_erp_mirepnet_v4，教师为 NeuroGPT、CBraMod、MIRepNet，学生为 IFNet、EEGNet、ADFCNN。三任务使用种子 666、667、668，原始数据、划分、初始化、优化与训练 100 轮均不变。外测主辅 logits 来自原冻结结果。

原实验没有保留校准 logits 或学生权重。每个教师组重放一次教师以重建目标，核对目标和聚合 SHA。三个学生分别重放并在 eval 模式读取校准 logits。校准尺度为 float64 全部校准样本和类别的全局标准差之比 std(main)/std(aux)，ddof=0。拒绝非有限值及退化尺度。每折主辅外测重放需与原输出逐元素最大绝对差不超过 1e-5，且 argmax 一致。尺度完全不使用外测。

比较四种固定读出。raw_equal 为 0.5 main + 0.5 aux，scaled_equal 为 0.5 main + 0.5 s aux，raw_frozen 为 (1−α) main + α aux，scaled_frozen 为 (1−α) main + α s aux。主口径为 scaled_equal。原冻结 α 分别为 MI 0.8、P300 0、SSVEP 0.7。原始读出保留原 logits 的 float32 运算，尺度匹配使用 float64。

运行通过命名 tmux，使用 nice -n 10 与单线程。队列入口 experiments.bidir.queue_wcc_linear_scale_outer，先运行 --preflight。核验后在外部结果目录建立 PREFLIGHT_APPROVED，再运行正式队列。恢复时复用通过身份校验的折。原始结果保持不变。外部目录为 /data1/llx/BigSmallcollab/results/bidir/wcc_linear_scale_outer_v1。

报告入口 experiments.bidir.report_wcc_linear_scale_outer，自动导出使用 experiments.bidir.watch_wcc_linear_scale。报告位于 results/wcc_linear_scale_outer_v1，包含逐折、校准统计、种子均值、配对对照、覆盖审计与汇总。配对区间先对同一被试三个种子取均值，再计算描述性 t 区间，胜平负容差 1e-9。


## 后续训练的最终评估

`experiments.bidir.wcc_linear_scale_eval.evaluate` 接受确定性的 eval 模式预测函数以及校准、评估输入，返回融合 logits 和独立校准统计。先只用校准输入拟合尺度，再对评估输入应用。也可调用 `fit_scale` 和 `fuse` 分别处理已获得的 logits。命令行接受含 main_cal、aux_cal、main_test、aux_test 的 NPZ，输出必须位于外部结果目录。默认等权，原冻结权重可显式传入。此接口不更改历史训练入口。
