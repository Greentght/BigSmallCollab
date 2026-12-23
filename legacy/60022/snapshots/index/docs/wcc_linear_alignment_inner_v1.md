# Linear 前后对齐与无蒸馏对照

沿用四窗 Linear 聚合实验的 NeuroGPT → IFNet、BNCI2014001、BNCI2014008、Nakanishi2015 全部被试及种子 666、667、668。共 81 个被试种子组，沿用各任务原校准集，MI 为 30%、BNCI2014008 为 5%、Nakanishi2015 为 80%，均在校准集内按类保留末三分之一作验证。外测不参与。教师先完成 100 轮训练，再冻结并在评估模式生成内训练逐窗目标。三组共用教师目标、学生初始权重、随机流、批次顺序及训练预算。

三组均保留原生主头 CE 和学生自学整段聚合层的 CE。教师与学生各有独立的跨窗共享 W，四窗类别中心化后按窗排列输入 Linear(4K,K)，初始化为窗均值。

- ce 不使用蒸馏。
- pre 沿用原 learned 的四窗类别 KL，温度 4，乘温度平方，按教师温度 1 熵门控加权。
- post 对教师与学生各自 Linear 后的整段 logits 计算一次 KL，乘温度平方。每试次权重为原四窗门控之和，按批内总权重归一，保持两组试次权重一致。

KD 权重、预热、递增、学习率和优化器沿用原配置。融合使用主头与辅助头 logits 各半，仅用于验证评价。每组重放原 learned 并核对教师目标与聚合哈希、三头预测差异和最大绝对误差。

主头、辅助头、融合分别报告 BA 和 Accuracy。差值按被试内平均三种子后计算配对双侧 t 95% 区间与胜平负，另列种子差值。区间未经多重比较校正。

运行入口为 `experiments.bidir.wcc_linear_alignment_inner` 和 `experiments.bidir.queue_wcc_linear_alignment_inner`。结果及日志位于 `/data1/llx/BigSmallcollab/results/bidir/wcc_linear_alignment_inner_v1/`，完成后自动导出 `results/wcc_linear_alignment_inner_v1/`。续跑时核对各组完成哈希。队列在共享 GPU 锁下批量派单，最多四个本轮 worker，不改变其他队列。
