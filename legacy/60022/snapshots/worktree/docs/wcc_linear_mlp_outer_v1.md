# C 聚合层 GELU MLP 外测对照

沿用 wcc_linear_alignment_grid_outer_v4 的 NeuroGPT → EEGNet C，覆盖 BNCI2014001、BNCI2014008、Nakanishi2015 的 27 名被试和 666/667/668 三个种子。校准、外测、预处理、训练轮数、优化器、损失、权重和融合系数沿用 v4。只将教师与学生的四窗共享投影聚合由 Linear(4K,K) 换为 Linear(4K,4K) → GELU → Linear(4K,K)。

输入每窗先按类别中心化。隐藏层前 K 行和后 K 行分别初始化为原均值权重和其相反数，输出对应权重为正负单位阵。由 GELU(x)−GELU(−x)=x 保持初始均值函数，其余隐藏特征独立确定性初始化，隔离随机流。教师原生头和辅助监督、学生原生 CE 与辅助 CE、四窗置信总质量加权的整段 KL、温度平方和预热均沿用 v4。教师评估模式生成训练目标，教师和学生的聚合层独立学习。教师目标可因聚合层变化而变化。

每组核对 v4 的训练/外测 UID、标签、批次顺序、类别权重及模型初始化，保留教师目标哈希、新旧主辅预测。外测融合系数固定为 MI 0.8、P300 0、SSVEP 0.7。按被试平均三种子后计算配对差和描述性 95% t 区间，另提供逐组指标、种子差值与胜平负。

运行 `nice -n 10 python -B -u -m experiments.bidir.queue_wcc_mlp_outer_v1`，须置于具名 tmux 并将日志写入外部日志目录。队列使用共享资源锁、10 worker 上限和 GPU 显存保护。运行产物在外部 `results/bidir/wcc_linear_mlp_outer_v1`，汇总在本仓库 `results/wcc_linear_mlp_outer_v1`。
