# P300 单窗 WCC

## 设计

在 BNCI2014008 和 BNCI2014009 上检验整段单窗蒸馏相对原四窗 WCC 和学生独训的外测表现。教师为 CBraMod、NeuroGPT，学生为 EEGNet、ADFCNN。8 组共 216 学生折，54 个被试种子组合共享 108 个教师轨迹。种子为 666、667、668。

沿用原 P300 WCC v4 的宽带来源、校准划分、预处理、模型初始化和优化配置。008 使用每类前 5% 校准，009 使用前 10%，其余试次外测。两个主头使用校准集逆频率加权 CE。教师最终骨干特征立即 detach，按原版共享投影生成时间 logits，均值后作为单窗目标。CBraMod 保留一个真实 token，NeuroGPT 将 11 或 7 个 token 按原版打包为四窗并共享投影。学生沿用原版点式时间头，先平均时间 logits，再对类别计算一次 KL。教师与学生辅助分支分别由探针 CE 和 KD 更新，学生骨干同时接收主头 CE 和辅助头 KD。辅助头不使用标签 CE。蒸馏门控从平均教师 logits 的 T=1 概率熵计算，温度 4，权重 .5，预热及爬升各 5 轮，共 100 轮。测试采用 .5 等权融合并折叠至原分类器，检查输出与结构。CE 类别权重不用于 KD。

## 执行与核验

原版历史结果保持不变。教师按相同身份重放并与原版外测 logits、试次和标签核对。学生独训和四窗结果复用原版经过哈希验证的记录。报告核对试次、标签、初始化与数据来源。主指标为外测 Balanced Accuracy，同时报告 Accuracy 和 AUROC。按被试和种子等权，配对区间先平均被试内种子。

在仓库目录使用 tmux 运行 experiments.bidir.queue_p300_wcc_onewin_v2。状态与日志位于 /data1/llx/BigSmallcollab/results/bidir/p300_wcc_onewin_v2/，会话名 p300_wcc_onewin_v2。汇总由 experiments.bidir.report_p300_wcc_onewin 生成，使用 --require-complete 要求完整结果。报告位于 results/p300_wcc_onewin_v2/。
