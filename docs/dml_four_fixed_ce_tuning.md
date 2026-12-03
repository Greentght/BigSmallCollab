# 固定 CE 后四组 DML-DS 调参

2026-12-03 用户要求先调 CBraMod–IFNet/001、MIRepNet–IFNet/001、
CBraMod–ADFCNN/AlexMI、NeuroGPT–IFNet/AlexMI。只训练 DML-DS，
保留 CE、DS-only 和 DML-DS+AT 的既有参数与结果。

搜索参数在 `configs/experiments/fewshot_dml_ds_four_v2.yaml`，只存参数。
每组从正式 DML YAML 的当前条目出发。D0 保留已调数值，只补齐等价默认字段；
不重置辅助头倍率、权重、温度或优化器。初始化与随机数流继续使用各条目的
native/legacy 实现，外层来源、输入和划分与原记录核验。MIRepNet 旧记录
只保留模型初始化哈希；辅助头按原种子算法构造，并用两轮原实现权重和预测
做真实数值对照，不补写历史哈希。

每组五套候选：D0当前配方；D1学生接收KL系数减半；D2学生辅助CE系数乘0.25；
D3前20轮关闭KL、随后10轮线性开启；D4分别调整 CBraMod–IFNet 辅助权重
为 `[1,4]`、MIRepNet–IFNet 辅助头学习率倍率为0.3、CBraMod–ADFCNN
学生接收KL系数为0.05、NeuroGPT–IFNet学生weight decay为0.01。
其他设置保持各组当前配方，包括batch和教师优化器；所有候选保留双向蒸馏。

使用宽带源，每被试30%训练池/70%固定测试，100轮，种子666/667/668。
训练池内三折分层验证，内部种子偏移81013；EA只在当前训练折拟合。
每个校准trial恰有一次OOF预测，每种子先对被试等权，再三种子等权。
以学生OOF Accuracy选参，同分比较OOF交叉熵，再按D0优先顺序。
外部测试仅用于选定配方的最终评估；这些组合已参考过历史测试表现，属于开发性实验。

搜索1530项（34个被试设置×3种子×5候选×3折），最终重训102项，均为DML-DS。
预检包括四组D0、四组D4、原MI/pair核心数值对齐及native/legacy断点恢复。
每worker一个CPU线程、DataLoader worker=0，本队列最多4进程、共享最多10进程，
按既有GPU利用率策略分配，保留8GiB空闲显存检查。

运行 `/home/lixinli/anaconda3/envs/mirepnet/bin/python -u -B -m experiments.bidir.queue_dml_four`。
`--prepare-only`只冻结任务，`--smoke-only`只做预检。
训练和临时恢复状态在 `/data1/llx/BigSmallcollab/results/bidir/dml_ds_four_fixed_ce_cv3_v2/`；
报告在 `results/dml_ds_four_fixed_ce_cv3_v2/`，使用
`python -B -m experiments.bidir.report_dml_four`刷新。
完成后保留验证选择、真实最终结果和参数变更建议，不自动覆盖正式YAML或AT结果。
