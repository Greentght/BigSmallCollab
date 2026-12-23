# C-MLP 动态门控外测

NeuroGPT → EEGNet，BNCI2014001、BNCI2014008、Nakanishi2015，27名被试、666/667/668 共81组。复用 `wcc_linear_mlp_outer_v1` 冻结的外测头与标签，保留原始数据划分。A 仅主头，B 原固定融合（α分别为0.8、0、0.7），C 使用相同α及尺度匹配，D 使用尺度匹配的逐试次门控。

在每组原校准集上用种子固定的分层打乱三折。每折重新训练教师与学生100轮，保持 C-MLP 配方，预处理及类权仅拟合该折训练部分。拼接折外主辅 logits，计算 float64 全元素总体标准差之比 s。尺度及门控拟合不接触外测数据。

门控输入为主头及 s 倍辅助头的 top1-top2 间隔、各自归一化熵和二者温度1 softmax 的 JS 散度。特征按折外均值和标准差标准化，常数列标准差置1。每被试种子独立以零初始化 L-BFGS-B 最小化类平衡融合交叉熵加 0.005 倍斜率平方和，截距限于 [-8,8]，斜率不受限。外测仅应用冻结尺度和门控。

主指标 BA，另报 Accuracy、逐种子配对差、按被试三种子平均后的描述性95% t 区间及胜平负。稳定标准为 D−A 三种子均正且被试胜者过半。保存逐折原始预测、UID、配置及哈希，测试门控统计和相对 A 的改错纠错。外部运行产物位于 `/data1/llx/BigSmallcollab/results/bidir/wcc_mlp_gate_outer_v1`，汇总在仓库 `results/wcc_mlp_gate_outer_v1`。

队列 `nice -n 10 python -B -u -m experiments.bidir.queue_wcc_mlp_gate_outer_v1` 必须在具名 tmux 内运行并记录外部日志。共享 GPU 调度最多10个worker，保留12GiB空闲显存保护和OOM重试。

