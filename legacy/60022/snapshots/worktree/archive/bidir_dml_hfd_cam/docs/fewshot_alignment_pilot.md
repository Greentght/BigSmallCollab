# EEG内部投影、位置关系与原始输入梯度试验

本轮独立于正在运行的三折调参，不修改其冻结代码、候选或正式参数YAML。
任务范围为三个配对：CBraMod–IFNet/BNCI2014001，MIRepNet–ADFCNN/
BNCI2014004，NeuroGPT–IFNet/BNCI2014004。各用受试者索引0、1，种子
666、667、668。保持项目被试内few-shot的30%校准/70%测试；在校准集内
按已冻结的三折划分训练，每折100 epoch。本轮仅做开发性OOF验证试验，
不评估外层70%测试集，不据此宣称全受试者、全数据集或相对CE的提升。

复用已完成、相同初始化/配方/UID的54个D0 DML-DS验证折。新增四种条件，
每种54折，共216个正式训练单元；不新增CE或DS-only。

| 条件 | 实现 | 首轮固定设置 |
| --- | --- | --- |
| `legacy_at` | 原三层能量AT，作为匹配的旧对齐参考 | 两方向各0.1；三层求和 |
| `projected_dp` | 中间层的特征及尚存电极轴一起作为输入通道；每个接收侧用1×1卷积投影到D维，匹配对端的固定随机投影 | D=32；P≤8，CBraMod当前层为4 |
| `position_relation` | 中间激活形成每trial内部P×P中心化余弦关系矩阵，比较非对角元素 | 对齐时间位置数后计算MSE |
| `position_attention` | 将上述非自身位置关系转为行softmax分布，比较对端分布 | 温度0.5；行KL×T² |

三个新条件均只用中间层，两个方向各0.1，预热5轮、渐增5轮。固定损失
系数不代表不同损失拥有相同梯度强度；这是可行性与方向性试验，不能把
任一候选的结果直接解释成某种注意力理论更优。参数、损失归一化和梯度
诊断均写入实际训练身份。P表示特征序列上的有序位置；不同模型的感受野
仍有差异，不声称这些位置逐点等同于原始EEG时间窗。

投影目标使用每个架构的固定随机映射，参考权重不更新；每个接收方向在
其对端参考坐标中学习自己的映射，避免两个可学习投影器仅通过共同输出
常数降低匹配损失。投影器注册到各自辅助头的优化器与恢复状态中。D是
潜在特征维度，不能解释为原始电极。位置关系保持整个trial内部的结构，
不依赖batch中的其他trial；它不是SP的样本间Gram矩阵。softmax矩阵由
中间激活构造，不是Transformer原生Q/K矩阵。

另做三组真实单batch的梯度注意力诊断，不将其算作100轮实验：

- 对共同的原始`[B,C_native,1000]`输入求CE梯度，再检验梯度匹配损失能否
  产生非零、有限的二阶模型参数梯度并完成一次更新。
- IFNet包括两个滤波频带；CBraMod包括重采样、滤波、CAR和缩放；MIRepNet
  包括8–30 Hz、仅在训练折拟合并固定的EA、45通道插值；NeuroGPT包括
  逐trial/通道归一化，其模型内通道映射仍在计算图内。
- 线性滤波/重采样通过基向量响应构建可微算子，缓存保存在外部cache树；
  正式诊断前核验其前向与现有NumPy/MNE预处理一致性。该诊断只在数学SDPA
  内核运行，避免不支持二阶导的融合attention内核。
- 诊断保存失败原因或成功证据。梯度可计算不代表该方法已经改善准确率；
  是否扩展为完整训练需参考其代价、误差与后续验证。

队列使用tmux `dml_ds_alignment_pilot_v1`，入口：

```bash
python -u -B -m experiments.bidir.queue_alignment_pilot
```

独立复核原始输入梯度（修订版诊断过滤冻结参数，并处理NumPy负步长）：

```bash
python -u -B -m experiments.bidir.queue_alignment_pilot --gradient-only
```

最新诊断在`input_gradient_feasibility_v2.json`，记录其源码哈希和实际参数
更新幅度。最初的诊断文件保留，不将两个已修复的实现问题误报为方法不支持。

最多两个训练worker、每worker一个CPU线程、DataLoader workers=0，与现有
队列共享十worker上限和同一GPU资源锁。遵循利用率优先、饱和时进程数限制、
8 GiB显存余量和CUDA登记等待规则。源码/配方另行冻结，支持断点接管。

外部训练目录：
`/data1/llx/BigSmallcollab/results/bidir/dml_ds_alignment_pilot_fewshot_100_v1/`。
真实checkout报告目录：`results/dml_ds_alignment_pilot_fewshot_100_v1/`。
结果保留Accuracy、Balanced Accuracy与交叉熵；缺折不填汇总分数。
