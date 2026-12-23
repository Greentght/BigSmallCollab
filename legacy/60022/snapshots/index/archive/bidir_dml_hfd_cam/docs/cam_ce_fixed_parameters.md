# CAM-CE 固定参数与训练

同一方法、数据集、模型或师生配对只有一套当前参数。CAM-CE 入口读取
`configs/methods/cam_ce.yaml`，层级为数据集 → 教师–学生配对 → 完整参数。
第一轮优化器数值来自已确认的 CE，随后 CAM-CE 独立持有这些参数；训练时不继承
DML-DS 或 AT 参数。CE、DML-DS、DML-DS+AT 继续分别读取各自已登记的方法条目。
CAM 权重、辅助头结构和辅助头学习率都存入 CAM-CE 条目。

`configs/protocols/fewshot_fixed.yaml` 固定新实验的初始化、随机流、划分和预处理。
各模型使用模型种子偏移，dropout 使用该模型种子加 40001，洗牌使用实验种子加
100003。辅助头初始化使用独立作用域，完整恢复 CPU 和当前 GPU 随机状态。
换配对、增加辅助头或先执行另一模型，不改变本模型的初始化与 dropout 随机流。
原生模型配置、模型代码和真实输入的哈希冻结在每次实验的 manifest 中。

全试次 4 秒输入分别产生一个原分类头预测和一个 CAM 辅助预测。
CAM 在末层时间特征上用逐位置线性分类（Conv1d kernel=1），沿时间平均后计算一次 CE。
CBraMod 对电极求均值后保留原生时间 patch；NeuroGPT 合并同条试次的两个原生 chunk。
本轮双方各训练自己的 CE+CAM-CE，没有跨模型损失，所以可以使用各自的 batch。
推理使用各自原分类头。辅助头权重均为 1，100 epoch，种子 666/667/668，30/70 few-shot。

| 配对 / 数据集 | 大模型 batch、lr、wd | 小模型 batch、lr、wd |
| --- | --- | --- |
| CBraMod–IFNet / 001 | 16、3e-4、0.1 | 8、1e-3、0.01 |
| NeuroGPT–IFNet / 004 | 32、1e-4、0.1 | 8、1e-3、0.01 |
| NeuroGPT–IFNet / AlexMI | 32、1e-4、0.1 | 8、1e-3、0.01 |
| MIRepNet–IFNet / 004 | 8、1e-3、1e-6 | 8、1e-3、0.01 |
| CBraMod–EEGNet / 004 | 16、3e-4、0.1 | 8、1e-3、1e-4 |

所有来源均为已验证宽带；MIRepNet 从宽带派生 8–30 Hz，并只在校准集拟合 EA。
IFNet 保留 4–16 / 16–40 Hz 两个分支。AlexMI 沿用已登记的 3 秒加重复首秒的
4 秒规范化。测试试次不参与拟合或模型选择。

CE 来源直接冻结 `results/fixed_ce_reference_v1/source_registry.json` 中已登记的记录，
不再读取会随汇总刷新而变化的比较 CSV。学生和 MIRepNet 的独立 CE 随机协议匹配时复用，
且每次训练校验已保留的初始权重哈希。CBraMod 和 NeuroGPT 的教师参考来自历史配对全局
随机流，标记为 `historical_legacy_rng`，不能冒充统一随机协议下的 CE 对照。
历史 CAM 启动尝试与 DML-DS+CAM 记录保留在原目录，不改标签纳入本轮。

参数 YAML 不存结果、搜索历史、运行目录或来源。计划、参数哈希、来源和报告存入
`results/cam_ce_fixed_fewshot_100_v1/`，临时 checkpoint 和训练产物存入外部同名实验目录。
每个训练任务固定一张 GPU；本队最多 4 个单 CPU 线程 worker，服从共享 10-worker、
GPU 利用率优先、8 GiB 剩余显存和 CUDA 登记后再派发的规则。

```bash
python -B -m experiments.bidir.queue_cam_ce --prepare-only
python -u -B -m experiments.bidir.queue_cam_ce
python -B -m experiments.bidir.report_cam_ce
```

正式队列先对五组各做两轮校准集 smoke，再执行 132 次配对训练。
恢复状态保存双方模型、CAM、优化器、独立 dropout 与 sampler 状态；训练完成后删除
临时状态，保留指标、预测和来源。汇总只在所需被试和三个种子齐全时输出整组均值。
