# Stage 1B: 三小模型 × 五宽带数据集 CAM 机制普适性验证（cam_small_all5_v1）

本实验检验阶段 1 H2 结论（时间平均 CAM 辅助监督对轻量 EEG CNN 的少样本泛化增益与校准度提升）是否在**全部 3 个小模型（`IFNet`、`EEGNet`、`ADFCNN`）× 全部 5 个宽带数据集（`BNCI2014004`、`BNCI2014001`、`BNCI2014001-4`、`BNCI2015001`、`AlexMI`）**上普适成立，共 15 组、47 位被试、3 个种子（666/667/668）、3 个因果对照条件（共 1,269 次 100-epoch 训练，按 423 个 `(dataset, model, subject, seed)` 单元并行调度）。

## 统一固定配方与因果对照

- 严格遵循 `configs/protocols/fewshot_fixed.yaml`（`model_isolated_streams_v1`、30% 校准 / 70% 测试、100 epoch、固定末轮评估、每进程 1 CPU 线程、DataLoader workers=0）。
- 每个小模型在 5 个数据集上**共用同一套原生默认超参**（来自 `configs/models/{ifnet,eegnet,adfcnn}.yaml`，无逐数据集/逐配对调参）：
  - `IFNet`：AdamW, `lr=1e-3`, `wd=0.01`, `batch_size=16`
  - `EEGNet`：AdamW, `lr=1e-3`, `wd=1e-4`, `batch_size=32`
  - `ADFCNN`：AdamW, `lr=1e-3`, `wd=1e-4`, `batch_size=32`
- 三个同随机流、同初始化的因果条件：
  1. `ce_matched`：原生单头 CE；
  2. `dual_flatten_ce`：与主头同位置的 Flatten 线性辅助头（权重 1.0，排除多头/2× CE 损失尺度解释）；
  3. `cam_ce`：末层时序特征逐位置 `Conv1d(D, K, 1)` + 时间平均辅助头（权重 1.0）。
- 针对 `ADFCNN` 主头输出 `LogSoftmax` 的特性，双头集成统一在概率空间取均值 `0.5 * (softmax(main) + softmax(aux))`，同时完整导出 `main_logits`、`aux_logits` 与逐时间窗 `cam_maps [N, K, T]`。

## 产物位置

- 配置文件：`configs/experiments/cam_small_all5_v1.yaml`
- 外部产物：`/data1/llx/BigSmallcollab/results/bidir/cam_small_all5_v1/`（跨机自动解析至 `SHARED_DATA_ROOT`）
- 汇总报告：`results/cam_small_all5_v1/`
