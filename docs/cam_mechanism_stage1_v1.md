# Stage 1: CAM 机制验证与时空归纳偏置非对称性对照（cam_mechanism_stage1_v1）

本实验是方向 A（“异构能力反转 + 非对称/选择性协同”）的**第一阶段机制验证**，严格遵循 `AGENTS.md`（2026-12-04）的先机制诊断、后设计协同原则。本阶段仅做**单模型固定配方因果对照**并导出完整 `logits` 与逐时间窗 CAM 轨迹，为阶段 2（校准集 OOF 互补度/一致性/ECE 探针）与阶段 3（非对称选择性协同）提供可复核地基。

## 1. 观察到的现象与证据

1. 既有 `results/cam_ce_fixed_fewshot_100_v1/summary.json` 显示：纯单模型 `CAM-CE`（无同伴交互）使小 CNN 大幅提升（IFNet/001 **+5.79 pp**，IFNet/AlexMI **+5.06 pp**，EEGNet/004 **+5.63 pp**，IFNet/004 **+1.40 pp**），却导致大模型 `CBraMod` 暴跌（001 **−9.53 pp**，004 **−7.10 pp**），而 `MIRepNet`（+0.07 pp）和 `NeuroGPT`（+0.12/+1.93 pp）变化温和。
2. 离线试次对齐诊断（45 组 CE + 5 组 CAM-CE）显示：43/45 组存在**被试级能力反转**，试次分歧率均值 34.66%，Trial-Oracle 上界高出单模型最佳均值 **+14.12 pp**；即使小模型经 CAM-CE 提升后，`Big(CE)` 与 `Small(CAM-CE)` 仍保留 **20%–29%** 分歧与 **+9.2 ~ +13.8 pp** 互补空间。
3. 但既有 `CBraMod` CE 参考带有 `historical_legacy_rng` 标记，且既有 `predictions.npz` 仅存硬预测类别，缺少 `logits` 与逐时间窗 CAM 轨迹 $M(t)$，无法直接计算 ECE 与时间一致性。

## 2. 可证伪机制假说

- **H1（CBraMod 空间破坏假说）**：`CBraMod` 在当前 `TemporalCAM` 下崩盘不是因为时间平均监督本身有害，而是因为 `collab/temporal_cam.py` 对 `CBraMod` 末层 `[B, C_elec, 4, 200]` 执行了 `value.mean(1)`，把尚未融合的电极轴（如 C3/C4）平均抹平，破坏了运动想象左右手对侧/同侧偏侧化特征，并反向污染主干。
- **H2（小模型时间平移不变正则假说）**：`IFNet`/`EEGNet` 在少样本下从 `CAM-CE` 获益，来自时间平均线性读出（等价于 GAP-Linear）抑制了 Flatten 分类头对试次内起止时间抖动的过拟合，而非“多加一个分类头”或“2× CE 损失尺度”。
- **与大小模型协同的关系**：本阶段刻意剥离同伴交互，先确立**单模型时空归纳偏置的非对称性**与**无空间破坏的逐时间窗类证据 $M(t)$**；绝不把单模型 CAM 增益冒充为协同增益。

## 3. 具体算子、特征位置与损失

全部条件使用统一的 `configs/protocols/fewshot_fixed.yaml`（`model_isolated_streams_v1`，独立模型/辅助头初始化与 dropout 流，宽带源，30% 校准 / 70% 测试，100 epoch，种子 666/667/668，固定末轮评估）。每组内锁定完全一致的优化器、学习率、weight decay、batch size 与调度器：

| 假说 / 范围 | 条件 | 辅助头算子与张量流 | 损失 |
| :--- | :--- | :--- | :--- |
| H1: `CBraMod` (`001`, `004`) | `ce_matched` | 无 | `main_CE` |
| H1: `CBraMod` (`001`, `004`) | `cam_spatial_mean` | `backbone [B,C,4,200] -> mean(1) -> [B,200,4] -> Conv1d(200,K,1) -> mean(-1)` | `main_CE + aux_CE` |
| H1: `CBraMod` (`001`, `004`) | `cam_spatial_preserve` | `backbone [B,C,4,200] -> permute(0,1,3,2).reshape(B,C*200,4) -> Conv1d(C*200,K,1) -> mean(-1)` | `main_CE + aux_CE` |
| H2: `IFNet` (`001`,`004`,`AlexMI`) & `EEGNet` (`004`) | `ce_matched` | 无 | `main_CE` |
| H2: 同上 | `dual_flatten_ce` | 与主头同位置的 Flatten 线性辅助头（无时间平均）：`IFNet stem [B,64,8] -> flatten(512) -> Linear(512,K)`；`EEGNet pooling3 [B,16,1,31] -> flatten(496) -> Linear(496,K)` | `main_CE + aux_CE` |
| H2: 同上 | `cam_ce` | `Conv1d(D,K,1) -> mean(-1)`（与既有 `TemporalCAM` 一致） | `main_CE + aux_CE` |
| 阶段 2 参考: `NeuroGPT` (`004`,`AlexMI`) & `MIRepNet` (`004`) | `ce_matched`, `cam_ce` | 导出匹配新协议的 `logits` 与逐时间窗 `cam_maps` | `main_CE` / `main_CE + aux_CE` |

所有带辅助头的条件同时记录：**主头推理**、**辅助头单独推理**以及**双头 logits 均值**的 Accuracy / Balanced Accuracy，并在外部产物 `predictions.npz` 保存 `uids, y, main_logits, aux_logits, cam_maps`。

## 4. 预期可测效应与证伪标准

- **H1 成立标准**：在 `001` 与 `004` 上，`CBraMod` 的 `cam_spatial_preserve` 相对 `cam_spatial_mean` 显著恢复（主头 Accuracy 恢复 ≥ +4 pp，且相对 `ce_matched` 不再出现严重崩盘，即 `cam_spatial_preserve - ce_matched >= -1.0 pp`）。若 `cam_spatial_preserve` 仍崩盘超过 −3 pp，则证伪 H1。
- **H2 成立标准**：在 `IFNet/001`、`IFNet/AlexMI`、`EEGNet/004` 上，`cam_ce` 相对 `dual_flatten_ce` 保持明显正向增益（均值 ≥ +1.5 pp），说明增益来自时间平均不变性而非双头/2× 损失尺度。若 `dual_flatten_ce` 几乎追平 `cam_ce`（差距 < 0.5 pp），则证伪“时间平均特异性”假说。

## 5. 最小对照与排除的替代解释

- 通过 `ce_matched` 排除历史随机流差异（`historical_legacy_rng`）。
- 通过 `dual_flatten_ce` 排除额外分类头、参数量增加与 2× CE 损失尺度。
- 通过同点比较 `cam_spatial_mean` vs `cam_spatial_preserve` 精确隔离“跨电极平均”单一变量。
- 通过分别报告 `main_head` 与 `aux_head` 推理精度，区分“辅助正则改善主干”与“GAP 读出头本身更优”。

## 6. 算力预算与产物位置

- 阶段 1A 共 **633 个单模型 100-epoch 训练单元**（H1: 162；H2: 315；阶段 2 大模型参考: 156），另含 9 组关键条件 2-epoch 冒烟预检。单进程 1 CPU 线程、DataLoader workers=0，共享 GPU 调度锁（最多 8 并发、总上限 10、8 GiB 空闲显存守卫）。
- 外部产物：`/data1/llx/BigSmallcollab/results/bidir/cam_mechanism_stage1_v1/`
- 报告目录：`results/cam_mechanism_stage1_v1/`
- 配置文件：`configs/experiments/cam_mechanism_stage1_v1.yaml`
