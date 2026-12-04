# Multi-Block Temporal Attention Transfer (MBTA) 设计与机制方案

## 1. 可复核的既有问题（来自本仓库已有 AT 诊断与架构核查）

在当前仓库的 `collab/attention_transfer_all.py`、`collab/cross_domain_features.py` 以及 `results/standalone_ce_modules_100_v1/机制诊断_校准训练批次.csv`（校准训练批次诊断）中，现有三层双向激活能量 AT 存在四类明确问题：

1. **跨架构深度硬匹配不成立**：CBraMod（12 层 Transformer）、MIRepNet（6 层）、NeuroGPT（6 层）与浅层 CNN（IFNet 仅 1 层 Stem）强行做浅/中/深一对一对齐，缺乏共同语义深度。
2. **通道轴跨模型不可通用**：MIRepNet（`embedding.conv2`）与 NeuroGPT（`patch_embedding.shallownet`）在进入 Transformer block 之前已将电极轴压为 1；IFNet 第一层 `stem.sconv` 也消除了物理电极轴。只有**时间轴**在全部三个大模型（CBraMod / MIRepNet / NeuroGPT）的多 block 输出与全部三个小模型（IFNet / EEGNet / ADFCNN）的隐藏层中共同存在且物理语义一致（完整 4 s 试次）。
3. **平方激活能量的一阶失真与低试次特异性**：
   - IFNet 的 `stem.power` 输出为对数功率（可为负值），现有 AT 取 `x.square().mean(1)` 会把极小功率的负对数平方成巨大正能量。
   - 已有校准批次诊断显示，在 `NeuroGPT–IFNet`（BNCI2014004 / AlexMI）上，真实 AT 损失与打乱试次（`sample_shuffled_AT`）及时间平移（`time_shifted_AT`）损失几乎接近（例如 004 epoch 100 为 `0.0431` vs `0.0471` / `0.0433`）。
4. **双向特征拉扯干扰大模型**：当大模型训练后期 CE 接近 0 时，现有双向 AT 在 CBraMod 侧出现超过主 CE 梯度百倍的辅助梯度比（`auxiliary_to_main_ratio > 100`）。

## 2. 可证伪的机制假设与同伴必要性

- **假设**：预训练大模型的多个中深层 Transformer block 聚合了跨时间上下文语义；从中提取**跨 block 聚合的时间自注意力关系矩阵**（描述试次内不同时间窗之间的相对结构关联，而非绝对幅值能量），并在单向（Teacher → Student，教师端 detach）下约束小模型末层时间表征的几何结构，可帮助依赖展平时间特征的小模型在少样本（30% 校准集）下学习更具试次特异性和判别性的时间动态关系。
- **为什么需要大模型参与**：若该增益来自大模型跨 block 聚合的动态时间关系先验，则（a）正常试次配对必须显著优于**试次打乱目标（shuffled-target）**或**时间平移目标（time-shifted）**对照；（b）在 `affinity_kl`（零新增参数）模式下，小模型架构与推理计算完全不变，所有相对匹配 CE 的差异只能来自大模型迁移信号。

## 3. 具体算子、特征位置、张量流与损失公式

### 3.1 大模型多 block 特征提取与跨层聚合

默认选取各教师中深层 Transformer block 输出（均严格位于 Transformer block 之后，不含 `patch_embedding`）：

- **CBraMod**：`backbone.encoder.layers.{3, 5, 7, 9, 11}`，每层 `[B, C, 4, 200]` → 规范化为 `[B, C, 4, 200]`（保留全部 `C` 个通道逐通道计算时间亲和矩阵后再跨通道平均，避免正负极性通道在平均时互相抵消）。
- **MIRepNet**：`transformer.{1, 3, 5}`，每层 `[B, 61, 128]` → 规范化为 `[B, 1, 61, 128]`。
- **NeuroGPT**：`encoder.transformer.{1, 3, 5}`，每层 `[B*2, 27, 40]` 重组为完整 4 s 序列 `[B, 1, 54, 40]`。

设目标公共时间步数为 $M = \min(T_{\text{big}}, T_{\text{small}})$（不进行上采样：CBraMod 配对为 $M=4$；MIRepNet/NeuroGPT 配 IFNet 为 $M=8$，配 EEGNet 为 $M=31$，配 ADFCNN 为双分支对齐后的 $M=\min(W_1, W_2)$）。

对每个选定 block $l \in \{1,\dots,L\}$：
1. 沿时间轴自适应平均池化至 $M$：$Z^{(l)} = \mathrm{Pool}_T(X^{(l)}, M) \in \mathbb{R}^{B \times S \times M \times D}$。
2. 可选时间去均值（默认 `center_time=True`，消除 Transformer 各向异性导致的常数偏置，提取相对试次均值的 ERD/ERS 动态变化）：
   $$\tilde{Z}^{(l)}_{b,s,t} = Z^{(l)}_{b,s,t} - \frac{1}{M}\sum_{m=1}^M Z^{(l)}_{b,s,m}$$
3. 沿特征维 $D$ 做 L2 归一化得 $\hat{Z}^{(l)}$，计算每层的时间余弦亲和矩阵并跨空间轴 $S$ 平均：
   $$S^{(l)} = \frac{1}{S}\sum_{s=1}^S \hat{Z}^{(l)}_{:,s} \big(\hat{Z}^{(l)}_{:,s}\big)^\top \in [-1, 1]^{B \times M \times M}$$
4. 跨多个 block 加权聚合（默认等权 $w_l = 1/L$，支持 `linear_deep`）：$\bar{S}^T = \sum_{l=1}^L w_l S^{(l)}$。
5. 屏蔽恒为 1 的自相关主对角线（$i=j$），对每一行做带温度 $\tau$ 的 softmax，得到**多 block 时间注意力矩阵** $A^T \in \mathbb{R}^{B \times M \times M}$：
   $$A^T_{b,i,j} = \frac{\exp(\bar{S}^T_{b,i,j} / \tau)}{\sum_{k \neq i} \exp(\bar{S}^T_{b,i,k} / \tau)} \quad (j \neq i), \qquad A^T_{b,i,i} = 0$$

### 3.2 小模型学习方式（文献对应与三种实现模式）

学生时间特征位置：
- **IFNet**：`stem.power`（`[B, 64, 8]` → `[B, 1, 8, 64]`，余弦亲和不受对数功率负号反转影响；亦可配置 `stem.interFre`）。
- **EEGNet**：`pooling3`（`[B, 16, 1, 31]` → `[B, 1, 31, 16]`）。
- **ADFCNN**：将 `backbone` 沿时间维拼接的双分支按 `spatial_1` / `spatial_2` 长度切分、池化到统一时间长度后沿特征维拼接为 `[B, 1, T, 16]`，确保整条 0–4 s 时间坐标严格对齐。

实现三种与已有文献对应的学习模式（通过 `student_mode` 切换，便于在固定协议下直接消融）：

1. **`affinity_kl`（默认，零新增参数、零推理开销）**
   - 借鉴 **Feature Affinity KD**（Li et al.）、**SPKD**（Tung & Mori, ICCV 2019）、**MiniLM Value-Relation**（Wang et al., NeurIPS 2020）与 **CWD**（Shu et al., CVPR 2021）。
   - 直接对学生末层时间特征按完全相同的去均值 + L2 归一化 + 去对角线行 softmax 构造 $A^S \in \mathbb{R}^{B \times M \times M}$，最小化行级 KL 散度（教师 detach）：
     $$\mathcal{L}_{\text{MBTA}} = \frac{\tau^2}{B \cdot M} \sum_{b=1}^B \sum_{i=1}^M \sum_{j \neq i} A^T_{b,i,j} \big(\log A^T_{b,i,j} - \log A^S_{b,i,j}\big)$$
2. **`proj_qk_kl`（仅训练期轻量 Q/K 投影头，推理零开销）**
   - 借鉴 **MiniLM** 与跨架构注意力蒸馏，对学生时间特征加两个轻量线性映射 $W_Q, W_K \in \mathbb{R}^{D_s \times d_k}$ 构造 $S^S = \hat{Q}\hat{K}^\top$（独立 RNG 初始化，不消耗主模型随机流），推理时丢弃。
3. **`explicit_attn`（小模型显式轻量残差时间自注意力，推理保留）**
   - 在学生时间特征处加入零初始化门控残差 $\tilde{H} = H + \gamma \cdot (A^S (H W_V))$（$\gamma_0 = 0$，保证初始前向与 CE 严格一致），其注意力矩阵 $A^S$ 直接受 $A^T$ 监督。*若采用此模式，必须补充无教师同结构对照（`weight=0`）以剥离单模型结构增益。*

另提供 `attention_type="saliency_1d"`（跨 block 聚合的 1D 时间显著性分布 $a^T \in \mathbb{R}^{B \times M}$），用于直接检验 2D 关系矩阵相对 1D 能量分布的增量价值。

## 4. 预期可测信号与反驳条件

- **机制诊断（校准训练批次）**：
  - `sample_shuffled_loss > real_loss` 且 `time_shifted_loss > real_loss`（证明学到的是试次相关、时间坐标敏感的动态结构，而非静态位置偏置）。
  - `off_diag_cosine_corr` 随训练稳步上升，且学生侧辅助梯度范数与主 CE 梯度维持合理比例（无梯度爆炸或方向剧烈对抗）。
- **反驳条件**：
  - 若 `real_loss` 与 `sample_shuffled_loss` / `time_shifted_loss` 持续无显著区分，说明目标缺乏试次/时间特异性；
  - 若对齐损失下降但固定协议下独立分类 Accuracy / BA 相对匹配 CE 无正配对增益或出现负迁移，则不保留该模块。

## 5. 最小对照与保留/移除判据

- **基线对照**：复用当前冻结 CE 队列（`configs/experiments/fewshot_ce_fixed.yaml` + `ce_rng_replay`）与正在运行的单模块 `at_only` 结果；不重跑 CE，不修改已冻结文件。
- **机制对照**：
  1. `CE + MBTA (affinity_kl, T->S)` vs `CE` vs `CE + AT (现有三层能量 AT)`；
  2. 必要时补 **试次打乱目标训练（shuffled-target MBTA）** 对照，检验性能变化是否真正依赖逐试次对应关系；
  3. 若测试 `explicit_attn`，必须同步跑 `explicit_attn (weight=0, no teacher)` 单模型结构对照。
- **判据**：先在 5 个标准少样本配对（与 `standalone_ce_ablation` 相同）的 3-seed（666/667/668）30/70 协议下评估；报告学生独立推理的 Accuracy 与 Balanced Accuracy、被试配对差及 95% CI。只有相对匹配 CE 有稳定正配对增益且校准诊断支持试次/时间特异性时，才考虑保留或与 DML 组合。
