# WCC-P 使用与方法

WCC-P 在逐窗类别蒸馏中引入训练集 CSP 的正确类别响应。统一入口为 `wcc_p`，适用于五项运动想象任务和九个教师学生配对。参数由 `configs/final/wcc_p.yaml` 的各配对条目提供，独立保存原生模型和方法参数。历史研究快照与统一入口的结果须分别标识。

## 使用

在远端仓库根目录和项目 Python 环境中执行。以下命令只检查配置，不训练。

```bash
python -B -m experiments list --method wcc_p --dataset BNCI2014001-4
python -B -m experiments plan --method wcc_p --dataset BNCI2014001-4 --key neurogpt_eegnet --subject 1 --seed 666
python -B -m experiments plan --method wcc_p --dataset BNCI2014001-4 --key neurogpt_eegnet --subject 1 --seed 666 --params-only
```

运行前核对 plan 的数据源、划分、配对和参数。训练须获得实验授权，并按仓库约定在命名 tmux 中启动。下例仅展示命令形式，使用新的运行编号，日志写入外部目录。

```bash
mkdir -p /data1/llx/BigSmallcollab/logs
run=wcc_p_$(date +%Y%m%d_%H%M%S)
log=/data1/llx/BigSmallcollab/logs/$run.log
tmux new-session -d -s "$run" "cd /home/lixinli/BigSmallCollab && set -C && /home/lixinli/anaconda3/envs/labram/bin/python -B -u -m experiments train --method wcc_p --dataset BNCI2014001-4 --key neurogpt_eegnet --subject 1 --seed 666 --run-id $run --confirm-train > '$log' 2>&1"
```

## 数据与训练

- 五项任务为 BNCI2014001（二分类）、BNCI2014001-4（四分类）、BNCI2014004、BNCI2015001 和 AlexMI。BNCI 的三个物理来源目录分别位于 `/data1/llx/<数据集>/wide_fre_band/`，001 四分类共享 001 来源。AlexMI 使用 `/data1/llx/AlexMI/wide_fre_band/`。训练缓存和模型产物在 `/data1/llx/BigSmallcollab/`，仓库 `results/` 保存报告。
- 使用数据源中的选定会话。001 为 `0train`，004 为 `session_3`，5001 为 `session_A`，AlexMI 为 `0`。统一到 250 Hz、4 秒输入。AlexMI 取重采样后前 3 秒并重复首 1 秒补足。
- 教师为 MIRepNet、CBraMod、NeuroGPT，学生为 IFNet、EEGNet、ADFCNN，逐一配对。按被试将 30% 试次分层用于校准训练，70% 用于外测，随机种子为 666、667、668。模型输入沿用配对的原生预处理和整段试次，教师和学生的类别响应自适应池化到四个位置。CSP 在规范化的 4 秒波形上直接划分四个 1 秒窗。网络末层的四个池化位置依据各模型特征长度划分，与原始波形窗的感受野不完全相同。外测不参与拟合或选参。
- 在校准训练数据内以种子进行分层三折。每折仅用另外两折拟合 8–13 Hz 和 13–30 Hz 的 CSP、标准化与收缩 LDA，在留出折取得每个试次各窗的真实类别概率。多分类使用一对其余类别的 CSP，LDA 使用等类别先验。该概率是训练监督，不用于推理。
- 教师原生分类器和主干用标签 CE 更新。探针读取已分离的教师特征，以标签 CE 独立更新，梯度不回传教师主干。教师阶段逐轮产生四窗类别目标。学生阶段读取对应轮次的目标，教师及探针不参与学生反向传播。
- 学生原生头使用标签 CE。辅助头产生四窗类别分数，窗口 KL 以温度 4 计算并乘温度平方。教师窗置信度来自类别熵，结合教师预测正确性分配权重。权重分两步计算，具体如下。权重及教师目标不接收梯度。
- 学生损失为原生 CE 加加权 KL，KL 梯度更新学生主干及辅助头，无额外辅助 CE。原生教师与学生各训练 100 轮。迁移权重上限 0.5，前 5 轮为零，第 6 至 10 轮线性递增至上限。教师探针和学生辅助头的初始学习率按 `max(1, 40 / 校准训练试次数)` 缩放，辅助头还乘以配对的 `head_lr_mult`。具体原生优化器、学习率、批量和头参数以配对条目与 plan 为准。主辅头各取原始分数，以 0.5 等权融合。可折叠的线性读出合并到原生分类器，ADFCNN 使用分支对齐折叠。训练后核对折叠与线性融合的分数和预测类别一致性。ADFCNN 保留原生 log-softmax，融合比较时也对融合分数执行 log-softmax。融合不使用外测统计量。

### 窗权重

对每个试次的四个窗，令 `g = 1 - H(p)/log(C)`，其中 `p` 是教师窗分数的未加温类别概率，`C` 为类别数。教师预测正确时 `a=1`，否则为 0。第一步将 `g × (1+a)` 按试次归一，使总和保持为原来的 `sum(g)`，得到 `c`。

第二步令 `r = max(0, (p_csp - 1/C) / (1 - 1/C))`，其中 `p_csp` 是三折留出预测的真实类别概率。在正确窗内，以 `g × (1+2r)` 的比例重新分配第一步的正确窗权重总和。错误窗保留 `c` 的权重。零权重情况按零处理。温度 4 仅用于逐窗教师和学生类别分数的 softmax 与 log-softmax，KL 乘温度平方。逐窗 KL 按新权重求和，除以整个批次原始 `g` 的总和并加数值保护项。代码还检查正确窗、错误窗和总权重的数值守恒。

## 对照与评价

| 入口 | 用途 |
|---|---|
| `student_ce` | 学生原生标签监督基线 |
| `kd_offline` | 冻结微调教师，整段预测单向蒸馏 |
| `wcc` | 无 CSP 的逐窗蒸馏，原始主辅分数等权融合 |
| `wcc_p` | 在逐窗权重中加入 CSP 正确窗重分配 |
| `teacher_ft` | 教师独立微调参考 |
| `csp_transfer` | 旧 CSP 迁移方法，独立参数与历史分组，不能替代 WCC-P |

普通 WCC 与 P 的原生训练参数、随机流、探针和读出应逐项核对，不能仅凭名称把已有结果视作严格消融。主指标为外测准确率，先按被试等权汇总各种子，再对种子等权汇总。比较时核对完整被试与种子、同一划分和实际配方，并报告配对被试差值与稳定性。校准集内部验证单独报告，用于选参和检查机制，不能当作外测。四窗权重守恒与折叠一致性属于实现检查，不能代替外测收益证据。

## 代码与检查

- `collab/wcc_p.py` 实现 CSP 三折预测与逐窗损失。统一运行编排位于 `experiments/wcc_p.py`，配置解析和身份检查由 `experiments/registry.py` 与 `experiments/runtime.py` 负责。
- `configs/final/wcc_p.yaml` 保存各配对参数，`configs/wcc_p_recipes.csv` 记录配方来源。来源列指向外部 WCC 定稿清单，强度来源列指向历史 CSP 强度实现。参数变更须核对来源和摘要。
- 在项目 Python 环境运行 `python -B -m experiments check` 检查全库配置。单条配置用上文的 `plan` 检查。数值测试需要项目的 NumPy、SciPy、scikit-learn 和 PyTorch 环境，可运行 `python -B -m unittest discover -s tests -p 'test_wcc_p.py'`。这些检查不启动训练。
- 训练另需 CUDA、对应预训练权重、数据源及可写的外部产物目录。用相同环境、代码和已核验配方，核对运行计划与保存的来源、划分及运行记录。

## 研究记录

`/data1/llx/BigSmallcollab/migrations/wcc_p_global_inner_v1/` 保存校准集内调参快照，`wcc_p_loso_v1/` 保存五项任务的 LOSO 数据准备，`wcc_loso_p001_v1/` 是仅 MI-001 的试点。它们各自有独立的代码和记录，不能混作统一入口的全量外测成绩。历史消融组需查对应快照脚本与原始记录。旧实验说明见 [历史文档索引](history/README.md)。
