> 当前 few-shot 配置与入口请看 [EXPERIMENTS.md](EXPERIMENTS.md)。旧实验入口已移至 [归档](archive/legacy_20261219/README.md)，下方保留历史项目说明。

# BigSmallCollab — 大小模型协同框架 (MI-BCI)

维护运动想象解码中的 **大模型实现 (MIRepNet / CBraMod / LaBraM / CodeBrain)**、
**小模型实现 (IFNet / EEGNet / ADFCNN)** 和协同实验工具。

CodeBrain 的独立复现已完成，但在当前被试内 few-shot 协议下接近机会水平；按项目当前决定，它不纳入活动协同 baseline 或 teacher 集合。实现和结果作为负结果记录保留，见 [CodeBrain 复现与结果记录](docs/codebrain_reproduction.md)。

## 核心思想：缓存产物 Hub（解耦不兼容的 conda 环境）

每个模型依赖各异（MIRepNet 的 numpy/mne pin vs LaBraM 的 timm0.4.12），无法共处一个
环境。所以：

1. **每个模型在自己的 env 里 finetune**，对每个 `(dataset, subject, seed, split)`
   导出标准化产物 `{logits, feats, y}`（`/data1/llx/BigSmallcollab/cache/artifacts/`）。
2. **Hub 消费产物**做协同（任意 env，纯数组）：
   - **离线 KD + 特征对齐** — student 对着**冻结的缓存 teacher** feats/logits 训练，
     大模型无需在线。（测试时集成/融合线已归档，见 git tag `pre-consolidation`。）

**关键不变量**：同一 `(dataset, subject, seed, split)` 下所有模型样本顺序一致
（由 `data/split.py` 统一切分保证），否则按行对齐的集成/蒸馏会错位 —
`artifacts.load_aligned` 会用存储的 `y` 校验。

## 目录

```
data/      一处管数据: eeg_dataset(加载) · split(规范切分) · preproc(EA/通道padding/滤波) · channels(montage)
models/    一模型一文件夹(网络定义 + 适配器 co-located):
           base(ModelAdapter 契约 + 小模型基类 + registry)
           ifnet/ · eegnet/ · adfcnn/ · mirepnet/(mlm+lora/mmd) · cbramod/(criss-cross + adapter) · labram/(+optim_factory/montage) · codebrain/(EEGSSM + adapter)
           每个文件夹 = <net>.py + adapter.py;加模型 = 加一个文件夹
collab/    distill(离线KD+特征对齐) · bidirectional/mutual/bdeeg(双向线) · seed(统一播种) · artifacts(跨环境产物 hub)
eval/      stats(subject级配对 Wilcoxon+Holm+bootstrap CI,acc%优先) · metrics(acc/kappa/per_class)
experiments/ 实验入口: finetune/ · distill/ · fusion/ · bidir/ · mask/ drivers
config.py  数据/模型 yaml 加载 + 权重解析(weight_path)
scripts/   自检工具: check/(smoke/verify)
configs/   datasets/*.yaml(数据事实+统一split) · models/*.yaml(结构+finetune超参) · experiments/*.yaml(distill/fusion实验配方)
envs/      各模型 conda 环境说明
```

**完全自包含(2026-07-25):** 所有模型**代码**都 vendored 进框架,不再引用任何外部仓
(`sys.path.add_repo` 已全部移除):
- 数据层 `data/`(`eeg_dataset` `EEGDataset` / `preproc` EA+通道padding+滤波 / `channels` / `split`)
  与小模型(`models/{ifnet,eegnet,adfcnn}`)—— 逐位一致,见 `scripts/verify_foundation.py`。
- 大模型 **backbone** 与**微调代码**都在各自的 `models/<name>/` 里 —— `mirepnet`(`mlm` + PEFT
  `lora`/`mmd`)、`cbramod`(criss-cross transformer)、`labram`(`modeling_finetune` + `optim_factory`
  逐层 LR 衰减 + `montage`)、`codebrain`(作者公开 EEGSSM 源码子集 + 适配器)。三个既有大模型 build+forward 见 `scripts/verify_backbones.py`。
- 预训练**权重**(非代码)真文件统一存放在 `/data1/llx/pre_weight/`(稳定数据盘,
  与上游仓解耦——删掉 ~/MIRepNet 等不受影响)，
  由 `config.weight_path()` 解析,可用 `MIREPNET_WEIGHT` / `CBRAMOD_WEIGHT` /
  `LABRAM_WEIGHT` 环境变量覆盖(如指向新微调的 checkpoint)。CodeBrain 权重和实验模型已获准清理，
  当前不提供其权重；重新开展该模型实验时可用 `CODEBRAIN_WEIGHT` 指定外部文件。输入适配、官方权重版本和复现实验命令见
  [CodeBrain 复现与结果记录](docs/codebrain_reproduction.md)。

**存储位置：** 共享数据集独立存放在 `/data1/llx/<数据集名称>/`；本项目训练产物放在 `/data1/llx/BigSmallcollab/`；供查看的 Excel、CSV 和 JSON 汇总报告放在项目真实的 `results/` 目录。

| 内容 | 路径 |
|---|---|
| 共享数据集 | `/data1/llx/BNCI2014001/`、`BNCI2014004/`、`BNCI2015001/`、`AlexMI/` |
| 新 14001 全场次宽带 NPY | `/data1/llx/BNCI2014001/broadband_0p1_75hz/` |
| 项目模型输入、Hub 产物、教师目标缓存 | `/data1/llx/BigSmallcollab/cache/` |
| 逐折训练产物、预测和 checkpoint | `/data1/llx/BigSmallcollab/results/` |
| Excel、CSV 和 JSON 汇总报告 | `/home/lixinli/BigSmallCollab/results/` |
| 有独立用途的项目权重 | `/data1/llx/BigSmallcollab/weights/` |
| 现有 MIRepNet／CBraMod／LaBraM 预训练权重 | `/data1/llx/pre_weight/` |
| Git LFS 本地对象 | `/data1/llx/BigSmallcollab/git_lfs/` |

完整目录规则见 [共享数据集与项目文件存储](docs/storage_layout.md)。
本轮清理范围及保留规则见 [目录整理方案](docs/storage_cleanup_plan.md)。CodeBrain
历史成绩与文本记录归档在 `results/archive/codebrain/`；当前新数据源的教师、
学生、feature 投影层和目标缓存保留，供后续蒸馏复用。完成的 001 教师实验
用轻量 `completed_state.pt` 保存来源与终态 RNG，不再长期保留优化器续训文件。

`experiments/storage.py` 将历史 `results/...`、`data_cache/...`、`weights/...` 路径映射到上述目录；
训练写入接口拒绝把数据或模型保存进项目工作树。汇总报告使用独立的
`REPORTS_ROOT` 和 `require_report_output()`，直接写入本地 `results/`，不经过历史产物路径映射。

各大模型仍需在**自己的 conda 环境**里跑(依赖不兼容:MIRepNet 的 numpy/mne pin vs LaBraM 的
timm0.4.12 vs CBraMod 的 einops);框架靠 artifact hub 解耦——见下。

## 适配器契约 (`models/base.py`)

每个模型用一个 `ModelAdapter` 包装，对外统一：
- `preprocess(X_raw (N,C,1000)@250Hz) -> 模型输入`（各自拥有预处理）
- `build(num_classes) -> nn.Module`（含加载预训练）
- `forward(model, x) -> (feat[B,D], logits[B,C])`
- `finetune` / `infer` / `export` 由基类提供。

各模型预处理差异：MIRepNet → EA + 45ch pad；CBraMod → **EA + 45ch pad + 250→200Hz**（最终版，见 PROGRESS 07-01 终表）；
LaBraM → 250→200Hz resample + patchify `(ch,4,200)`（另需 `input_chans` 通道映射）；小模型 → 原样。

## 用法

```bash
# 1) 各模型在自己 env 里 finetune + 导出产物（train+test 两个 split）
conda run -n mirepnet python experiments/finetune/finetune.py --protocol fewshot --model ifnet    --dataset BNCI2014004
conda run -n mirepnet python experiments/finetune/finetune.py --protocol fewshot --model mirepnet --dataset BNCI2014004
conda run -n cbramod  python experiments/finetune/finetune.py --protocol fewshot --model cbramod  --dataset BNCI2014004 --gpu 1
conda run -n labram   python experiments/finetune/finetune.py --protocol fewshot --model labram   --dataset BNCI2014004 --gpu 1

# 2) 离线蒸馏（在 student env 里运行；teacher 产物须已导出）
conda run -n mirepnet python experiments/distill/run_distill.py \
    --config configs/experiments/distill_kd.yaml --gpu 1

# 3) artifact 融合（当前统一版）
conda run -n mirepnet python experiments/fusion/run_fusion.py \
    --config configs/experiments/fusion_concat_mlp.yaml --gpu 1
```

数据集配置只记录数据事实、seeds 和统一 split；模型在不同数据集/协议上的微调超参
写在 `configs/models/<model>.yaml` 的 `finetune.<dataset>.<protocol>` 下。源数据在
`/data1/llx/<DATASET>/`。`val_split` 是**测试**比例（0.3 = 70%校准/30%测试）。

CodeBrain 保留专用审计 runner `experiments/finetune/run_codebrain.py` 以便复现；当前不属于活动协同 baseline 或 teacher。已完成的三 seed 结果和负结果结论见 [CodeBrain 结果报告](docs/codebrain_results.md)。

## KD 手动调参与并行队列

### 直接运行单组实验

在项目根目录和 `mirepnet` 环境中执行；一条命令选择一个数据集、一个教师、一个学生，
参数直接写在命令后面。下面以 BNCI2014004、CBraMod → IFNet 为例：

```bash
conda activate mirepnet
cd /home/lixinli/BigSmallCollab

python -B -m experiments.distill.run_distill \
  --dataset BNCI2014004 \
  --teacher cbramod \
  --student ifnet \
  --protocol loso \
  --seeds 666 667 668 \
  --methods kd \
  --epochs 50 \
  --lr 0.001 \
  --weight_decay 0.0001 \
  --batch_size 16 \
  --lam_kd 0.25 \
  --temperature 1.0 \
  --gpu 0 \
  --fail_fast
```

- 直接修改 `--epochs`、`--lr`、`--weight_decay`、`--batch_size`、`--lam_kd` 和
  `--temperature` 的数值来指定候选参数；前四项描述学生训练，`--methods kd` 只运行普通 KD。
- 数据集可选 `BNCI2014004`、`BNCI2014001`、`BNCI2014001-4`、`BNCI2015001`、`AlexMI`；
  教师使用 `mirepnet` 或 `cbramod`，学生使用 `ifnet`、`eegnet` 或 `adfcnn`。
- `--gpu 0` 表示 GPU 编号，运行前按实际可用资源修改。当前入口在一次调用内顺序执行各 seed 和被试。
- **CSV 和 log 自动生成，无须填写 `--out_csv` 或 `--log_file`**：CSV 位于
  `results/loso/distill/`，日志位于 `results/loso/distill/logs/`，以运行时间和 PID 区分各次运行。
  CSV 名还包含数据集、教师和学生；选择多个配对时，每个配对分别输出。
- LOSO 默认使用 `/data1/llx/BigSmallcollab/cache/artifact-loso/`；教师 seed 默认与学生 seed 一致。
  教师目标缓存通过校验后复用，缺失或不匹配时默认自动准备并在日志中记录。
- 上述示例使用逐参数入口，显式给出的参数直接生效。源训练集验证的调参方案尚待确定；
  当前命令输出的是留出被试的 LOSO 测试结果，不能用该测试分数选择参数。
  `--val_split` 在此入口仅用于 few-shot，不能为 LOSO 增加源侧验证划分。

### 队列实验：日常操作

一个任务包含**一个数据集、一个教师、一个学生、一组手动参数及指定 seeds 的完整 LOSO**。
不同任务可以分配到不同 GPU 同时训练；同一任务内的 seed 和折顺序执行。

本机已建立 tmux 会话 **`kd-parallel-queue`**，启动配置为 GPU **0–9**、每卡一个任务、
每 15 秒检查一次空卡。此前剩余的 19 组普通 KD 已登记，来源清单在
`results/loso/distill/queue/continuation_manifest.json`。日常提交任务只需普通终端；
调度器当前是否存活以 `status` 为准。

#### 1. 进入环境并查看队列

```bash
conda activate mirepnet
cd /home/lixinli/BigSmallCollab
python -B -m experiments.distill.queue status
```

**`manager=running` 表示调度器正在工作。**已派发的任务会显示 `starting` / `running` 和 GPU 编号；
`pending` 表示等待分配。全部卡被占用时，调度器保持运行、任务继续等待。

#### 2. 提交自己选择的参数

下面提交 BNCI2014004、CbraMod → IFnet、三个 seed 的普通 KD，参数直接写在命令后面：

```bash
python -B -m experiments.distill.run_distill \
  --enqueue \
  --dataset BNCI2014004 \
  --teacher cbramod \
  --student ifnet \
  --protocol loso \
  --seeds 666 667 668 \
  --methods kd \
  --epochs 50 \
  --lr 0.001 \
  --weight_decay 0.0001 \
  --batch_size 16 \
  --lam_kd 0.25 \
  --temperature 1.0
```

提交后终端显示任务 ID 并返回。继续比较另一组参数时，复制整条命令，修改希望比较的数值再提交。
无需另开 tmux，也无需指定 GPU、输出 CSV 或 log。相同配置重复提交会返回已有任务 ID。

| 选择项 | 命令参数与可选值 |
|---|---|
| 数据集 | `--dataset BNCI2014004`、`BNCI2014001`、`BNCI2014001-4`、`BNCI2015001`、`AlexMI` |
| 教师 | `--teacher mirepnet` 或 `--teacher cbramod`；两者均在 `mirepnet` 环境提交 |
| 学生 | `--student ifnet`、`eegnet` 或 `adfcnn` |
| 学生训练 | `--epochs`、`--lr`、`--weight_decay`、`--batch_size` |
| 普通 KD | `--methods kd`，设置 `--lam_kd`、`--temperature` |
| KD + MMD | 改为 `--methods kd_mmd`，另外指定例如 `--lam_mmd 0.1` |
| 教师正确样本 KD / 纯 MMD | `--methods kd_masked` / `--methods mmd` |
| seed | `--seeds 666 667 668`；只运行一个可写 `--seeds 666` |

当前队列支持 LOSO 的逐参数入口。省略的学生训练参数来自 `configs/models/<student>.yaml`，
数据集设置来自 `configs/datasets/<dataset>.yaml`；`--config` 的 YAML 实验入口尚未接入此队列。
提交时会冻结完整参数，之后修改 YAML 不会改变已登记任务。队列按用户提交的候选运行。

#### 3. 查看进度和训练日志

```bash
python -B -m experiments.distill.queue status
# 每 15 秒刷新；Ctrl-C 只退出查看
watch -n 15 'python -B -m experiments.distill.queue status'
# 查看本机已启动调度器的日志
tail -n 30 -f results/loso/distill/queue/manager.log
```

`folds=5/27` 表示已有 5 折完整保存；9 位被试、3 个 seed、单一方法共 27 折。
状态的含义如下：

| 状态 | 含义 |
|---|---|
| `pending` / `starting` | 等待分配 / 正在启动 |
| `running` | 任务进程运行中，可能正在准备缓存或训练；详情看任务日志 |
| `stopping` / `paused` | 已请求当前折结束后暂停 / 已暂停 |
| `completed` | 本任务所有指定 seed、折和方法都已完成 |
| `failed` / `cancelled` | 需要检查日志并重试 / 用户已取消 |

默认结果目录为 `results/loso/distill/queue/jobs/<任务ID>/`，每个师生配对独立保存：

| 文件 | 内容 |
|---|---|
| `spec.json` | 提交时的完整配置快照和命令 |
| `progress.json` | 已完成折的指标与来源记录，也是续跑依据 |
| `results.csv` | 每完成一折立即更新的结果；未完成任务的 CSV 是部分结果 |
| `attempt_001.log`、`attempt_001.console.log` | 第一次尝试的训练与异常日志；重试依次编号，旧日志保留 |
| `state.json`、`worker.log` | 当前任务状态与 worker 启动信息 |
| `experiment_log_registration.json` | 自动登记状态、实际参数、结果来源及跳过/失败原因 |

查看训练细节时，把下面的 `JOB_ID` 替换为 `status` 显示的实际任务 ID；重试后使用最新编号：

```bash
tail -n 50 -f results/loso/distill/queue/jobs/JOB_ID/attempt_001.console.log
```

`manager.log` 记录派发、等卡等调度信息。

**任务跑完后会自动把实际参数和结果登记到 `docs/exp_log.csv`，提交命令无需增加参数。**
仅登记 seeds 恰为 **666、667、668**、每个 seed 的全部 LOSO 被试都完整且唯一的结果；
先计算每个 seed 的被试平均 Accuracy，再对三个 seed 等权平均，以百分数保留两位小数。
Epoch、lr、Batch、T、λ 等来自该次任务冻结配置和实际逐折记录，之后修改 YAML 不影响登记。

自动登记保留当前表头和用户新增列，按教师、学生、方法及完整参数匹配记录；
不同参数另加一行，之前的 `none` 基线保留。新增列的历史参数无法核验时留空并在登记记录中说明。
已有非空的人工历史记录若缺少完整参数来源，会保留原行并新建带来源记录的实验行。
不完整结果、其它 seed 集合和固定 `none` 基线会说明跳过原因。

`status` 中完成任务的 `exp_log=written` 表示已写入，`unchanged` 表示已登记过，
`skipped` 表示不符合登记条件，`error` 表示登记失败。登记失败保留训练完成状态及结果，
后台登记检查会重试。检查并修复原因后也可手动补登记，任务不需重训：

```bash
python -B -m experiments.distill.queue register JOB_ID
```

队列目录中的 `experiment_log_registry.json` 保存登记来源与参数指纹，
`registration_watcher.log` 记录为既有运行队列接入的后台登记检查。

#### 4. 暂停、恢复、重试和调整顺序

下面的 `JOB_ID` 同样替换为实际任务 ID：

```bash
# 暂停/恢复分发；已运行的任务继续，已暂停的单个任务仍保持暂停
python -B -m experiments.distill.queue pause
python -B -m experiments.distill.queue resume

# 等当前折完整保存后暂停这个任务；看到 paused 后再恢复
python -B -m experiments.distill.queue stop JOB_ID
python -B -m experiments.distill.queue resume JOB_ID

# 修复失败原因后重试，复用已完成折
python -B -m experiments.distill.queue retry JOB_ID

# 将等待中的任务移到最前，或取消它（保留已保存的文件）
python -B -m experiments.distill.queue move JOB_ID
python -B -m experiments.distill.queue cancel JOB_ID
```

恢复时会检查配置和数据来源，复用已完整保存的折；中断时尚未完成的折从头训练。
若训练代码发生改变，应重新提交当前代码下的任务；旧任务的 `retry` 仍会校验原版本。

#### 5. 调度器停止后如何启动

先用 `status` 确认 `manager=stopped`。若 `kd-parallel-queue` 会话仍在，进入原会话：

```bash
tmux attach -t kd-parallel-queue
```

若会话已经不存在，先创建它：

```bash
tmux new -s kd-parallel-queue
```

然后在该会话中执行下面的启动命令。`--gpus` 是允许使用的物理卡号，按需修改；
`--per-gpu 1` 表示每卡同时最多一个队列任务。

```bash
conda activate mirepnet
cd /home/lixinli/BigSmallCollab
mkdir -p results/loso/distill/queue
python -B -m experiments.distill.queue run \
  --gpus 0 1 2 3 4 5 6 7 8 9 \
  --per-gpu 1 \
  --poll-seconds 15 >> results/loso/distill/queue/manager.log 2>&1
```

按 **Ctrl-B，再按 D** 脱离 tmux，调度器继续运行。每个队列只启动一个调度器。
默认仅在卡没有其他计算进程、已用显存不超过 512 MiB、利用率不超过 10% 时启动首个任务；
GPU 查询失败也会等待。多张空闲卡会并行运行不同任务。

在调度器中按 Ctrl-C 会退出调度器，已启动的 worker 继续运行；重启后会识别存活 worker。
机器或 worker 意外退出后，调度器先检查是否还有存活进程，再恢复任务状态；
可恢复的中断任务会重新排队，已完成折保留。
`paused` 任务需 `resume JOB_ID`，`failed` 任务需检查日志后 `retry JOB_ID`。

## 冒烟自检

```bash
# 地基（数据+小模型逐位一致）
conda run -n mirepnet python scripts/verify_foundation.py
# 大模型 backbone（vendored 代码 + 权重 build+forward）
conda run -n mirepnet python scripts/verify_backbones.py --model mirepnet
conda run -n cbramod  python scripts/verify_backbones.py --model cbramod
conda run -n labram   python scripts/verify_backbones.py --model labram
# 适配器端到端
conda run -n mirepnet python scripts/smoke_test.py --models ifnet eegnet adfcnn mirepnet
```

## 实验与工具入口

experiments/ 是正式实验层。Few-shot 方法配置留在 `configs/experiments/`；
LOSO 配置集中在 `configs/experiments/loso/`，按方法族归并：

- 蒸馏：`distill_kd.yaml`，用 `--variants kd kd_masked mmd kd_mmd` 选择 KD、教师正确样本 KD、MMD 或 KD+MMD
- Few-shot-only distill：distill_mi.yaml
- 融合：`fusion.yaml`，用 `--variants concat avg gate` 选择拼接、概率平均或门控

LOSO 蒸馏配置在每个 pair 下共享 `kd` 与 `mmd` 组件参数；融合配置在每个 pair 下分别设置
concat、avg、gate 参数。训练超参也可作为 params/grid 的一部分写入。Distill 会自动附加同训练配置的 student
scratch baseline（可用 include_baseline: false 关闭）；fusion 会自动评估
big_only 和 small_only（可用 include_controls: false 关闭）。

experiments/distill/run_distill.py — YAML 蒸馏入口
- Few-shot 使用 --config configs/experiments/distill_<method>.yaml；LOSO 使用
  --config configs/experiments/loso/distill_kd.yaml，并用 --variants 选 kd、kd_masked、mmd、kd_mmd。
- `kd_masked` 复用 KD 参数，只改变教师正确样本掩码；`kd_mmd` 在 KD 上增加 MMD 损失。
- Base 不单独建 YAML。
- 融合 LOSO 使用 configs/experiments/loso/fusion.yaml，并用 --variants 选 concat、avg、gate。
- distill_mi.yaml 仅运行 subject-wise few-shot，固定展开 Base、KD_all、CE_MI；CE+MI 的 lam_mi=0.1 是 pilot 值。
- 用 --datasets、--seeds 和 --variants 从配置矩阵中选择运行子集；需要分批补跑同一输出时加 --resume。
- 每份配置只展开它声明的协议，并写出 <name>.resolved.yaml。

experiments/fusion/run_fusion.py — YAML 融合入口
- Few-shot 使用 --config configs/experiments/fusion_<method>.yaml；LOSO 使用
  --config configs/experiments/loso/fusion.yaml，并用 --variants 选 concat、avg、gate。
- controls 自动附加。
- avg_prob 支持 pair 级 big_temperature、small_temperature、big_weight。
- 同样支持 --datasets、--seeds、--variants；分批补跑时使用 --resume。

两个 runner 的正式 CLI 使用 --config --datasets --seeds --gpu --resume --force --fail-fast；旧逐参数 CLI
暂时保留用于历史复现，并标记为 deprecated。

`scripts/` 是工具箱，不承载正式实验矩阵。

**`scripts/` — 自检 / 冒烟**（改完代码先跑）
- `verify_foundation.py` — 数据层+小模型 vendoring 逐位一致
- `verify_backbones.py --model {mirepnet,cbramod,labram}` — 大模型 backbone build+forward
- `smoke_test.py` — 数据切分 + 适配器 forward 契约

**`experiments/finetune/` — 单模型微调 + 导出产物**（一切协同实验的共享前置：先把 teacher/student 产物缓存出来）
- 当前 LOSO baseline 以 [正式配置说明](docs/loso_baseline.md) 为准：参数在 `configs/models/*.yaml::finetune.<dataset>.loso`，来源在 `configs/datasets/*.yaml::loso`。004/5001 使用 `configs/protocols/loso.yaml`，001/001-4 使用 `configs/protocols/loso_001.yaml`；各方法配置集中于 `configs/experiments/loso/`。
- `finetune.py --model <m> --dataset <ds> --protocol fewshot` — session 内微调并导出标准产物。当前宽带 LOSO 任务使用上面的专用 baseline 入口。
- `finetune_teacher_mc.py` — teacher + MC-dropout 不确定度
- `finetune_teacher_loso.py` — LOSO 逐 fold teacher 微调
- `finetune_teacher_loso_subjoof.py` — LOSO subject-OOF 交叉拟合 teacher

**`experiments/bidir/`、`experiments/mask/` — 负结果复现**
- `experiments/bidir/` — 双向互蒸馏 / CR-AMD / BD-EEG / feature-level mutual（全线判 null，留作复现）
- `experiments/mask/run_wrong_sample.py` — wrong-sample 利用 E0-E5（closed；仅 E2 correct-only KD 存活）

**`scripts/legacy/` — 早期一次性编排脚本**（已归档到 tag `archive-legacy-scripts`）
- `run_*.sh` — 各实验线的规范启动器；取回:`git checkout archive-legacy-scripts -- scripts/legacy`

## 数据流与关键概念

```text
原始数据 -> data/split.py(规范切分) -> models/<name>/adapter.py(预处理/前向)
  -> experiments/finetune/*.py(微调+导出工件 .npz) -> experiments/*(编排) -> collab/*(算法) -> eval/*(统计) -> /data1/llx/BigSmallcollab/results/
```

几个最容易混淆的点：

- **checkpoint ≠ artifact**：checkpoint 是权重；artifact 是模型对固定样本导出的 `{logits, feats, y}`。
- **离线蒸馏 ≠ 双向蒸馏**：离线 = teacher 冻结、学生单向学工件；双向 = 两模型同进程同时更新互教（要求同 env）。
- **模型代码在仓库内 ≠ 能在同一 env 同时跑**：依赖冲突仍在（MIRepNet 的 numpy/mne pin vs LaBraM 的 timm0.4.12），所以 artifact hub 是核心设计。
- **实验配置职责**：`configs/datasets/*.yaml` 只放数据事实，`configs/models/*.yaml` 放模型默认参数，`configs/experiments/*.yaml` 放 distill/fusion 实验矩阵与 grid；统一 loader 负责校验、合并和展开。

## 范围

- **模型代码全部在框架内**（每模型一个 `models/<name>/` 文件夹，网络定义 + 适配器同处），可直接改/微调；预训练权重默认从 `/data1/llx/pre_weight/*.pth` 读取，也可用环境变量覆盖。
- 各大模型仍在各自 conda env 里 finetune + 导出产物；协同（蒸馏）在任意 env 消费产物。
