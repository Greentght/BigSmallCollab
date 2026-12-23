# BigSmallCollab 实验入口

在仓库根目录使用 `python -B -m experiments`。当前统一维护经过核对的 few-shot 对照，研究主线为 CSP 引导的时间知识蒸馏 WCC-P。旧实验代码与配置保留在 `archive/legacy_20261219/`，不从归档读取训练参数。共享数据读取器使用的 LOSO 辅助模块仍留在原处。bidir 中只保留历史 shuffle 等待任务需要的只读审计入口。

## 研究主线与入口

从学生原生 CE、经典离线 KD、无 CSP 的 WCC 到 WCC-P，分别核对配方和划分后比较。WCC-P 的方法、数据、折叠与复现说明见 [WCC-P 使用与方法](docs/wcc_p.md)。旧实验说明见 [历史文档索引](docs/history/README.md)。

```bash
python -B -m experiments plan --method student_ce --dataset BNCI2014001 --key eegnet --subject 1 --seed 666
python -B -m experiments plan --method kd_offline --dataset BNCI2014001 --key neurogpt_eegnet --subject 1 --seed 666
python -B -m experiments plan --method wcc --dataset BNCI2014001 --key neurogpt_eegnet --subject 1 --seed 666
python -B -m experiments plan --method wcc_p --dataset BNCI2014001 --key neurogpt_eegnet --subject 1 --seed 666
```

## 查配置

```bash
python -B -m experiments check
python -B -m experiments list --method wcc --dataset BNCI2014001
python -B -m experiments plan --method wcc --dataset BNCI2014001 --key cbramod_ifnet --subject 1 --seed 666
```

这些命令只读取配置。被试编号从 1 开始。单模型用模型名，双模型用大模型名、下划线和小模型名。可用种子为 666、667、668。完整 plan 会列出实际协议、模型各自的优化参数、方法参数、来源和配置摘要。加 `--params-only` 可直接导出所选条目的完整 YAML，包含当前被选中的 CSP 分组。

| 文件 | 定稿条目 | 范围 |
|---|---:|---|
| teacher_ft.yaml | 21 | MI 五项任务各 3 个教师，独立微调 10 轮。P300 两项和 SSVEP 各 2 个教师，沿用原参数 |
| teacher_ce_100.yaml | 15 | MI 大模型独立 CE 训练 100 轮，作为双向学习的同预算对照 |
| student_ce.yaml | 24 | 8 项任务各 3 个学生 |
| fusion_concat.yaml | 45 | MI 五项全配对，冻结两端、拼接特征，另训融合头 |
| fusion_gate.yaml | 45 | MI 五项全配对，训练准确率与逐试次置信度加权 |
| kd_offline.yaml | 45 | MI 五项全配对，冻结 10 轮教师，单向 KL 蒸馏 |
| wcc.yaml | 63 | MI 45 组，P300 与 SSVEP 共 18 组，原始分数等权融合 |
| wcc_linear_post.yaml | 27 | MI-001、P300-008、SSVEP 各 9 组，Linear 后整段 KL |
| wcc_p.yaml | 45 | MI 五项全配对，CSP 引导的逐窗蒸馏，原始分数等权融合 |
| csp_transfer.yaml | 9 | MI-001 的 9 个配对，A 至 F 共用同一套参数 |

## 训练参数与复现

每个方法、数据集和模型组合在 `configs/final/<方法>.yaml` 的 `entries` 下各有一份完整训练配方。单模型直接列出学习率、轮数、优化器、调度、损失、随机流及数值设置。配对条目分别用 `teacher`、`student` 保存两端的模型名和全部原生训练参数，`params` 保存当前方法特有的训练和读出选项。每个条目独立保存 `numerics`，WCC 的 `fusion` 也在配对内。禁止 YAML 锚点与别名。缺字段会报错。

例如要调整 MI-001 的 NeuroGPT → EEGNet 经典 KD 学生学习率，只修改 `kd_offline.yaml` 下 `entries.BNCI2014001.neurogpt_eegnet.student.lr`。独训的学习率在 `student_ce.yaml` 下 `entries.BNCI2014001.eegnet.lr`。两个位置各自生效。查看配对训练参数可执行

```bash
python -B -m experiments plan --method kd_offline --dataset BNCI2014001 --key neurogpt_eegnet --subject 1 --seed 666 --params-only
```

`plan` 和 `train` 只解析选中条目，在排队前、获得设备后及结束前核对其完整计划。代码与数据定义的变化仍会触发保护。全库 `check` 核对所有配方和对应证据。未核验的变更会拦截该条目和全库检查，其他已核验的条目仍可单独查询与执行。

`configs/models/` 中的 `fewshot_inputs` 只描述输入预处理。LOSO 继续使用原有设置。共享的数据划分见 `configs/protocols/`。各条目的 `numerics` 明列 cuDNN 确定性、自动搜索和 TF32 设置。所有方法开启确定性并关闭自动搜索及矩阵乘法 TF32。MI 的 Linear 关闭 cuDNN TF32，其他 MI 方法开启，P300 和 SSVEP 全部关闭。要复现一条记录，还需要同一份代码、数据、权重、被试划分、随机种子及运行环境。

| 训练对象 | 学习率规则 |
|---|---|
| 独训、微调及配对中的原生模型 | `lr_schedule.type=epoch_cosine`，首轮使用初始值。完成第 e 轮后，下一轮学习率为初始值乘以 (1 + cos(πe / 总轮数)) / 2。无学习率预热，下限 0 |
| Concat 融合头 | `constant`，100 轮使用 0.001 |
| Gate | `none`，只计算预测概率的组合，没有优化器更新 |
| 经典 KD | 只用本配对的 `student.lr` 与 `student.lr_schedule` |
| WCC 和 Linear | 教师探针使用 `probe_lr_schedule` 的逐轮余弦。学生辅助头按 `head_lr_mult` 缩放初始值，随学生调度 |
| CSP | 辅助头按各自原生模型调度，倍率 1 |

为保持历史计划和配置摘要可比，完整计划里的 `inherit_student` 和 `inherit_native` 是同一条目内的优化器分组说明。它们分别表示使用本配对的学生优化器或相应模型自身的优化器。所有初始学习率和调度都在本条目里。小样本时 WCC 探针和学生辅助头仍按 `max(1, low_shot_lr_ref_trials / 训练样本数)` 放大初始学习率。

WCC、WCC-P 和旧 `csp_transfer` 的方法层 `warmup_epochs` 与 `ramp_epochs` 控制迁移损失的权重。学习率预热看对应调度内的 `warmup_epochs`。

在目标 Python 环境中运行以下只读命令即可检查解释器、模块版本、导入路径、PyTorch 的 CUDA 构建版本及 cuDNN 版本。

```bash
python -B -m experiments env
```

新运行的 `runtime.json` 用实际导入模块的 `__version__` 和 `__file__` 记录依赖，并保存设备和线程等设置。复现时对照 `plan.json`、`runtime.json`、`sources.json` 和 `split.json`。旧日志未回填。若旧日志来自包管理器元数据，单凭旧版本号无法判定当时导入的模块版本。

## MI 独训基线

三种单模型记录用 `teacher_ft`、`teacher_ce_100` 和 `student_ce` 区分。MI 的两组大模型分别走完整的 10 轮或 100 轮余弦学习率周期。小模型保留 100 轮。使用相同的被试内分层划分，统计外测准确率。互学的大模型收益与同为 100 轮的独训结果比较。

```bash
python -B -m experiments plan --method teacher_ft --dataset BNCI2014001 --key cbramod --subject 1 --seed 666
python -B -m experiments plan --method teacher_ce_100 --dataset BNCI2014001 --key cbramod --subject 1 --seed 666
python -B -m experiments plan --method student_ce --dataset BNCI2014001 --key ifnet --subject 1 --seed 666
```

既有 MI 的 WCC、Linear 和 CSP 配对继续使用原 100 轮大模型参数。显式记录调度等字段后，配置摘要随之更新，历史结果保留原摘要。额外保留的 `ce_features.npz` 在外部单次运行目录下，包含分开保存的训练和测试分类头输入、分数、试次标识与标签。后续蒸馏只可读取训练部分作为监督。

汇总报告放在 `results/mi_baselines_10_100_v1/`。其中 `report.html` 和 `report.md` 给出五项准确率及训练预算差值，`summary.csv` 给出分种子均值，`folds.csv` 关联历史及新运行，`recipes.json` 提供完整解析参数。常规 `experiments report` 只汇总由统一入口运行的记录，不重复登记复用的历史结果。

## MI 微调教师的三项对照

在 60022 上使用 `/home/lixinli/anaconda3/envs/mirepnet/bin/python`。IFNet 的双频带滤波会受 NumPy 和 SciPy 数值差异影响。三种方法都记录并检查 NumPy 1.24.4、SciPy 1.11.4、PyTorch 2.1.0+cu118 和 cuDNN 8700。复现相同 MI 学生独训时也应使用这个环境。线程限制、数据路径及 GPU 分配沿用仓库约定。

```bash
python -B -m experiments plan --method fusion_concat --dataset BNCI2014001-4 --key cbramod_ifnet --subject 1 --seed 667
python -B -m experiments plan --method fusion_gate --dataset BNCI2014001-4 --key cbramod_ifnet --subject 1 --seed 667
python -B -m experiments plan --method kd_offline --dataset BNCI2014001-4 --key cbramod_ifnet --subject 1 --seed 667
```

每个配对分别写明教师 10 轮和学生 100 轮。按数据集、被试与种子从 `results/mi_baselines_10_100_v1/` 索引冻结教师导出，核对参数、文件、来源、试次顺序及标签。缺失或不匹配会报错。整段输入。测试只看末轮，不参与选参。具体配方为本次固定对照，旧记录的参数缺口仍保留在历史审计。

- Concat 对两端原生分类器输入进行拼接，使用训练集均值与标准差逐维标准化。两端冻结，使用真实标签训练两层 MLP，128 维 ReLU 隐层、Dropout 0.2、AdamW、恒定学习率 0.001、权重衰减 0.0001、批量 32、100 轮。推理使用两端特征和融合分类器。
- Gate 对两侧各取训练准确率乘当前试次最大类别概率，归一化后加权预测概率。温度和指数均为 1。无额外训练，推理需要两端。
- 经典 KD 从原生学生初始化训练，仅在训练集使用教师分数。真实标签 CE 加 `0.5 × T² × KL(p_teacher || p_student)`，两侧温度均为 2。仅更新学生，推理只需学生。
MI-001 二分类的 EEGNet、ADFCNN 复用已核验特征。IFNet 和其余学生特征按原配方恢复，与历史逐试次类别比对后才进入融合。历史只保存预测类别时，无法证明当年的连续分数逐位相同。对 MI-001 四分类第 1 位被试、种子 667 的 CBraMod 与 IFNet 配对，三种方法均通过了批量计算与统一入口的逐元素分数复现检查。

完整汇总在 `results/mi_controls_ft10_v1/`。查看 `report.html` 的逐配对表、`summary.csv` 的 135 组分种子记录、`folds.csv` 的 3,807 条评估记录与 `recipes.json` 的实际参数。配对的原始分数和运行证据在外部 `results/mi_controls_ft10_v1/`，批处理与核验日志在外部 `diagnostics/mi_controls_ft10_v1/`。早期环境检查发现的偏差单独保存在外部 `results/mi_controls_ft10_v1_first_attempt/`，未纳入汇总。

### 同一配对从头复现

在统一入口的 `train` 子命令中使用 `--fresh-group <新批次名>`，与 `--run-id` 互斥。一个批次只对应一个 MI 任务、配对、被试和种子。五次调用都要使用相同批次名，沿用各自的 `--method`、`--key` 和 `--confirm-train`。每次仍从 `configs/final/` 读取训练配方。运行编号自动生成为 `<批次名>.<方法名>`，不覆盖已存在的目录。

先依次完成 `teacher_ft`、`student_ce`，再运行 `fusion_concat`、`fusion_gate`、`kd_offline`。前两项从官方预训练权重或原生随机初始化开始，并在末轮导出特征与分数。两项融合只读取同批次新导出。经典 KD 重新初始化学生，只使用同批次教师的训练集分数。运行时按所选配对中的参数校验实际导出时的独训计划、代码、划分、试次顺序和导出文件。若导出时使用的原生参数与该配对需要的值不符，拒绝复用。修改当前独训配置不会改变配对所需的参数。经典 KD 不读取学生独训产物。缺失或不符即报错，不读取历史基线或特征缓存作为替代。旧批次只用于事后比较。

同批次运行可显式指定调度选项 `--shared-worker-limit 15`。此选项只影响本次调用，保留项目共享锁和原有资源检查。启用时仅在利用率低于 80%、至少有 12 GiB 空闲显存的卡上启动，将当前进程的 PyTorch 显存分配上限设为该卡总量的 25%。其余调用继续使用原调度策略。

## 如何判断可以进入 final

1. 核对数据来源、划分、被试与种子覆盖、教师与学生、运行记录及实际参数。核对定稿依据。只存在搜索范围、默认参数、同名 YAML 或分数表时，暂不收录。
2. 确认后在 `configs/final` 内替换对应方法、数据集和模型组合的条目。保留 Git 历史。YAML 中不存分数。修改一个条目不会自动复制到其他方法或配对。
3. 除 WCC-P 外，在 `configs/verified.csv` 同步记录对应结果路径、当前完整解析参数的 `config_sha256` 和原始结果所对应的 `source_config_sha256`。只有核对过两者的实际参数后，才能保留指向原结果的关联。摘要覆盖方法、协议、原生模型参数和读出方式。它用来发现参数漂移，运行证据和定稿依据须单独核查。更新摘要前先核实差异。WCC-P 使用独立的 `configs/wcc_p_recipes.csv` 保存来源和摘要，变更时核对该清单。运行 check 和无训练测试，逐个检查 plan。不能用重算摘要代替证据核对。

`configs/protocols` 存放共享协议，`configs/datasets` 和 `configs/models` 维护数据与模型定义。各条目独立保存初始化与随机流设置。同一 MI 数据集的二分类和四分类单独计数。MIRepNet 在 008 与 Nakanishi 的两个配方只用于 Linear 实验，分别写在相关配对的 `teacher` 下。Linear 使用校准集估计主辅头标准差比例，等权融合，保留原比例对照。旧 `csp_transfer` 的 A 至 F 分组和 `csp_weight` 属于其独立配方。WCC-P 使用正确窗内重分配和 `csp_strength`，见 [方法说明](docs/wcc_p.md)。普通 WCC 只有 raw_equal 有完整依据。未核实的融合开关不可执行。

## 代码和记录

- `experiments/__main__.py` 解析命令，`registry.py` 校验，`runtime.py` 管理运行，`records.py` 保存和比对记录。
- `mi.py`、`erp.py`、`preprocessing.py`、`rng.py`、`native_core.py` 处理划分、输入、随机流、原生模型训练。`optimization.py` 根据配置创建优化器并计算每轮学习率。方法逻辑在 `baselines.py`、`offline.py`、`wcc.py`、`wcc_p.py`、`csp.py`。组件由 `collab/` 提供。
- 未来训练须在项目约定的 tmux 环境下明确指定运行编号并确认。报告在 `results/runs/`，运行产物在外部存储的 `results/runs/`。查询历史报告不会触发补跑。旧档案不进入新统计。
- `results/parameter_audit.md` 单列历史缺参和证据不足的情况。审计不评估模型。历史运行采用的固定参数不代表通过统一搜索证明了最优。
