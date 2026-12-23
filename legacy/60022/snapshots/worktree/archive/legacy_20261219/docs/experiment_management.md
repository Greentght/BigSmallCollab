# BigSmallCollab 实验管理

在 60022 的 `/home/lixinli/BigSmallCollab` 执行。当前入口是 `python -B -m experiments`。每种主方法在 `configs/final/` 下有一个同名 YAML。历史脚本、参数和报告保持原路径，便于按原记录复核。

## 先查参数

```bash
cd /home/lixinli/BigSmallCollab
PY=/home/lixinli/anaconda3/envs/cbramod/bin/python
$PY -B -m experiments check
$PY -B -m experiments list --dataset BNCI2014001 --method kd_offline
$PY -B -m experiments plan --dataset BNCI2014001 --method kd_offline \
  --key mirepnet_ifnet --subject 1 --seed 666
```

`plan` 只读取配置。被试编号从 1 开始，MI 在加载时转成从 0 开始的内部索引。配对键依次写大模型、小模型，单模型只填自己的名字。教师为 MIRepNet、CBraMod、NeuroGPT，学生为 IFNet、EEGNet、ADFCNN。配对方法直接引用该数据集的教师和学生训练配置。单模型调参会同步影响所有引用它的组合。比较两个实验前，核对 `native`、`protocol` 与 `params`。

## K×T 只维护一套主训练参数

在 `configs/final/wcc.yaml` 中，顶部 `fusion.mode` 选择默认读出，当前为 `scaled_equal`。每个配对的 `params` 保存逐窗训练参数。其下的 `fusion` 分模式保存参数状态、折数和固定权重网格。默认模式按此前的校准后等权方案设置。通过下面的命令可以预览一次逐样本门控的方案。

```bash
$PY -B -m experiments plan --method wcc --fusion dynamic \
  --dataset BNCI2014001 --key mirepnet_ifnet --subject 1 --seed 666
```

`--fusion` 可用于 list、plan、promote 和 train。兼容旧名 `wcc_equal`、`wcc_scaled_equal`、`wcc_fixed` 和 `wcc_dynamic`，按顺序对应下表的四个 wcc 模式。旧命令和新命令解析为相同的配置摘要。报表按 fusion_mode 分开统计。改变模式不会自动复用另一次运行产生的预测。

固定权重和动态门控默认另做三折校准。原始等权和标准化等权可以用同一组主辅分数进行计算，后者还需要校准集分数。Linear 后 KL 的教师目标、读出层和监督位置均发生变化，继续独立维护。

`promote` 只替换一个数据集和配对。仅改变网格或折数时其他模式保持原样。如果修改公共训练参数，四种读出一并使用新值，其他三种读出的状态回到候选，预览会显示对应差异。不同模式的旧配置可通过 Git 提交 `ba07340` 复查。

## 方法与监督

| 配置名 | 学习和评估方式 |
| --- | --- |
| teacher_ft | 大模型从官方预训练权重微调，原生头 CE |
| student_ce | 小模型独立训练，原生头 CE |
| fusion_concat | 分别训练两个模型，冻结后以校准集拼接特征拟合标准化和 MLP。MI 使用适配器特征，其他范式使用分类头输入 |
| fusion_gate | 训练两个原生模型。按校准集准确率及当前样本预测置信度融合概率，指数由 alpha、beta 指定 |
| kd_offline | 教师完成全部微调，评估模式生成校准集软目标。学生使用 CE 加 λT² KL，测试只看学生原生头 |
| wcc / raw_equal | K×4 逐窗 KL，原始主辅分数各占一半 |
| wcc / scaled_equal | 逐窗 KL，辅助头乘校准集主头标准差与辅助头标准差之比，两头等权 |
| wcc / fixed | 分层校准集折外预测确定尺度，从网格选类别平衡交叉熵最小的一个 α。对该被试、种子及配对的所有测试样本固定 |
| wcc / dynamic | 校准集折外预测拟合门控。输入为两个头的前两名分差、熵及两者的 JS 散度，每条样本算一个 α |
| wcc_linear_post | 教师和学生把四窗响应经 Linear 汇成整段类别分数，KL 只在 Linear 后计算。主结果为尺度校准等权，同时输出原比例的原始分数和校准分数 |
| csp_transfer | 仅 MI-001。按校准集拟合 8–13 Hz 和 13–30 Hz 两组 CSP，每组四维。保留两侧原生分类结果 |

逐窗方法中，教师原生头按真实标签训练，探针接收截断梯度的特征，以 CE 独立训练。保存同轮更新前的响应，按校准试次对齐。学生主头使用 CE，辅助头接收带温度与熵权重的 KL，梯度回到学生骨干。Linear 方案先结束教师和探针训练，再固定整段目标，学生辅助头另加 CE。P300 的单个物理 token 仅为适配四槽读出而广播。双头评估保留主头、辅助头和融合分数，未导出折叠后的部署模型。

CSP 可用 `--arm A` 到 `--arm F` 切换。A 为两侧原生 CE，B 为两侧各自对齐真实 CSP，C 为大传小，D 为小传大，E 为双向，F 按类别损失及两个频带的误差分别确定传递方向。每轮更新前取两侧的无梯度快照，发送方不接收对端梯度。默认 F。

## 数据与指标

| 数据集 | 被试数 | 校准与外测 | 主指标 |
| --- | ---: | --- | --- |
| BNCI2014001 | 9 | 0train，左右手 43 / 101 | Accuracy |
| BNCI2014001-4 | 9 | 四类，30% / 70% | Accuracy |
| BNCI2014004 | 9 | 30% / 70% | Accuracy |
| BNCI2015001 | 12 | 30% / 70% | Accuracy |
| AlexMI | 8 | 30% / 70% | Accuracy |
| BNCI2014008 | 8 | 0train，5% / 95% | Balanced Accuracy |
| BNCI2014009 | 10 | 0train，10% / 90% | Balanced Accuracy |
| Nakanishi2015 | 10 | 80% / 20% | Balanced Accuracy |

每个数据集固定种子 666、667、668。MI 沿用 `configs/protocols/fewshot_fixed.yaml` 和宽带加载器，按被试分层拆分，4 秒、250 Hz。AlexMI 按原流程补足时长。P300 与 SSVEP 沿用跨范式拆分器，种子控制训练随机性，协议见 `configs/protocols/managed_erp.yaml`。008、009、Nakanishi 的 250 Hz 输入长度分别为 250、200、1000。两个 P300 任务按校准集类别计数使用 N/(K×nᵢ) 加权 CE，校准折内重新计算。测试标签只用于最终计分。

## 如何替换定稿参数

- `configured` 表示已有对应参数依据。它不能证明已完成训练、达到最优或逐位复现。
- `candidate` 表示参数需要确认。借用参数时，缺失配对的 KD 或融合取同学生的 MIRepNet 设置，跨范式无记录的项目沿用 MI-001。固定和动态门控移植到逐窗 WCC 的组合全部属于候选。Linear 原比例在 MI-001、008、Nakanishi 分别为 0.8、0、0.7，其余同范式外推项也属于候选。候选基线会使所有关联方法进入候选状态。
- `selected` 表示已通过 `promote` 确认为当前版本。调参记录及分数放在结果区。配置中只保留参数。

以 MIRepNet → IFNet 为例，先导出可编辑的 YAML。终端同时显示当前配置的 SHA256。修改副本后，将导出时的摘要赋给 shell 变量 `EXPECTED_SHA256`，再预览差异。确认后在同一条 promote 命令末尾加 `--apply`。这里的示例不会改动定稿文件。

```bash
DRAFT=$(mktemp /data1/llx/BigSmallcollab/results/kd-params-XXXXXX)
$PY -B -m experiments plan --method kd_offline --dataset BNCI2014001 \
  --key mirepnet_ifnet --subject 1 --seed 666 --params-only > "$DRAFT"
$PY -B -m experiments promote --method kd_offline --dataset BNCI2014001 \
  --key mirepnet_ifnet --params "$DRAFT" --expected "$EXPECTED_SHA256"
```

更新会加锁、检查旧版本和所有关联配置、备份原 YAML，再原子替换指定条目。YAML 锚点用于减少重复，直接修改锚点可能连带改变多个配对。建议通过 promote 定稿。备份位于外部 `results/managed/config_history/`，代码版本由 Git 保留。已完成运行的快照不会被改写。

## 执行、记录与复查

只有 `train` 子命令会启动训练。每次显式指定与 plan 相同的五项参数，以及唯一的 `--run-id` 和 `--confirm-train`。候选项还需 `--allow-candidate`。训练前先说明实验流程、获得授权，在具名 tmux 会话中启动并将日志重定向到外部实验目录。进程按服务器资源规则选择 GPU，使用单线程和零数据加载进程。

- 外部 `/data1/llx/BigSmallcollab/results/managed/runs/<run-id>/` 保存解析计划、环境、代码摘要、数据划分、模型初始化、批次顺序、最终状态摘要、预测与完成或失败记录。源码按内容摘要去重存档。官方权重保持原路径，MIRepNet 可复用经哈希核对的预处理输入。历史准确率和训练好的模型均不作为新训练的输入。
- 仓库 `results/managed/runs/` 只存小型结果摘要。`$PY -B -m experiments report` 按方法、模型、配置、运行环境和输出头分组，先被试后种子等权。缺项只报覆盖量，重复结果相同只计一次，冲突时停止。
- `$PY -B -m experiments verify RUN1 RUN2` 检查两份预测文件并比较配置、运行环境、数据、过程记录及预测差异。相同超参无法单独保证逐位相同。需要用独立重复运行检验。
- `$PY -B -m experiments inventory` 重新生成仓库 `results/managed/` 下的 `parameters.csv`、`history.csv` 和 `files.csv`。三张表分别列出默认参数与各融合模式的参数状态、历史报告入口和逐文件索引。check 和 inventory 默认按 417 个方法、数据集和配对组合计数。合并前的 633 个模式组合仍可逐一解析。索引不会证明每条历史结果都可复现，也不会把旧结果混进新运行的汇总。

## 迁移依据与维护范围

基线取自 `configs/experiments/fewshot_ce_fixed.yaml`，融合取自 `fusion_concat_mlp.yaml` 和 `fusion_gate_conf_acc.yaml`，离线 KL 取自 `distill_kd.yaml` 的配对参数，未将搜索网格当成定稿。WCC 和 CSP 对照参考 `configs/methods/` 中的 `wcc_final_all45.yaml`、`p300_ssvep_wcc_v4_27cell.yaml`、`wcc_neurogpt_head_controls.yaml` 和 `mi001_csp_mutual.yaml`。跨范式 MIRepNet 沿用已有迁移方式。MI 的原生 CE 路径与 Linear 旧实现有数值设置差异，具体以每条 plan 的 numerics 及运行记录为准。

新入口仅管理本轮列出的被试内少样本对照。旧 LOSO、搜索队列、诊断及历史复现实验保留原入口。复用旧加载器、模型适配器、探针和损失函数时保留原包路径。代码分工见根目录 `EXPERIMENTS.md`。
