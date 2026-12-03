# DML-DS 和 DML-DS+AT 的统一正式参数

CE 参数文件为 `configs/experiments/fewshot_ce_fixed.yaml`；DML 方法参数文件为
`configs/experiments/fewshot_dml_ds_final.yaml`。
按数据集、教师–学生配对、方法组织，45 个组合分别明确登记 `dml_ds` 和
`dml_ds_at`，共 90 个条目。正式 YAML 不存分数，也不使用“基础参数”或
“调参参数”标签。固定单位是方法 × 数据集 × 模型或师生配对。
CE、DML-DS、DML-DS+AT 各自引用自己的参数，不强制不同方法的优化器数值相同。
搜索完成不会自动覆盖已有正式条目；变更建议保存在 `results/`，须经用户明确接受。
旧配置和搜索轮次只用于历史来源校验，不是复现入口。

训练、汇总都读取该文件，按单个方法条目计算参数 SHA-256。
训练产物保存实际解析的优化器、学习率、weight decay、batch、双向 DS/KL、
温度、AT 设置、随机数流实现、预处理和代码身份。
表格只接受与正式参数匹配的真实完成记录，不因修改 YAML 就回填旧分数。
还没有同配方 AT 时保持空白。

用户于 2026-12-03 再次明确：固定完整实验配方，结果由实际运行产生。
配方覆盖模型结构与 Dropout、初始化方式和顺序、预训练权重版本、Python/NumPy/
PyTorch/CUDA 种子及随机数流、batch 顺序、宽带数据版本、预处理及拟合范围、
被试/种子与训练测试划分、优化器及其全部选项、学习率调度、训练轮数、
损失及蒸馏/辅助头/AT 设置、梯度裁剪、数值确定性和评估规则。
参数放在方法 YAML；数据、权重、代码及数值环境版本证据随运行来源记录保留。
已有匹配 CE 可以作为已完成实验复用；明确重新训练时保存本次真实预测和指标，
即使分数与历史不同，也不回填旧分数、不按历史分数修改参数、不以达到旧分数
作为完成条件。历史预测和文件的哈希校验用于保护已保存记录的完整性，
不要求新训练的分数或预测哈希等于历史记录。不同运行分别保留来源。

## 发布和准备

```
python -B -m experiments.bidir.final_dml_reproduce --publish
python -B -m experiments.bidir.final_dml_reproduce --prepare
```

`--publish` 允许首次或幂等发布；已有参数不同时保存建议并拒绝自动替换。
当前参数与已核验来源绑定在 `results/dml_ds_final_yaml_fewshot_100_v1/fixed_method_recipes.json`。
`--prepare` 校验正式 YAML 后生成 2538 项被试×种子×方法复现计划，不启动训练。
计划和来源证据在 `results/dml_ds_final_yaml_fewshot_100_v1/`；
模型、临时恢复状态和单项训练输出在
`/data1/llx/BigSmallcollab/results/bidir/dml_ds_final_yaml_fewshot_100_v1/`。

## 训练与汇总

按正式 YAML 训练一个单元，例如：

```
python -u -B -m experiments.bidir.final_dml_reproduce --dataset BNCI2014001-4 --pair CBraMod-IFNet --method dml_ds_at --subject 0 --seed 666 --gpu 0
```

共享服务器批量任务使用持久 tmux 队列。默认只补缺少同配方结果的 AT：

```
python -u -B -m experiments.bidir.queue_final_dml
```

若明确需要从头重训整个矩阵，可用 `queue_final_dml --all`；该选项会实际训练
两个方法的全部 2538 项，成本与仅补缺失项不同。默认不会重训已有完整结果。
每个 worker 一个 CPU 线程，DataLoader worker=0，共享最多 10 个训练进程。
GPU 利用率优先，100% 时再用少于 3 个计算进程的门槛，并保留 8 GiB 显存保护。

```
python -B -m experiments.bidir.report_dml_at_inventory
```

正式表格为 `results/dml_ds_at_100epoch_all45_audit_v1/100epoch_DMLDS_AT_正式参数结果.xlsx`。
主文件只呈现一套正式配方；历史与搜索结果另存溯源文件。
正式工作簿同时保留 Accuracy (%) 和 Balanced Accuracy (%)，
教师、学生分别提供两种指标的比较页，明确标明指标名称。
两种指标也保留在原始记录、CSV/JSON 和历史溯源工作簿中。
同一模型、同一数据集的 CE 在所有教师页复用同一份来源，不随配对重跑。
用户于 2026-12-03 明确选择固定历史学生 CE：IFNet 使用 CBraMod 页，
EEGNet、ADFCNN 使用 NeuroGPT 页；每个模型整组复用五个数据集，
所有教师页共用该学生的同一份 CE。对应 batch 为 16、32、32，均为
100 轮、AdamW、学习率 0.001，weight decay 分别为 0.01、0.0001、0.0001。
EEGNet 的 15001 few-shot 模型默认 weight decay 同时修正为 0.0001。
这批历史结果中的 EEGNet AlexMI 实际为 100 轮；模型默认的 50 轮仍是另一个
配方，不能以其标签复用该分数。历史配对初始化与全局 Dropout 流保留在 CE
参数中，不改称独立模型随机数协议，也不因此重跑或改写 DML/AT。
MIRepNet 继续使用已有独立 CE；CBraMod、NeuroGPT 保留 IFNet 配对的
固定历史教师参考。来源与校验信息放在
`results/fixed_ce_reference_v1/source_registry.json`，分数不写入 CE YAML。
原配对 CE 留在溯源表的 `original_pair_none_*` 列，不改标签冒充固定 CE。
显式接受用户选择的完整历史配方可运行
`python -B -m experiments.bidir.fixed_ce_reference --accept-user-selected`，
随后运行正式汇总入口更新工作簿。该操作先核验所有参数与预测来源，归档上一版
CE YAML 和来源索引，再更新固定引用；普通汇总不会自动改变来源。

## 八项未提升结果的后续搜索

`configs/experiments/fewshot_dml_ds_repair_eight_v1.yaml` 只登记搜索候选，
不替代上面的正式参数。仅训练 DML-DS 和 DML-DS+AT，不新增 CE、DS-only。
四项 DML-DS 和四项 AT 各比较五套配置，内部验证任务各 525 项，
再做最多 237 项同配方最终重训，总预算上限 1287 项。均为 100 轮、
666/667/668 三种子；校准集内固定验证，按学生验证 Accuracy 选参，BA 同报。

使用 `python -u -B -m experiments.bidir.queue_repair_eight`，在 tmux
会话 `dml_ds_repair_eight_v1` 运行。每进程一个 CPU 线程，loader worker=0，
本队列最多 4 个 worker，并使用现有共享 GPU 利用率与进程数调度策略。
预检验证默认候选与原数值实现的模型权重和预测一致、两侧梯度隔离、
加权辅助头、KL/AT 调度、独立辅助头学习率及 native/legacy 断点恢复。

候选、完整预测来源和阶段状态保存在
`results/dml_ds_repair_eight_fewshot_100_v1/`；训练产物在外部同名目录。
完成选参和最终训练后可登记搜索来源，但不能自动更新正式 YAML。
发布核验所有被试/种子及源预测哈希，不从测试分数取最大值。

## 数值复现范围

同一 YAML 必须配合同一份宽带数据、官方预训练权重、通道映射、模型代码、
初始化和随机数流才能复现。不同历史内核的随机数行为不同，因此统一入口
保留其数值实现并显式登记 `training_implementation`；不把所有条目强行改用
一个初始化流程后仍声称对应原表格。
`--smoke` 在校准数据内做两轮真实前向和更新，不计入正式结果。
硬件或数值库变化时仍需核验实际预测，不能承诺任意环境逐位相同。
训练使用项目已有的 `/home/lixinli/anaconda3/envs/mirepnet/bin/python` 环境；
队列在单项产物中记录 Python 路径、数值库版本和实际解析参数。
