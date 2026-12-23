# 60022 实验入口

在 `/home/lixinli/BigSmallCollab` 使用 `/home/lixinli/anaconda3/envs/cbramod/bin/python -B -m experiments check` 检查配置。查单个实验用 `plan`，查看配置清单用 `list`。只有 `train` 会训练。

当前八个方法共用一个入口。K×T 四种读出都用 `--method wcc`，默认校准后等权，想看原始分数等权可以加 `--fusion raw_equal`。Linear 后的整段 KL 和逐窗 KL 分开管理。

先看 [使用说明](docs/experiment_management.md) 和 [配置分工](configs/README.md)。实验记录可从 [当前参数表](results/managed/parameters.csv)、[历史报告目录](results/managed/history.csv) 和 [全项目文件索引](results/managed/files.csv) 查找。索引是本机生成文件，其他检出目录可运行 `python -B -m experiments inventory` 生成。

| 需要处理的事情 | 维护位置 |
| --- | --- |
| 主对照及当前参数 | `configs/final/<方法名>.yaml` |
| 任务协议、数据事实和网络结构 | `configs/protocols/`、`configs/datasets/`、`configs/models/` |
| 入口、配置校验和定稿 | `experiments/__main__.py`、`experiments/managed/__main__.py`、`experiments/managed/config.py` |
| 划分、预处理、初始化、随机流、优化和评估 | `experiments/managed/native_core.py` |
| 单模型、融合、经典 KD | `experiments/managed/baselines.py` |
| K×T 逐窗 KL 和 Linear 后整段 KL | `experiments/managed/wcc.py` |
| 折外校准和权重融合 | `experiments/managed/readouts.py` |
| 运行调度、设备、方法分派和保存 | `experiments/managed/runtime.py` |
| CSP 特征监督及双向学习 | `experiments/managed/csp.py` |
| 通用算法、模型、加载器 | `collab/`、`models/`、`data/` |
| 运行快照、预测核验与汇总 | `experiments/managed/records.py` |
| 项目清单与报告目录 | `experiments/managed/inventory.py` |
| 无训练回归检查 | `tests/test_managed_experiments.py` |
| 旧实验实现、复现及调度 | `experiments/bidir/`、`experiments/finetune/`、`experiments/distill/`、`experiments/fusion/` |
| 实验方案和小型报告 | `docs/` 和 `results/` |

新增一个方法时在 `config.py` 声明参数，在 `runtime.HANDLERS` 绑定实现，补齐校验规则与无训练测试。调参仅修改对应条目，保留已运行实验的快照。旧路径仍有导入和历史清单依赖，移动前要检查所有引用及留存结果的读取逻辑。
