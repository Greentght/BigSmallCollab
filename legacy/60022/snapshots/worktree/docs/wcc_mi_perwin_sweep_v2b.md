# MI-001 独立四窗 W 参数实验

## 范围

仅运行 BNCI2014001 的 NeuroGPT → IFNet，9 名被试、种子 666/667/668、100 轮。使用既有宽频源及校准划分，按每类原顺序保留最后三分之一校准试次作内验证。外测不参与。教师采用独立四窗探针，在每次更新前提供同批次逐窗目标。学生主头承担原生 CE，独立四窗头承担 KD。

原目标组仅改变头学习率、KD 权重或温度。包含原版周边六个组合（头 LR 相对骨干为 0.25、1、5，KD 为 0.25、0.5），以及 LR=1、T=4 下 KD=0.05、0.1、0.15、0.35、1，LR=0.5、2 且 KD=0.25，以及 T=1、2 且 KD=0.25。辅助 CE 扩展单列六组，权重 0.25、1、2 与 KD 0.25、0.5 组合，LR=1、T=4。其余训练设置固定。所有候选离线扫描非零融合权重 0.1、0.2、0.25、0.3、0.4、0.5、0.6、0.7、0.75、0.8、0.9、1。

## 版本与比较

初版部分历史教师轨迹未能逐位重放。V2 使用确定性设置，教师双进程重放一致，学生 CUDA 自适应池化反向不支持确定性。V2b 将四窗输入到四窗输出的恒等池化改为直接读取四窗，CPU 双精度前向和梯度测试验证等价。V2b 启用确定性算法和 cuBLAS 工作区设置，每组各候选共用同一教师目标、学生初态、批次顺序和随机流。记录新旧教师目标哈希、初始化、终态随机流、数据来源、划分及教师原生分数差。旧版候选不混入 V2b 搜索。

报告分别列出原目标和辅助 CE 扩展的全体拟合最高值与留一被试选参 BA。每折只用其他被试的三种子平均 BA 选参，最后对被试等权平均。固定对照直接读取原 PerWin 的匹配 CE、教师和原版，以及已完成的 Linear 聚合与前后对齐对照。逐组核对完成哈希、UID、标签、数据划分。固定 Linear 对照的教师目标来自离线教师，协议差异限制机制归因。

## 运行

依赖 labram 环境、原模型权重、宽频源和既有冻结清单。所有训练及验证在命名 tmux 内执行，日志写至外部结果目录。队列使用项目共享 GPU 锁、10 worker 上限、8 GiB 显存保护和单线程设置。

```bash
L=/data1/llx/BigSmallcollab/results/bidir/wcc_mi_perwin_sweep_v2b/logs
mkdir -p "$L"
tmux new-session -d -s wcc_mi_perwin_v2b 'cd /home/lixinli/BigSmallCollab && P=/home/lixinli/anaconda3/envs/labram/bin/python && L=/data1/llx/BigSmallcollab/results/bidir/wcc_mi_perwin_sweep_v2b/logs && nice -n 10 "$P" -B -u -m experiments.bidir.wcc_mi_perwin_sweep_v2b --self-test > "$L/controller.log" 2>&1 && nice -n 10 "$P" -B -u -m experiments.bidir.wcc_mi_perwin_sweep_v2b --prepare >> "$L/controller.log" 2>&1 && nice -n 10 "$P" -B -u -m experiments.bidir.queue_wcc_mi_perwin_sweep_v2b >> "$L/controller.log" 2>&1'
```

训练完成后在命名 tmux 中运行 `experiments.bidir.report_wcc_mi_perwin_sweep_v2b`。汇总位于 `results/wcc_mi_perwin_sweep_v2b/`，逐组预测、哈希和日志位于外部 `results/bidir/wcc_mi_perwin_sweep_v2b/`。

