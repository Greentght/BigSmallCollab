# 独立四窗 W 校准内调参

## 范围与基线

NeuroGPT → IFNet，BNCI2014001（MI）、BNCI2014008 和 BNCI2014009（P300），全部被试，种子 666、667、668，训练 100 轮。使用各任务既有宽频数据源、预处理、校准划分和原生模型优化配置。P300 沿用 0train 会话，008 和 009 的校准比例分别为 5% 和 10%。

教师探针和学生辅助头均为四个独立线性读出，按时间连续分块，不共享 W。教师以原生 CE 训练，探针接收断梯度特征。学生以原生 CE 加逐窗 KD 训练。P300 的 CE 和 KD 均按内层训练集类别频率加权。教师在每次更新前生成对应批次的逐窗目标，各候选共享该轨迹。

原头学习率相对骨干的倍率依次为 1、1、5。MI 采用历史 pilot 的 pack 1 倍作为基线，P300 沿用原 PerWin 配置。头学习率在此基础上乘 0.25、1、5，KD 权重为 0.25 或 0.5。原版为 factor=1、KD=0.5、alpha=0.5。温度 4，熵门控，前 5 轮关闭 KD，随后 5 轮将权重线性升至设定值。探针学习率为 0.0003，权重衰减为 0.1。

融合权重 alpha 是辅助头 logits 的权重，融合为 (1−alpha)×主头 + alpha×辅助头。离线测试 0、0.25、0.5、0.75、1，无须重复训练。每组保留同一初态、批次顺序、随机流及优化配置的原生 CE 对照。训练检查随机流终态及折叠误差。

## 校准内选择

每类按原校准数组顺序取最后 floor(n/3) 条作为内层验证，其余用于该被试训练。各被试模型分别训练。每个留一被试折仅用其他被试的验证 BA 选参，先对每被试的三个种子取均值，再对被试等权平均。被留出的被试只用于该折评估。外测数据未参与训练或选参。全体校准内验证拟合的候选仅供后续参考，其拟合分数不代表独立验证性能。

## 运行

依赖服务器 labram 环境、原有模型权重及冻结数据清单、`wcc_head_controls` 的输入和随机流回放、`collab/wcc_per_window_head.py` 和 `collab/wcc_class_weighted_kd.py`。在远端仓库根目录使用命名 tmux，训练和验证日志写至外部结果目录。运行前确认历史输出身份不变。

```bash
mkdir -p /data1/llx/BigSmallcollab/results/bidir/wcc_perwin_tune_inner_v1/logs
tmux new-session -d -s wcc_perwin_tune_reproduce 'cd /home/lixinli/BigSmallCollab && P=/home/lixinli/anaconda3/envs/labram/bin/python && L=/data1/llx/BigSmallcollab/results/bidir/wcc_perwin_tune_inner_v1/logs && nice -n 10 "$P" -B -u -m experiments.bidir.wcc_perwin_tune --prepare > "$L/reproduce_prepare.log" 2>&1 && nice -n 10 "$P" -B -u -m experiments.bidir.queue_wcc_perwin_tune > "$L/reproduce_queue.log" 2>&1'
```

队列使用共享 GPU 调度锁与每组独占锁。需要补充派发时，可在另一命名 tmux 内以相同环境运行 `experiments.bidir.queue_wcc_perwin_supplement`，日志同样重定向到外部 logs。训练完成后在命名 tmux 内运行 `python -B -m experiments.bidir.report_wcc_perwin_tune --audit-completed` 和 `python -B -m experiments.bidir.report_wcc_perwin_tune`。报告与 CSV 位于 `results/wcc_perwin_tune_inner_v1/`，逐组预测及哈希位于外部结果目录。

