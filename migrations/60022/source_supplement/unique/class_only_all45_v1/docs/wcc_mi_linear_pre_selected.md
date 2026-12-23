# MI-001 最终 WCC 参数清单

`configs/methods/wcc_mi_linear_pre_selected.yaml` 记录 NeuroGPT → IFNet 在 BNCI2014001 上选定的单一参数设置。此文件是独立参数清单，尚未接入全局默认配置或自动训练入口。P300 和 SSVEP 的配置保持原样。

设置对应 `wcc_linear_pre_sweep_v2` 的训练序号 6，依次为 KD=0.5、辅助 CE=1、温度=1、共享 CAM W 学习率倍率=1、学生 Linear 学习率倍率=1。四窗共享 CAM W，Linear 由学生自行学习。KD 使用逐窗 pre KL 和原有温度缩放、门控及预热。原生 CE 和辅助 CE 均保留，推理采用辅助 logits 权重 1。共享 W 与 Linear 的基准学习率沿用原 head_lr，包含原低样本缩放。骨干及其他训练参数来自该实验引用的原始配方。

来源为外部 `/data1/llx/BigSmallcollab/results/bidir/wcc_linear_pre_sweep_v2/` 下的清单和逐组训练记录。选择仅使用校准集内验证，外测未参与。已核对全部 27 组的序号 6 参数、两项头学习率、更新次数、教师目标、学生初始化、随机顺序及验证 UID。核验日志位于该目录的 `logs/verify_selected_config.log`。本次清单保存不触发训练。
