# EEGNet 的 WCC 选择性蒸馏复验

## 设计

以 NeuroGPT 为教师、EEGNet 为学生，复用上一轮相同的 BNCI2014001、BNCI2014008、Nakanishi2015 校准内划分，9/8/10 人各三种子，共 81 组。所有训练和筛选仅用内训练行。A 使用原生主头 CE 加辅助头 CE，C 加全样本聚合后 WCC 蒸馏，D 仅蒸馏交叉拟合教师正确的行，E 再要求 EEGNet 原生主头错误，F 在内训练行中均匀无放回选取与 E 同数的行。

复用上一轮经 UID、标签、分折和哈希核验的完整教师目标及 OOF 教师预测。EEGNet 的 OOF 主头和五组学生全部重新训练，旧 IFNet 学生预测不用于筛选。三折分层 OOF 中每次只使用余下训练行。随机掩码固定，整个训练期间不变。

## 配置

EEGNet 使用原生输入和优化器，MI 依照固定少样本协议，P300/SSVEP 使用冻结的 student_ce 配置。WCC 辅助头从 pooling3 的 16 通道特征取点，点卷积后池化为四窗。原生头为 dropout 后的 fc1。MI adapter 直接接收原生输入；P300 与 SSVEP 分别按原协议逐试次使用 0.5–24 Hz 和 4–40 Hz 滤波。实际时间长度、学习率与更新数写入审计表。

保持 100 轮、主 CE 和整段 Linear 辅助 CE 各权重 1、温度 4、熵权、5 轮预热及 5 轮线性升权至 0.5。D/E/F 在完整训练折按选中熵权总量缩放，保留原批次分母。空掩码不贡献蒸馏梯度。每任务首折比较原 C 实现与全一掩码，以及 A 与空掩码实现的逐头预测。

主终点是主辅 logits 等权融合 BA。报告三种子先在人内平均后的配对 t 描述区间、方向人数、逐人和逐种子差值。P300 原生主头单列两类召回和 AUROC。EEGNet 与 IFNet 的对比差仅作探索。

## 执行

```bash
nice -n 10 /home/lixinli/anaconda3/envs/labram/bin/python -u -B -m experiments.bidir.queue_wcc_selective_c_eegnet_20261217 --pilot
nice -n 10 /home/lixinli/anaconda3/envs/labram/bin/python -u -B -m experiments.bidir.queue_wcc_selective_c_eegnet_20261217 --workers 6
nice -n 10 /home/lixinli/anaconda3/envs/labram/bin/python -u -B -m experiments.bidir.report_wcc_selective_c_eegnet_20261217
nice -n 10 /home/lixinli/anaconda3/envs/labram/bin/python -u -B -m experiments.bidir.audit_wcc_selective_c_eegnet_20261217
nice -n 10 /home/lixinli/anaconda3/envs/labram/bin/python -u -B -m experiments.bidir.supplement_wcc_selective_c_eegnet_20261217
```

使用命名 tmux 和外部日志，遵循共享 GPU 调度与单线程规则。结果大文件存外部项目目录，报告与小表位于 results/wcc_selective_c_eegnet_20261217/。OOM 仅对未完成组有限重试，已完成组以哈希校验后跳过。

原 YAML 的 aux_ce_weight=0 未参与原 C 的整段辅助损失计算。本轮所有组及 OOF A 沿用硬编码整段 CE 系数 1。A 已有辅助 CE，与单头原生 CE 不是同一训练条件。
