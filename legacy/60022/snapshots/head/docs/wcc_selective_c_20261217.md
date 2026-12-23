# WCC 选择性蒸馏

## 范围

NeuroGPT 教师与 IFNet 学生。BNCI2014001、BNCI2014008、Nakanishi2015 分别使用 9、8、10 名被试和种子 666、667、668，共 81 个校准集内部划分。不使用外部测试集，不搜索超参数。

## 固定比较

- A 使用原始主头 CE 和辅助头 CE，不蒸馏。
- C 使用原始全样本 WCC 聚合后蒸馏。
- D 仅对交叉拟合教师整段 WCC 预测正确的样本蒸馏。
- E 仅对上述样本中交叉拟合学生原生主头预测错误的样本蒸馏。
- F 在该内训练划分中均匀无放回抽取与 E 等量的样本，固定掩码。

A/C 复用原记录，三任务各首折重放教师、A 和 C。每组其余划分核对源、UID、初始化、批次顺序、更新数和教师目标哈希。筛选使用内训练的分层三折交叉拟合，教师取实际 WCC 聚合头输出，学生取 A 的原生主头。各折只在其训练行拟合模型；验证行不参与筛选。软目标始终来自 C 的完整内训练教师。

## 损失与评估

沿用 WCC 原生训练、温度 4、熵权、预热和线性升权至 0.5。D/E/F 保留原批次熵权分母，以完整训练折选中熵权总量计算一次缩放，使其等于 C 的完整熵权总量。空掩码不产生蒸馏梯度。主辅 CE 使用全部样本。固定融合主终点为主辅 logits 各占一半的 BA。辅助分析报告各头及原固定融合系数 0.8、0、0.7。P300 另报主头目标与非目标召回和 AUROC。

先按人平均三个种子，再计算被试配对差、未校正 95% t 描述区间、方向人数、种子差和留一人均值范围。报告 E 同时超过 F/C/A、D 同时超过 C/A 的人数。类别 0 为 P300 目标类。

## 执行

在仓库根目录使用单线程 labram 环境。通过命名 tmux 运行下列队列，日志写入外部项目目录。

```bash
nice -n 10 /home/lixinli/anaconda3/envs/labram/bin/python -u -B -m experiments.bidir.queue_wcc_selective_c_20261217 --pilot
nice -n 10 /home/lixinli/anaconda3/envs/labram/bin/python -u -B -m experiments.bidir.queue_wcc_selective_c_20261217 --workers 6
nice -n 10 /home/lixinli/anaconda3/envs/labram/bin/python -u -B -m experiments.bidir.report_wcc_selective_c_20261217
```

队列遵循共享 GPU 调度政策和资源锁。大预测与审计保存在 `/data1/llx/BigSmallcollab/results/bidir/wcc_selective_c_20261217/`，小表与报告保存在 `results/wcc_selective_c_20261217/`。已完成且哈希有效的划分会被跳过。筛选教师正确性与完整 C 教师正确性的一致度仅作训练内诊断。
