# 四窗共享读出线性聚合对照

## 设计

固定 NeuroGPT 和 IFNet，在 BNCI2014001、BNCI2014008、Nakanishi2015 的全部被试及种子 666、667、668 上运行。使用已有 WCC 分类头控制实验的宽频源、预处理、校准集和按类别顺序留出最后三分之一的内部验证集。外层测试集不参与。

教师和学生各自保留跨窗共享的逐点读出 W。四窗 logits 按窗排列，每窗先减去该窗类别均值，再由 Linear(4K,K) 得到整段 logits。初始化为四窗平均的等价映射，偏置为零。教师的探针和聚合层通过整段标签 CE 更新，探针输入与教师骨干断开。教师完成 100 轮后，使用训练样本的评估模式输出生成共同的逐窗目标，并冻结教师聚合层供学生使用。

三个学生条件共享初始化、批次顺序、随机流、优化器和逐窗类别 KL。各条件均保留原生头 CE 与辅助头 CE。learned 自行训练聚合层，frozen 使用教师完成训练后的聚合层且仅允许梯度回传输入，mean 固定均值初始化聚合层。验证保存原生头、辅助头及等权 logits 融合。融合仅用于评价。

## 运行

在 labram 环境使用命名 tmux 执行准备与队列。结果和日志位于外部 results/bidir/wcc_linear_aggregate_inner_v1。每组保存内部验证 logits、标签、试次 UID、训练配置与完成哈希。汇总输出位于仓库 results/wcc_linear_aggregate_inner_v1。

```bash
nice -n 10 python -B -m experiments.bidir.wcc_linear_aggregate --prepare
nice -n 10 python -B -m experiments.bidir.queue_wcc_linear_aggregate
python -B -m experiments.bidir.report_wcc_linear_aggregate
```

本实验使用最终教师的离线逐窗目标，历史在线目标结果仅作独立参考。固定均值层包含逐窗类别中心化，故与未中心化均值的 softmax 等价。冻结层与自学层的可训练参数量不同。


## 服务器基线依赖

以下为运行清单中相对当前 HEAD 有变化的历史源文件。SHA-256 对应本次实验实际读取的服务器文件。其他源文件及外部冻结记录的摘要见外部 manifest.json。历史文件未纳入本轮提交。

|路径|SHA-256|状态|
|---|---|---|
| `collab/temporal_cam.py` | `0ebf681e2ce42860e7f252659e6ac35b436d1d51ef08929f05c74b8647b98525` | modified |
| `configs/methods/wcc_neurogpt_head_controls.yaml` | `3408e28acbc2ce526e899a0d1fed04b4335acaaf6cea9bad7889282a0675e110` | untracked |
| `configs/models/mirepnet.yaml` | `c037406949c91f98117508f4acc6d3199b3491dafe60c87c92afd549bc078120` | modified |
| `data/split.py` | `feb21e501334367e4badf122d45e870ce770f5996efbf03239a19eb577527515` | modified |
| `experiments/bidir/all45_nocam_vs_kd_protocol.py` | `b68bd7a74c4b1c9b8d963174e25d0fd15f10c51e9c25143b540dbd2fc08ab0ab` | modified |
| `experiments/bidir/fixed_fewshot.py` | `7d7a91b3477219dabac4e00432b58f8cedaea082f7fc728ba5ff3610865cdd13` | modified |
| `experiments/bidir/queue_wcc_final.py` | `1684054ec001b1064ea8ec66b607629dc30a3a95bebd27a70a81302299e33a30` | modified |
| `experiments/bidir/report_wcc_final.py` | `c9ffe39839f0f80345324a40643113ca1a64b04913ef6809cf30d164080c2315` | modified |
| `experiments/bidir/run_wcc_final.py` | `8ce30d029ea6ab59dc3cb186630c36dea7b343ff045f77aa7121fd886d4168f0` | modified |
| `experiments/bidir/wcc_final_preprocessing.py` | `c6251883483cfd4ee965f635545f706e36e74afad03941feaf6cea1ac712b84c` | modified |
| `experiments/bidir/wcc_final_protocol.py` | `545a18a2a36e49f234aae9864e737e70da55ce67d1c4ad7d9979438ccb290fc7` | modified |
| `experiments/bidir/wcc_head_controls.py` | `3108c0bff48d6b4e5f592cf413510f4717437d4ef60acf87378b2d15265269c2` | untracked |
| `models/__init__.py` | `a5d946d9c76f86c8fec90859574617199c0e593e7346d10ecd4e9593a3ffc03e` | modified |
