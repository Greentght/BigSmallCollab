# P300 同源四窗与单窗 WCC 配对实验

本轮覆盖 BNCI2014008、BNCI2014009，教师 CBraMod、NeuroGPT，学生 EEGNet、ADFCNN，种子 666、667、668。54 个被试种子组包含 108 个教师轨迹和 432 个学生训练。学生独训复用经身份验证的历史记录。两臂共享同一次教师轨迹，四窗按原 v4 计算 KL，单窗先平均时间 logits 再计算一次 KL。

## 入口与身份

正式调度入口为 `experiments.bidir.queue_p300_wcc_paired_v4`。数值训练由 `run_p300_wcc_onewin_v3` 实现，配对入口为 `run_p300_wcc_paired_v4`。协议与原始训练代码哈希见外部结果目录的 `frozen.json`，独立审计代码哈希见 `audit_amendment_v4.json`。旧版本记录保留，历史四窗仅供另行复核。

## 查询与报告

在远端仓库目录执行以下只读命令。

```sh
cd /home/lixinli/BigSmallCollab
cat /data1/llx/BigSmallcollab/results/bidir/p300_wcc_onewin_v3/controller_audit_v4.json
cat /data1/llx/BigSmallcollab/results/bidir/p300_wcc_onewin_v3/review_all.log
```

主报告和逐头诊断位于 `results/p300_wcc_onewin_v3/`。报告入口为 `experiments.bidir.report_p300_wcc_paired_v4 --require-complete`，诊断入口为 `experiments.bidir.diagnose_p300_wcc_paired_v4 --require-complete`。两者使用保存的外测试次分数，不执行训练。

## 调度与恢复

仅在获授权重新启动或恢复时，在命名 tmux 中运行：

```sh
cd /home/lixinli/BigSmallCollab
tmux new-session -d -s p300_wcc_paired_audit_v4 'cd /home/lixinli/BigSmallCollab && nice -n 10 /home/lixinli/anaconda3/envs/labram/bin/python -u -B -m experiments.bidir.queue_p300_wcc_paired_v4 --workers 4 --poll-seconds 10 >> /data1/llx/BigSmallcollab/results/bidir/p300_wcc_onewin_v3/controller_audit_v4.log 2>&1'
```

恢复须保留冻结文件、完成记录和未完成组的教师目标缓存。调度器验证已完成记录与双臂配对。若身份或缓存缺失，应先检查日志和审计记录。共享 GPU 限制及单线程预算由调度器执行。
