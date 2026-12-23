# GPU 调度策略：先利用率，再进程数

2026-11-30 用户更新了资源规则。当前 AT、教师优化器/方向权重调参控制器
通过资源包装器运行，训练 worker、冻结参数、任务 ID、数据与完成记录保持一致。
原 100 轮补充调参是独立在跑队列，保持原控制器；三者仍用同一把共享锁和
共享 10 个训练进程的预算，资源更新不终止其他训练。

`configs/experiments/gpu_dispatch.yaml` 只记录资源参数：

- 按 GPU 计算利用率从低到高选卡。低于 100% 时，进程数不构成硬门槛。
- 达到 100% 时，仅在计算进程与待登记 CUDA 的预留进程少于 3 时投放。
- GPU 至少保留 8 GiB 空闲显存。利用率未知时等待下一次采样。
- 新投放 worker 尚未登记 CUDA 时，暂不向同一 GPU 再次投放，等待负载更新。
- 每进程数值库和 PyTorch 线程为 1，DataLoader workers=0。
  本队列各最多 4 个、共享队列合计最多 10 个训练进程。

包装器不修改旧数值指纹所包含的代码和配置。命令：

```
python -u -B -m experiments.bidir.launch_gpu_dispatch --queue at
python -u -B -m experiments.bidir.launch_gpu_dispatch --queue teacher
```

对应 tmux 会话仍为 `dml_ds_tuned_at_five_v1` 和
`dml_ds_teacher_direction_v1`。切换时仅让这两个控制器停止领取新任务，
等已有 worker 自然完成后再重启；不杀训练进程。

每个实验的真实 checkout 报告目录追加 `resource_policy.json`、
`dispatch_snapshot.json` 和 `dispatch_events.csv`。
资源配置、包装器和选择函数的 SHA-256 随策略记录；每次投放保留 GPU 利用率、
进程数、空闲显存和选择原因。外部任务目录另存小型 `dispatch.json`。
这些记录描述资源分配，不覆盖训练参数或结果。

显存空余和计算利用率是不同指标。此次更新时多次采样的十张 RTX 3090
计算利用率均为 100%，即使每张仍有约 20 GiB 空闲显存，
当前策略也会进入按进程数筛选的分支；后续出现低利用率卡时自动优先使用。
