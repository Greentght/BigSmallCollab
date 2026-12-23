# MI-001 独立 W 骨干学习率实验

仅对 NeuroGPT → IFNet 的 BNCI2014001 调整学生骨干学习率。独立四窗头学习率固定 0.001，KD 权重 0.25，温度 4，辅助 CE 为 0。骨干学习率候选为 0.00025、0.0005、0.001、0.0015、0.002、0.004，其中 0.001 直接复用 V2b 记录。其余优化器参数、100 轮预算、种子 666/667/668 和 9 名被试均保持不变。

每组重放 V2b 确定性教师，并严格核对目标、初始化、最终随机流、样本顺序及划分哈希。学生初态和随机流也与 V2b 核对。固定对照使用既有 Linear 自学辅助头的预测，核对标签和试次 UID。外测不参与。

主分析固定辅助 logits 融合权重 0.9，另报 1.0。联合分析在同六个骨干学习率上扫描 0.1、0.2、0.25、0.3、0.4、0.5、0.6、0.7、0.75、0.8、0.9、1.0。每被试先平均三种子 BA，留一折用其余被试选参，全体拟合最高分单列。配对区间为未经多重比较校正的双侧 t 95% 区间。

依赖 V2b 冻结清单、宽频数据、模型权重及服务器 labram 环境。训练和汇总通过命名 tmux 执行，日志写至外部结果目录。共享 GPU 队列遵守 10 worker 上限和资源锁。

```bash
L=/data1/llx/BigSmallcollab/results/bidir/wcc_mi_perwin_backbone_lr_v1/logs
mkdir -p "$L"
tmux new-session -d -s wcc_mi_backbone_lr 'cd /home/lixinli/BigSmallCollab && P=/home/lixinli/anaconda3/envs/labram/bin/python && L=/data1/llx/BigSmallcollab/results/bidir/wcc_mi_perwin_backbone_lr_v1/logs && nice -n 10 "$P" -B -u -m experiments.bidir.wcc_mi_perwin_backbone_lr --prepare > "$L/controller.log" 2>&1 && nice -n 10 "$P" -B -u -m experiments.bidir.queue_wcc_mi_perwin_backbone_lr >> "$L/controller.log" 2>&1'
```

完成后在命名 tmux 内运行 `experiments.bidir.report_wcc_mi_perwin_backbone_lr`。报告与完整精度 CSV 位于 `results/wcc_mi_perwin_backbone_lr_v1/`，逐组预测、完成哈希和日志位于外部结果目录。

