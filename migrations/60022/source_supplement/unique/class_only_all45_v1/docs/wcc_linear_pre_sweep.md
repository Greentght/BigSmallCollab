# MI-001 共享 W 与学生自学 Linear 调参

仅运行 NeuroGPT → IFNet，BNCI2014001 的 9 名被试、种子 666/667/668。使用校准集内部训练与验证，外测不参与。沿用已有 pre 的共享窗口 CAM 权重、学生学习的 Linear 聚合、原生 CE、辅助 CE 和逐窗 KL。教师目标从已完成的 post_tune_v2 缓存读取，核对源身份、缓存文件与目标哈希、教师原生预测及聚合器摘要。默认预测直接复用 linear_alignment_inner_v1 的 pre。其他对照保持原样。

训练预算 100 轮，沿用原优化器、预热、采样顺序与初始化。共享 W 和 Linear 的基准学习率均为原 head_lr，分别乘各自倍率。配置顺序见运行清单，依次为 KD、辅助 CE、温度、W 倍率、Linear 倍率。默认为 (0.5,1,4,1,1)，另有 14 项单因素及联调设置。融合 logits 的辅助权重为 j/20，j=2…20。分别报告固定 0.5、固定 1、默认训练仅调融合、联合调参。按被试平均三种子 BA，留一被试选参时排除其全部种子。平手容差 1e-10，依次优先默认训练、接近 0.5、较小配置序号、较小融合权重。

依赖服务器 labram 环境、宽频校准数据、原模型权重、原 alignment 清单和 post_tune_v2 教师缓存。每组预测与校验文件保存在外部结果目录 wcc_linear_pre_sweep_v2，汇总输出在 checkout 的 results/。所有训练和预检使用命名 tmux，资源锁与共享 10 worker、8 GiB 余量及单线程规则沿用项目调度。

```bash
L=/data1/llx/BigSmallcollab/results/bidir/wcc_linear_pre_sweep_v2/logs
mkdir -p "$L"
tmux new-session -d -s wcc_linear_pre_sweep_v2 'cd /home/lixinli/BigSmallCollab && P=/home/lixinli/anaconda3/envs/labram/bin/python && L=/data1/llx/BigSmallcollab/results/bidir/wcc_linear_pre_sweep_v2/logs && nice -n 10 "$P" -B -u -m experiments.bidir.wcc_linear_pre_sweep --prepare > "$L/controller.log" 2>&1 && nice -n 10 "$P" -B -u -m experiments.bidir.queue_wcc_linear_pre_sweep >> "$L/controller.log" 2>&1'
```

首组全部完成并通过核验后才批量派发。v1 预检因历史 pre 未保存 head_init 字段而失败，v2 以相同种子独立重建头初始化进行核验。旧日志保留。
