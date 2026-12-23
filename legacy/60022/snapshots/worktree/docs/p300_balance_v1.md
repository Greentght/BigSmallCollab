# P300 类别均衡训练

BNCI2014008 和 BNCI2014009 的原生 CE、教师探针 CE 和学生辅助 CE 使用训练折类别权重 N/(K*n_c)。逐窗及整段 KL 按学生样本真实类别加权，与原有熵门相乘后归一化。仍使用均匀随机排列，未叠加加权采样。缺类报错。MI 和 SSVEP 保持原行为。

通过原有 experiments CLI 运行，核对新运行的 source_sha256 和 trace.p300_balance_policy。旧版结果不能视作均衡版本。正式 offline KD、学习型融合目前仅支持 MI。共享 DirectFCKDLoss 支持可选 sample_weight，默认调用行为不变。

无训练测试：PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover -s tests -p test_p300_balance_v1.py
