# MLX 正式训练接入（2026-12-06）

用户在知悉训练短测收益和跨后端数值差异后明确要求“切换 mlx”。已接入正式训练并将 configs/transfer-19x19.yaml 的 train.backend 设为 mlx。没有启动1000轮训练，原best/learner/initial及replay未改写。

## 使用与兼容

- 原 loop 命令直接沿用；无需重新初始化9路迁移。训练使用MLX Metal编译模式、FP32、batch32；自博弈/评估仍由原inference-backend选项控制。
- train.backend未指定默认torch；支持mlx。device auto/mps在MLX下选择Metal；cpu用于参考检查。缺依赖/Metal明确报错，不静默回落CPU。
- 可选依赖 `pip install -e '.[mlx,coreml]'`；当前环境MLX0.31.2已经安装且实测可用。
- CLI、pipeline、直接train允许只变更train.backend，其他Config继续严格检查。旧checkpoint中无backend字段解析为torch。
- 参数名/布局、checkpoint schema1保持一致，结果保存为普通PyTorch .pt。MLX计算完成后将参数同步至共享模型，再供保存、评估与CoreML导出使用。PyTorch仍为checkpoint与导出的依赖。
- AdamW导入/导出保留单参数组超参数、一阶矩、二阶矩、全参数统一step，显式bias_correction=True。不支持的AdamW变体、损坏形状/非有限moments或不一致step明确拒绝；不偷偷重置优化器。
- NumPy replay采样/增强和RNG恢复沿用原实现；当前网络无dropout等MLX随机计算。训练日志与summary新增training_backend，device为mlx-gpu或mlx-cpu。
- config.yaml和initialization.json是历史初始化快照，不修改；实际启用配置为命令传入YAML，新candidate记录MLX配置。

## 验证

- 默认全套313 passed / 25 skipped；显式MLX验证9 passed（含原3项CPU公式测试）。命令：`TRANSFORMER_GO_TEST_MLX=1 .venv/bin/python -m pytest tests/test_mlx_training.py tests/test_mlx_training_probe.py -q`。
- CPU：连续3步与2+1恢复的模型、优化器逐位一致；PyTorch已训练2步的moments和step导入/导出逐位一致；同梯度下一次更新与PyTorch严格容差一致；MLX→PyTorch继续到step4。
- 非有限损失/梯度在更新前拒绝；不支持的AdamW选项拒绝。旧torch best→MLX的两轮完整smoke闭环通过，覆盖1和2 worker自博弈/评估。
- 真实19路：现有1706局面replay、完整192宽8层网络，Metal连续3步与2+1恢复的模型、优化器逐位一致；采样RNG一致。原三个checkpoint SHA256未变。结果见mlx-production-smoke.json。
- MLX更新后的19路模型完成实际CoreML导出/运行，六头输出有限。此项只确认导出/推理可用，CoreML FP16与PyTorch仍有原有数值差异，并非逐位一致验证。
- 实际CLI：`transformer-go train --config configs/transfer-19x19.yaml --data runs/transfer-19x19/replay --resume runs/transfer-19x19/learner.pt --steps 1 --output /private/tmp/transformer-go-mlx-cli-smoke.pt`完成，末条日志device=mlx-gpu / training_backend=mlx。
- 语法检查和git diff --check通过。

## 边界

MLX内部断点续训一致性不代表MLX与PyTorch训练轨迹相同。前轮GPU梯度/更新偏差仍成立，未做长期棋力非劣性实验。前轮约1.33倍是训练步短测，不承诺整轮或10倍加速。本轮不对新短测中0.4～0.8秒的启动/缓存差值做新的倍率结论。
