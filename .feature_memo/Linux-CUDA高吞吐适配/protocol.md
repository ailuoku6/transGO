# 配置协议

- Config.cuda：train_precision/inference_precision=fp32|bf16|fp16；tf32；compile_train/inference；train_compile_mode/inference_compile_mode；fused_adamw；prefetch；sdpa；inference_batch_sizes 正整数升序去重。
- 新字段有默认值，历史配置/checkpoint 可读。training_configs_match 忽略 cuda、device、train.backend，其他训练/规则/搜索配置保持严格。
- checkpoint schema 仍1，可选 training_state.grad_scaler/cuda_rng；参数及优化器状态可跨设备。旧软件不保证识别新 cuda 配置键。
- 日志训练 summary.cuda_execution；推理 stats.cuda 含硬件、精度、batch、预热耗时。
- tuner 写 report.json 和 tuned.yaml，不写原 checkpoint/replay。训练推荐仅原 batch 的候选；其他 batch 仅报告。候选概率/score/梯度门槛见 docs/CUDA.md，不代表长期棋力。
