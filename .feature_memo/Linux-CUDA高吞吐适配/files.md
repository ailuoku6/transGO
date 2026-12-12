# 文件

- transformer_go/cuda_runtime.py：CUDA learner/prefetch/inference。
- transformer_go/model.py：等价 SDPA 开关，默认关闭。
- transformer_go/config.py：CUDAConfig/执行设置兼容。
- train.py/checkpoint.py：生产 learner 与续训。
- search.py/inference.py/actors.py/evaluate.py/pipeline.py/cli.py/runtime.py/training_metrics.py：调用、预热、调度、日志。
- benchmarks/cuda_tune.py：孤立调优与真实搜索前缀。
- configs/cuda-{3090,4090,5090}-19x19.yaml：起测执行配置，不更改学习预算。
- configs/cuda-19x19.yaml、docs/CUDA.md、README.md：通用入口与说明。
- tests/test_cuda.py：CPU mask/输出/所有参数梯度/图捕获/兼容检查，硬件 opt-in 测试。
- 本次前已存在其他 19 路吞吐 memo 未提交修改，未覆盖。
