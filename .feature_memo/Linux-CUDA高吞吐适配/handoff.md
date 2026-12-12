# 交接

从 index.md 和 docs/CUDA.md 进入。已实现 Linux CUDA 单卡 BF16/FP16/FP32、SDPA、融合优化器、前向损失编译、有界 pinned/H2D 预取、静态桶搜索推理、配置兼容、CUDA RNG/scaler 和可移植 Adam 状态。新增 benchmarks.cuda_tune，隔离候选失败，报告数值/梯度/显存/编译和稳态时间，支持跨局 MCTS 前缀；tuned.yaml 不改变训练 batch。

当前环境 M5，无 NVIDIA。3090/4090/5090 配置都是起测值。下一步在实际 Linux 安装相应 CUDA PyTorch，5090需sm_120，运行 TRANSFORMER_GO_TEST_CUDA=1 pytest tests/test_cuda.py，再以真实权重/replay调参、测整轮和棋力。没有声称榨干性能或10倍收益。

保持搜索/学习预算；不自动把大 batch赢家用于续训。独立 CUDA Graph、多棋局 worker/异步 actor learner 尚未实现；compile modes 可尝试 Inductor 自带 CUDA graphs。

- 最终本地验证：`.venv/bin/python -m pytest -q` → 423 passed、48 skipped、4项既有TorchScript弃用警告；`git diff --check`通过。48跳过包括10项CUDA硬件用例及已有其他硬件用例。CPU侧SDPA输出/所有参数梯度、Dynamo fullgraph捕获、调优选项/学习预算保持均已验证。
