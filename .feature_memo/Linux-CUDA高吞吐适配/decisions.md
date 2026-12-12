# 决策

- 2026-12-12 保持 batch32、lr1e-4、400搜索、16叶子；不为提高显卡利用率扩大模型或改变学习预算。
- CUDA 默认 BF16/fused/SDPA/compile default/prefetch；CPU/MPS/MLX/CoreML 路径沿用。BF16 会改变数值轨迹，需要硬件/棋力验证。
- fullgraph 编译失败显式报错，用户可调 eager；不隐藏 CPU fallback。
- 默认 compile mode 不强制 max-autotune：当前每轮200训练步，编译成本可能抵消收益。工具记录启动及稳态分别比较。
- 两型号24GB、一型号32GB只决定部分内存约束，不能按 TFLOPS 或显存容量直接选最优 batch。
