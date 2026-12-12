# 实现

- `cuda_runtime.py`：BF16/FP16 AMP，FP32 损失，SDPA，融合 AdamW，fullgraph forward+loss 编译，单生产者有界 CPU/H2D 预取。更新前检查所有 loss 和 grad norm，保留一步 CPU 同步。
- 直接 SDPA 复用 MHA 名称/布局，bool mask 反转保留局部和 pass 隔离；没有宣称所有局部层使用 Flash。
- CUDAInference：batch 桶、可复用 pinned/GPU features、搜索三头裁剪、FP32 softmax/WDL、单次 packed D2H。不是多 stream 异步请求服务；per-worker 多棋局状态机未实现。
- compile train/inference 独立模式；default 起测，可扫 reduce-overhead/max-autotune。无独立显式 CUDA Graph 实现。
- CUDA RNG/scaler 可续训，CPU optimizer 导出清除设备专用 flags；Mac 路径不启用 CUDA。
- `benchmarks.cuda_tune` 每项新子进程，OOM/超时/编译失败隔离；超时回收整项进程组。完整训练步与推理微测、两模型 MCTS 前缀分别记录。
