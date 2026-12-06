# 兼容性

- checkpoint Config/schema/state_dict与replay NPZ格式不变，已有runs/transfer-19x19可接续，不能重新初始化。
- 所有推理CLI新增--coreml-layout auto|linear|channel_first（默认auto）和--coreml-batching adaptive|fixed（默认adaptive）。
- auto对19路选通道布局，其余保持linear；低层CoreMLBackend默认linear/fixed，便于原基准复现。
- coreml-batch-size现在是最大执行批量；集中inference-batch-size仍是收集上限。最大64时桶为1/8/16/32/64。
- 原显式注意力/SDPA安全对照仍可用；非linear布局仅支持explicit注意力。全层masked原生SDPA仍被拒绝。
- 输出float32、独立所有权、补批剔除和合法动作mask保持原约定。
- replay来源检查/去重/标签修复/顺序/采样概率/RNG与原实现一致；lossless compact表示仅存在内存中。
- 新日志字段是追加的：inference_progress、batch_histogram、forward_seconds、coreml.utilization、phase_seconds、step_seconds、replay_bytes等。
- 新进程生效；初次5桶准备本机约171秒，缓存空间增加；完整长期吞吐未测。

## 10倍审计追加

- `--inference-cache-size`默认0关闭；正整数表示每模型LRU条数，payload另有128MiB上限，不写入Config。
- 并行评估在确定gate后协作取消未计分棋局，下一次网络请求检查共享Event；已在飞响应正常收尾。
- GPU映射/MLX仅为benchmarks实验；生产仍CPU_AND_NE和FP32 learner。

## 算子优化追加

- CoreMLBackend新增低层split_projections=True；仅非linear布局、19路、物理64行启用。False保留上一版图与指纹；其他批量沿用原指纹。无需新增CLI或Config字段。
- benchmark计算计划增加estimated_cost_weights（不可用为null）、runtime_operator_latency_measured=False和split_projections状态。成本为静态估计，不是耗时占比实测。

## MLX正式切换（2026-12-06）

新增train.backend=torch|mlx（默认torch）。续训配置只允许backend字段不同，其他参数严格匹配。MLX输出标准模型/AdamW state_dict；device auto/mps→mlx-gpu，cpu→mlx-cpu。summary和iteration记录training_backend。详见MLX正式接入.md。

## GPU/NPU并行探测（2026-12-06）

本轮未新增生产参数。当前训练仍train.backend=mlx，推理仍--inference-backend coreml的CPU_AND_NE；双进程混合推理仅诊断脚本支持。

## 双设备生产默认（2026-12-06）

新增--coreml-execution dual|ane（默认dual）；Evaluator参数同名coreml_execution。iteration/evaluation记录执行模式；coreml stats新增execution/devices/parallel_dispatches/last_split。配置/checkpoint模型schema不变。

## 双设备搬运审计（2026-12-06）

对外CLI/默认窗口保持不变，新增统计input_bytes/returned_bytes。分析接口六头不变，内部搜索只回传三头；输出数值对照逐位一致。

## 2026-12-06 异步16生产接入完成

- CoreML dual物理上限min(16,requested)，公共服务上限再取inference_batch_size较小值；worker拆分请求。模型stats增加scheduler/device_batch_sizes/device_dispatches/server_overlap_dispatches/forward_time_semantics；coreml增加gpu_layout/device_batch_size；iteration增加coreml_device_batch_size/coreml_gpu_layout。checkpoint和replay schema不变。
