# 文件

- transformer_go/inference.py、coreml_dual.py：2026-12-09正式预计完成时间设备选择、预热/在线成本接口和有界等待。
- tests/test_async_production.py、test_coreml_dual.py：设备选择/事件/并发/成本隔离新增11项；全套409 passed/38 skipped。

- benchmarks/search_heads.py、tests/test_search_heads_experiment.py：2026-12-09新增独立三头导出/成本顺序实验及5项CPU验证；生产默认未改，原始结果runs/search-heads-experiment/，解释见三头导出与尾段调度实验.md。

- transformer_go/coreml_layout.py：新通道布局导出。
- transformer_go/coreml.py：布局选择、独立缓存、自适应批量及物理执行统计。
- transformer_go/search.py、cli.py：默认选项、预热与CLI。
- transformer_go/inference.py、actors.py、evaluate.py：批量/耗时统计和30秒进度。
- transformer_go/data.py：流式选择棋谱、无损内存压缩、小批量还原、CDF/增强。
- transformer_go/model.py、train.py、training_metrics.py：几何缓存、批采样和指标汇总。
- transformer_go/pipeline.py：各阶段耗时、新运行设置和自博弈推理统计。
- tests/test_coreml.py、tests/test_throughput.py：布局、批量、缓存、无损数据、RNG和几何回归。
- benchmarks/throughput.py、benchmarks/replay_memory.py：可重复的实机和数据验证。
- README.md：默认行为和性能边界。
- 本目录JSON：原始测量；probe_*.py/ane_layout.py为一次性实验归档，不导入生产代码。
- configs及runs中的权重/棋谱：本轮未修改。

## 10倍审计新增

- transformer_go/inference_cache.py、tests/test_inference_cache.py：精确缓存、失效、边界、CLI和取消回归。
- transformer_go/evaluate.py、inference.py、tests/test_gating.py：共享事件协作退出。
- benchmarks/{game_prefix,hardware_mapping,mlx_probe,coreml_parallel,coreml_gpu_precision}.py：实机诊断，对应原始JSON归档本目录。
- 10倍目标全链路审计.md：最新证据和未达标说明。

## 算子优化追加

- transformer_go/coreml_layout.py：独立QKV/FFN投影分支；coreml.py：仅19/b64启用、隔离缓存、新增静态成本诊断。
- tests/test_coreml.py：双投影布局数值和缓存隔离；tests/test_operator_probe.py：局部分块边界/邻域/pass语义。
- benchmarks/operator_probe.py、local_tile_slices.py、operator_search.py、operator_production.py：候选筛选、分块、并行搜索及正式图验收；仅诊断，无训练数据写入。
- 算子级验证报告.md及operator-*.json：完整证据和复现。

## 训练后端评估追加（2026-12-06）

benchmarks/mlx_training.py、benchmarks/training_backends.py、tests/test_mlx_training_probe.py；报告训练后端迁移评估.md，原始training-backends.json。

## MLX正式切换（2026-12-06）

新增transformer_go/mlx_model.py、mlx_train.py、tests/test_mlx_training.py；benchmarks/mlx_training.py改为兼容导入。更新config/train/checkpoint/cli/pipeline/training_metrics、transfer-19x19.yaml、pyproject和README。报告MLX正式接入.md及mlx-production-smoke.json。

## GPU/NPU并行探测（2026-12-06）

benchmarks/dual_device.py；GPU与NPU并行验证.md、dual-device.json、dual-device-process.json。

## 双设备生产默认（2026-12-06）

新增transformer_go/coreml_dual.py、tests/test_coreml_dual.py、benchmarks/dual_production.py；更新coreml/search/cli/inference/actors/evaluate/pipeline/play、README及相关测试。报告双设备生产接入.md、dual-production.json。

## 双设备搬运审计（2026-12-06）

修改coreml_dual.py、search.py、tests/test_coreml_dual.py、README；新增benchmarks/dual_transport.py。报告双设备搬运优化.md，原始dual-transport/dual-scheduler/dual-wait/dual-compact-final.json。


2026-12-06：新增生产长跑诊断.md和live-progress-20261206.json，仅保留相关精简统计；更新index/changes/handoff。


2026-12-06：新增网络推理优化调研.md，保存官方来源、适用性、已有负结果和明确实验矩阵。
# 2026-12-06 四方案实验文件

- `benchmarks/acceleration_variants.py`：ANE head分组、GPU导出、MLX强制融合/等价padding、手写SIMD Metal attention及数值门槛。
- `benchmarks/acceleration_bench.py`：固定权重/真实局面的完整网络交错配对计时，失败原因保留JSON。
- `benchmarks/async_devices.py`：仅实验使用的独立设备队列与进程协议；每设备一个在途，按模型/几何隔离，错误回收。
- `benchmarks/acceleration_search.py`：固定400模拟的8worker单项/组合MCTS与反序复测。
- `benchmarks/acceleration_prefix.py`：演化棋盘、自博弈噪声、树复用的真实对局前缀复测。
- `benchmarks/acceleration_validate.py`：GPU linear跨棋谱/批量/补齐的扩展FP32参考验证。
- `benchmarks/mlx_probe.py`：仅抽出attention扩展点，原默认计算不变。
- `tests/test_acceleration_experiments.py`：CPU图等价、异步协议和显式启用的Apple硬件正确性测试。
- `四方案实测报告.md` / `four-*.json`：本轮实验报告、配置和原始证据；无生产模块修改。


## 2026-12-06 异步16生产接入完成

- 正式新增tests/test_async_production.py、benchmarks/async_production.py；修改coreml_dual.py、inference.py、search.py、actors.py、pipeline.py、cli.py、README.md和test_coreml_dual.py；修复benchmarks/async_devices.py与公共基类初始化的兼容性，更新dual_production.py的GPU参考。


## 2026-12-06 事件调度优化

- transformer_go/inference.py：事件队列/接收线程、尾批资格、单请求免拼接、报告定时和退出回收。
- tests/test_async_production.py：全客户端等待、窗口、免复制、空闲退出及真实spawn回归。
- benchmarks/scheduler_throughput.py：冻结旧版源文件对照；合成CPU队列与真实CoreML前缀模式。
- README.md、事件调度优化.md及scheduler-*.json：行为、实测与当前只完成CPU验证的边界。


## 2026-12-06 原生数组优化

- cpp/native.cpp：连续特征填充、复用节点合法着、可选原生数组回调。
- transformer_go/search.py、inference.py：内置Evaluator/RemoteEvaluator声明数组协议。
- tests/test_native_arrays.py：逐位输入、完整搜索、树复用、pass、异常与真实Remote队列验证。
- benchmarks/native_arrays.py：新旧扩展独立进程固定400模拟CPU比较；benchmarks/feature_transport.py：仅实验的无损输入编码微测。
- 原生数组与剩余瓶颈.md及native-array*/feature-transport-cpu.json：证据、安装和后续候选。
