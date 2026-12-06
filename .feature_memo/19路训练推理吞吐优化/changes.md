# 实施与验证（2026-12-06）

- 整体读取训练、自博弈、C++搜索、集中推理和CoreML；初始进程采样无训练运行，硬件M5/16GiB。
- 探测通道布局、两种LayerNorm、MPS直接SDPA和bfloat16，采用保留LayerNorm的布局。
- 接入默认auto布局/adaptive批量；加入缓存隔离、prepare与统计、CLI对照开关。
- 重构replay内存表示、采样和增强；几何缓存/指标一次回传；增加阶段与实时推理日志。
- 实际initial.pt：四种局面、七种请求大小，六头输出相对旧CoreML全部逐位一致。8进程16次400模拟搜索23.962→19.978秒，策略和value相同。
- 1706局面所有字段和dtype相同，100轮随机抽样/增强/RNG一致；压缩11.49倍。
- 全套pytest 287 passed/17 skipped；实机CoreML+MPS 16 passed；最后日志变更相关回归164 passed/13 skipped。git diff --check、CLI帮助通过。
- 训练权重、配置、磁盘replay和用户进程未改。没有自动开始长训练，也没有提交git。

## 10倍目标审计追加

- 完成真实400模拟的8局×16手自博弈/评估缓存对照；动作和搜索逐位一致。
- 加入可选精确LRU缓存和stats；默认0关闭。
- 并行gate确定后协作取消未计分游戏，测试父进程事件与RemoteEvaluator停止请求，真实spawn集成通过。
- 完成MLX、CoreML设备映射、同模型多线程与GPU FP32探测；未改变默认设备/精度。
- 全套295 passed / 17 skipped；git diff --check和loop --help通过。所有实验详情见10倍目标全链路审计.md。

- 追加大batch验证：同128输入，ANE2×64→1×128中位396.20→384.54ms，MLX FP16 441.47→418.51ms，FP32 626.85→789.57ms。小幅收益小于样本波动，默认仍64；原始large-batch.json，复现benchmarks/large_batch.py。

## 算子级追加（2026-12-06）

- 完成9种图变体实机筛选，投影拆分经batch16/64配对计时、三轮8进程MCTS、正式图七种请求长度验证后限定启用。
- 正式图163.357→159.374ms，六头逐位一致；参数、注意力语义、搜索预算、训练权重未改。
- 新增静态算子成本输出及局部注意力边界回归。最终全套312 passed / 17 skipped；硬件正式图、96次MCTS执行另行通过；git diff --check和语法检查通过。

## 训练后端评估追加（2026-12-06）

完成两轮逆序4后端FP32 batch32短测。中位PyTorch0.763s、MLX compiled0.574s、eager0.616s、TorchScript0.960s。CPU公式/梯度/AdamW测试3 passed；默认全套312 passed / 20 skipped。未改生产训练或保存权重。

## MLX正式切换（2026-12-06）

完成正式MLX切换。默认313 passed/25 skipped；显式MLX9 passed。真实19路2+1恢复与连续3步模型/优化器逐位一致，CoreML六头运行有效；CLI旧权重接续一步成功。原best/learner/initial SHA未变，未启动长跑。

## GPU/NPU并行探测（2026-12-06）

新增benchmarks/dual_device.py。线程/进程两组各6模式×9轮完成；进程版双设备约1.75倍单ANE、1.27倍单GPU。跨设备policy最大概率差0.002365、ownership0.021700；无长期棋力结论。报告GPU与NPU并行验证.md。

## 双设备生产默认（2026-12-06）

全套319 passed/25 skipped；实机8种请求长度六头与对应设备参考逐位一致。8worker×16搜索×400模拟，ANE18.645秒→dual16.760秒，6404局面NPU2400/GPU4004，52次并发。两轮MLX/双设备smoke闭环通过，无残留设备进程，原checkpoint未改。

## 双设备搬运审计（2026-12-06）

最终常规321 passed/28 skipped，显式共享内存10 passed。四组计时原始结果保留；最终Pipe全头18.138/19.225秒、Pipe搜索头17.654/17.724秒。所有固定400模拟，原权重/replay未变。


2026-12-06：完成生产长跑只读诊断，首轮40/64局，最近442局面/秒，97–98%时间在forward；内存swap约6.1GiB但采样无持续大量换页。未改生产代码或重启进程。见生产长跑诊断.md。


2026-12-06：完成网上推理优化调研，核对mlx0.31.2/coremltools9.0与官方新版融合接口；发现ANE按head分块未测，GPU/ANE共用布局可分离。静态估算精确局部稀疏只减少主干主要MAC约8.96%。未修改依赖或生产代码，未跑硬件基准。详见网络推理优化调研.md。
# 2026-12-06 四方案实验（进行中）

- 用户要求调研前四项分别试验再组合。新增benchmarks/acceleration_variants.py、acceleration_bench.py、async_devices.py、acceleration_search.py，以及tests/test_acceleration_experiments.py；仅给原mlx_probe抽出attention扩展点，生产路径无修改。
- 独立MLX0.32.5安装在runs/acceleration-experiments/mlx0325。head_dim32无法force_fused，增加零填充64并保留原scale的等价候选。
- 单网络初测：ANE分头更慢；GPU linear约1.95–2.01倍GPU吞吐；MLX默认无收益；零填充融合可用但64行小幅收益；Metal局部相对MLX约1.10倍，但整网ownership漂移超相对门槛，全局SIMD融合更慢。
- 13个CPU/协议测试、8个Metal硬件正确性测试和2个零填充融合测试通过。最初MLX FP32参考自身有约化精度差异，改用独立CPU FP32参考确认Metal内核约4e-7误差。
- MCTS单项与组合执行中，最终结论参见四方案实测报告.md及four-*.json。未改变生产默认、权重、搜索预算或训练依赖。


## 四方案最终验收

- 单项、组合、批量补测和两轮自博弈前缀完成；平均85.762→59.896秒，吞吐+43.2%，耗时-30.2%。四项全开无收益。
- 完整回归361 passed/33 skipped；隔离MLX硬件24 passed。扩展数值失败完整记录，未设生产默认。原始JSON和最终报告已归档，initial SHA复核一致，子进程全部回收。

## 2026-12-06 异步16生产接入完成

- 用户明确要求GPU独立图＋异步16/16正式接入。生产coreml_dual/inference/search已启用，日志/CLI/README更新。19路实机两轮、变长请求和两轮MLX训练闭环通过；完整回归368 passed/38 skipped。旧实验继承字段冲突已修复。
