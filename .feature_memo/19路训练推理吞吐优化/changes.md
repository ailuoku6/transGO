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


## 2026-12-06 事件调度与 CPU 验证

- 用户要求进一步提高当前吞吐；发现500轮训练正在运行，用户明确选择继续运行，仅完成代码和CPU验证。
- 集中双设备服务改为请求/完成事件唤醒；单请求免拼接；所有worker都等待时保留尾批派发资格；保留30秒报告与异常线程回收。
- 新增可冻结旧版的scheduler_throughput基准。8客户端AB/BA模拟单/双模型吞吐+6.54%/+6.89%，CPU时间下降19.21%/12.45%；1客户端没有可靠吞吐提升。所有模拟输出逐位符合参考，不外推真实棋局。
- 完整回归376 passed/38 skipped；新增最后spawn测试与报告定时调整后定向68 passed/1 skipped。一次同步spawn测试有Python resource_tracker重入UserWarning，另作单项复测，不抑制警告。
- 无硬件实验，无用户进程中断，无训练权重/replay写入。详细报告事件调度优化.md，原始scheduler-synthetic*.json。

- 资源回收警告的单项复测：同步spawn、异步spawn、空闲退出共3 passed（5.89秒），未复现警告。


## 2026-12-06 原生数组与剩余瓶颈

- C++输入准备直接分配批量数组，缓存合法着复用并保留原始pass；内置Evaluator/RemoteEvaluator显式opt-in，自定义回调不变。
- 正反顺序CPU诊断：16次400模拟、6309输入/405评价完全不变，0.4980→0.2387秒，输入/完整结果摘要一致；不能外推实际GPU/NPU对局。
- 已隔离构建、验证后原子替换本地扩展，未重启现有训练。定向41 passed，完整393 passed/38 skipped。
- 发现尾段固定ANE优先可能闲置更快GPU，未改设备策略；无损压缩载荷约少96%，但CPU往返98→319μs，暂不接入。
- 报告原生数组与剩余瓶颈.md；原始native-arrays.json、feature-transport-cpu.json及安装/摘要JSON。
# 2026-12-09 后续加速分析

- 读取第1–13轮阶段/设备统计、959份replay metadata和已计分评估SGF；第13轮自博弈/评估1112.84/1126.69输入/秒，评估工作量约2.024倍。
- 复现gating提前接受缺少epsilon：100*.55为55.00000000000001，55分在未满100局时pending。历史第1/4/6/8/10/13轮共多计9局；未改代码。
- 候选及边界记录于后续加速评估-20261209.md。保留现有未提交改动，未运行硬件基准、未暂停/重启训练、未改权重/replay。

## 2026-12-09 三头导出和成本设备顺序实验

- 用户随后明确授权保持500轮训练运行、交替硬件短测并标记负载影响。新增独立benchmarks/search_heads.py及5项通过的CPU协议/图验证，不改生产默认。
- 两份权重152组硬件对照全部三头逐位一致；MIL非const算子ANE246→233/GPU225→214。
- 32组576手正反短前缀：8worker三头自博弈约无收益、评估耗时−3.12%；组合−0.39%/−4.10%。1worker成本排序吞吐2.490×/2.213×，需真实残局/完整尾段再验收，不能外推全轮。
- 未停/重启原PID23443，未改checkpoint/replay；实验进程已回收。完整报告三头导出与尾段调度实验.md，原始runs/search-heads-experiment/。

## 2026-12-09 预计完成时间设备选择正式接入

- 用户要求实施后，更新inference.py/coreml_dual.py：预热+实际物理batch耗时EWMA，空闲选择更快设备；积压保持双设备，单批比较忙设备剩余时间且超过估计不继续等待。
- 新增日志device_selection/server_device_waits，更新README与协议。保持原训练运行，新父进程生效。
- 定向48 passed/4 skipped；全套409 passed/38 skipped，diff检查通过。新增11项覆盖真实队列、成本隔离、等待/并发、事件唤醒及估计过期边界。生产硬件短测另记预计完成时间调度接入.md。
- 保持训练运行的实机验收通过：1worker自博弈2手797输入，GPU50/ANE1（根batch1实测ANE更快）；8worker评估16手6416输入，GPU285/ANE122、404次重叠派发。双设备空闲选择逐次符合成本，冻结权重未变、设备进程已回收。不以功能验收外推加速倍率。

## 2026-12-09 4/8 worker 等工作量实测

- 用户询问两个worker参数改4是否更好。按既有授权保持训练运行，两轮4→8/8→4，单/双模型各8盘×4手，共8组256手；使用新生产调度和相同预算，非生产重配置。
- 自博弈4/8均值9.457/9.499秒（约持平）；评估10.990/11.820秒（4均值墙钟−7.02%），但评估第一轮4快17.06%、第二轮慢2.61%，不能声称稳定收益。
- 冻结checkpoint哈希未变化、全部设备进程回收。详情4与8worker对照.md，原始runs/search-heads-experiment/worker-count-comparison.json及同名日志/脚本。
- 状态更正：23:36收尾两次ps确认原训练PID23443已不在列表，退出原因/时间未知；本轮未执行停止/重启操作。第14轮评估最新第37份SGF写于23:25，尚无iteration-0014.json。不能声称全程训练负载恒定，原始记录background_training_active改为null并说明证据边界；未自动重启长跑。
